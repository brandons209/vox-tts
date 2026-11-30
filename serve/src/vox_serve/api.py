"""The OpenAI-compatible HTTP surface.

`/v1/audio/speech` is the boundary that survives a backend swap, so it stays
thin: resolve a voice, hand the text to the service, encode the result. No
model selection logic beyond the catalog's, and no engine knowledge at all.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .audio import (
    STREAMABLE_FORMATS,
    SUPPORTED_FORMATS,
    AudioEncodeError,
    content_type,
    encode,
    encode_stream,
    ensure_streamable,
)
from .backends import BackendError, known_backends
from .backends.nonverbal import speakable
from .backends.registry import REFERENCE_FREE, register_backends
from .catalog import Catalog, CatalogError, Resolution
from .pool import WorkerPool
from .schemas import (
    HealthResponse,
    InputTooLong,
    ModelInfo,
    ModelList,
    RetargetResponse,
    SpeechRequest,
    WorkerHealth,
    error_body,
    has_speech,
    validate_input,
)
from .service import (
    ModelNotLoaded,
    ServiceBusy,
    ServiceNotReady,
    State,
    SynthesisTimeout,
)
from .settings import Settings

if TYPE_CHECKING:  # numpy is a backend dependency, not a package-wide one
    import numpy as np
    from numpy.typing import NDArray

    AudioArray = NDArray[np.float32]

log = logging.getLogger(__name__)

# Reachable without a bearer token, for container healthchecks.
UNAUTHENTICATED_PATHS = frozenset({"/health"})


def build_catalog(settings: Settings) -> Catalog:
    return Catalog.scan(
        settings.models_dir,
        default_model=settings.default_model or None,
        default_voice=settings.default_voice or None,
        aliases=settings.alias_map,
        known_backends=known_backends(),
        reference_free=REFERENCE_FREE,
    )


def create_app(
    settings: Settings | None = None,
    *,
    catalog: Catalog | None = None,
    pool: WorkerPool | None = None,
) -> FastAPI:
    settings = settings or Settings()
    # A bad default format is a misconfiguration, not a request: it would turn
    # every request that names no format into a 400.
    if settings.default_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"VOX_DEFAULT_FORMAT {settings.default_format!r} is not a supported format; "
            f"supported: {sorted(SUPPORTED_FORMATS)}"
        )
    # Operator engines have to be in the registry before the catalog is read, so
    # a bundle naming one passes validation in this process and not only in the
    # child that runs it.
    register_backends(settings.extra_backend_map)
    catalog = catalog or build_catalog(settings)
    pool = pool or WorkerPool.from_settings(catalog, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Weights load in the background so the port binds immediately and
        # /health can report progress instead of the socket hanging.
        pool.start()
        try:
            yield
        finally:
            await pool.aclose()

    app = FastAPI(title="vox", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.pool = pool
    app.add_middleware(_MaxBodySize, limit=max(64 * 1024, 8 * settings.max_input_chars))
    app.add_exception_handler(_HTTPError, _handle_http_error)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _handle_validation_error)  # type: ignore[arg-type]
    app.include_router(_router(), dependencies=[Depends(_require_api_key)])
    return app


# -- request body size -----------------------------------------------------


class _MaxBodySize:
    """Refuse a body the server has no reason to read.

    The request is turned into a `SpeechRequest` in memory, so an oversized body
    is paid for before any limit is reached. A declared `Content-Length` over the
    limit is answered without reading the body at all; a body that arrives in
    chunks is counted as it arrives and answered the moment it crosses the limit.
    The accepted body is replayed to the route, which reads it unchanged.
    """

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length")
        if declared is not None and declared.strip().isdigit() and int(declared) > self.limit:
            await _respond_too_large(send, self.limit)
            return

        messages: list[Message] = []
        read = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":  # a disconnect is the app's to see
                break
            read += len(message.get("body", b""))
            if read > self.limit:
                await _respond_too_large(send, self.limit)
                return
            messages.append(message)
            if not message.get("more_body", False):
                break

        position = 0

        async def replay() -> Message:
            nonlocal position
            if position < len(messages):
                message = messages[position]
                position += 1
                return message
            return await receive()

        await self.app(scope, replay, send)


async def _respond_too_large(send: Send, limit: int) -> None:
    payload = json.dumps(
        error_body(
            f"request body is over the {limit} byte limit",
            type_="invalid_request_error",
            code="request_too_large",
        )
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


# -- auth ------------------------------------------------------------------


async def _require_api_key(request: Request) -> None:
    keys = request.app.state.settings.api_key_set
    if not keys:
        return
    # /health is open: the container healthcheck curls it with no credentials,
    # and it reveals only each worker's state, bundle, device and last error.
    if request.url.path in UNAUTHENTICATED_PATHS:
        return
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or token.strip() not in keys:
        raise _HTTPError(
            401,
            "missing or invalid API key",
            type_="authentication_error",
            code="invalid_api_key",
        )


class _HTTPError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        type_: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = error_body(message, type_=type_, param=param, code=code)


SERVICE_ERRORS: tuple[type[Exception], ...] = (
    ServiceNotReady,
    ServiceBusy,
    ModelNotLoaded,
    SynthesisTimeout,
    BackendError,
)


def _service_error(exc: Exception) -> _HTTPError:
    """The one mapping from a service failure to the status it deserves.

    `SynthesisTimeout` is only raised by a synthesis, so the load route never
    sees it; it lives in `SERVICE_ERRORS` so both routes agree on the rest.
    """
    if isinstance(exc, ServiceNotReady):
        return _HTTPError(503, str(exc), type_="server_error", code="model_loading")
    if isinstance(exc, ServiceBusy):
        return _HTTPError(503, str(exc), type_="server_error", code="server_busy")
    if isinstance(exc, ModelNotLoaded):
        return _HTTPError(400, str(exc), param="model")
    if isinstance(exc, SynthesisTimeout):
        return _HTTPError(504, str(exc), type_="server_error", code="timeout")
    return _HTTPError(500, str(exc), type_="server_error")


# -- routes ----------------------------------------------------------------


def _router() -> APIRouter:
    router = APIRouter()

    @router.post("/v1/audio/speech")
    async def speech(request: Request, body: SpeechRequest) -> Response:
        settings: Settings = request.app.state.settings
        catalog: Catalog = request.app.state.catalog
        pool: WorkerPool = request.app.state.pool

        try:
            text = validate_input(body.input, settings.max_input_chars)
        except InputTooLong as exc:
            raise _HTTPError(400, str(exc), param="input", code="string_above_max_length") from exc
        except ValueError as exc:
            raise _HTTPError(400, str(exc), param="input") from exc
        spoken = speakable(text)
        if not has_speech(spoken):
            raise _HTTPError(
                400,
                "input has nothing to speak once stage directions are removed",
                param="input",
            )
        # The engine reads the rewritten text, and spelling out laughter makes
        # it longer: `hehe` becomes `Heh heh`.
        if len(spoken) > settings.max_input_chars:
            raise _HTTPError(
                400,
                f"input is {len(spoken)} characters once laughter and stage directions "
                f"are rewritten, over the {settings.max_input_chars} character limit",
                param="input",
                code="string_above_max_length",
            )

        try:
            resolution = catalog.resolve(body.model, body.voice)
        except CatalogError as exc:
            message = str(exc)
            if exc.valid:
                message = f"{message}; valid values: {exc.valid}"
            raise _HTTPError(400, message, param=exc.param) from exc

        response_format = body.response_format or settings.default_format
        # Checked here, before any GPU time: the encoder only notices an unknown
        # format after the audio exists.
        if response_format not in SUPPORTED_FORMATS:
            raise _HTTPError(
                400,
                f"unsupported format {response_format!r}; supported: {sorted(SUPPORTED_FORMATS)}",
                param="response_format",
            )
        wants_stream = settings.stream if body.stream is None else body.stream

        try:
            if wants_stream and response_format in STREAMABLE_FORMATS:
                return await _stream_speech(pool, settings, resolution, text, response_format, body)
            worker, result = await pool.synthesize(
                resolution, text, seed=body.seed, speed=body.speed
            )
            audio, content_type = encode(
                result.samples,
                result.sample_rate,
                response_format,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
        except AudioEncodeError as exc:
            raise _HTTPError(400, str(exc), param="response_format") from exc
        except SERVICE_ERRORS as exc:
            raise _service_error(exc) from exc

        return Response(
            content=audio,
            media_type=content_type,
            headers=_speech_headers(resolution, result.sample_rate, worker.index),
        )

    async def _stream_speech(
        pool: WorkerPool,
        settings: Settings,
        resolution: Resolution,
        text: str,
        response_format: str,
        body: SpeechRequest,
    ) -> StreamingResponse:
        """Send audio as it is decoded, without giving up error statuses.

        The first fragment is pulled *before* the response is constructed. That
        costs nothing, since there is no audio to send until it exists, and it
        keeps a busy service or a dead backend a JSON 503/500 rather than an
        empty 200 that fails halfway through the download. Only failures after
        that first fragment truncate the body, and nothing can be done about
        those: the status line is long gone.
        """
        ensure_streamable(response_format, ffmpeg_bin=settings.ffmpeg_bin)
        fragments = pool.stream(resolution, text, seed=body.seed, speed=body.speed)
        first = await anext(fragments)
        worker = fragments.worker

        async def pairs() -> AsyncIterator[tuple[AudioArray, int]]:
            try:
                yield first.samples, first.sample_rate
                async for fragment in fragments:
                    yield fragment.samples, fragment.sample_rate
            finally:
                # A client that hangs up closes this generator; pass that on.
                await fragments.aclose()

        return StreamingResponse(
            encode_stream(pairs(), response_format, ffmpeg_bin=settings.ffmpeg_bin),
            media_type=content_type(response_format),
            headers=_speech_headers(resolution, first.sample_rate, worker.index),
        )

    @router.get("/v1/models", response_model=ModelList)
    async def models(request: Request) -> ModelList:
        """Every engine, then every bundle. The engine entries are not bundles on
        disk: `model` is station-wide for some callers while the voice is
        per-request, so listing them lets a client that populates a dropdown from
        here offer naming the engine and letting the voice pick the character.
        """
        catalog: Catalog = request.app.state.catalog
        pool: WorkerPool = request.app.state.pool
        return ModelList(
            data=[
                ModelInfo(
                    id=scope.name,
                    display_name=scope.display_name,
                    backend=scope.name,
                    voices=scope.voice_names,
                    # The head bundle's own declared default, matching what a
                    # bundle entry reports. Not the effective voice, which
                    # VOX_DEFAULT_VOICE can override and which would then
                    # disagree with the bundle entry beside it.
                    default_voice=scope.head.default_voice,
                    loaded=any(pool.can_serve(m.id) for m in scope.manifests),
                    active=any(pool.is_loaded(m.id) for m in scope.manifests),
                )
                for scope in catalog.scopes()
            ]
            + [
                ModelInfo(
                    id=manifest.id,
                    display_name=manifest.display_name,
                    backend=manifest.backend,
                    voices=sorted(manifest.voices),
                    default_voice=manifest.default_voice,
                    loaded=pool.can_serve(manifest.id),
                    active=pool.is_loaded(manifest.id),
                )
                for manifest in catalog.models.values()
            ]
        )

    @router.post("/v1/models/{model_id}/load", response_model=RetargetResponse)
    async def load_model(
        request: Request, model_id: str, voice: str | None = None
    ) -> RetargetResponse:
        """Swap a bundle in ahead of the request that needs it.

        `?voice=` is how a caller that names an engine rather than a bundle
        pre-warms at all: with `model` set to `indextts` station-wide, it knows
        `fluttershy` and has no reason to know which bundle serves her. Naming
        an engine without a voice is refused rather than guessed, because
        pre-warming "any bundle" has no meaning.
        """
        catalog: Catalog = request.app.state.catalog
        pool: WorkerPool = request.app.state.pool
        if voice is not None:
            try:
                resolved = catalog.resolve(model_id, voice).manifest.id
            except CatalogError as exc:
                raise _HTTPError(400, str(exc), param=exc.param) from exc
        else:
            resolved = catalog.aliases.get(model_id, model_id)
            if resolved not in catalog.models and resolved in catalog.backends():
                scope = catalog.backend_scope(resolved)
                raise _HTTPError(
                    400,
                    f"{model_id!r} is an engine, not a bundle; name one of "
                    f"{[m.id for m in scope.manifests]} or pass ?voice=",
                    param="model",
                )
        try:
            worker, took = await pool.ensure_loaded(resolved)
        except SERVICE_ERRORS as exc:
            raise _service_error(exc) from exc
        return RetargetResponse(
            model=resolved, retargeted=took is not None, took_s=took, worker=worker.index
        )

    @router.get("/health")
    async def health(request: Request) -> Response:
        pool: WorkerPool = request.app.state.pool
        payload = HealthResponse(
            status=pool.state,
            workers=[
                WorkerHealth(
                    index=svc.index,
                    device=svc.device,
                    gpu=svc.gpu,
                    pinned=svc.pinned,
                    state=svc.state.value,
                    model=svc.model_id,
                    committed_model=svc.committed_model_id,
                    detail=svc.error,
                    last_synthesis_s=svc.last_synthesis_s,
                    last_first_chunk_s=svc.last_first_chunk_s,
                    last_retarget_s=svc.last_retarget_s,
                )
                for svc in pool.workers
            ],
        )
        status = 200 if pool.state == State.READY.value else 503
        return JSONResponse(payload.model_dump(), status_code=status)

    return router


def _speech_headers(resolution: Resolution, sample_rate: int, worker: int) -> dict[str, str]:
    return {
        "X-Vox-Model": resolution.manifest.id,
        "X-Vox-Voice": resolution.voice.name,
        "X-Vox-Sample-Rate": str(sample_rate),
        # Which worker rendered it, so a caller can tell a retarget from a hit and
        # see the pool spreading a load.
        "X-Vox-Worker": str(worker),
    }


async def _handle_http_error(request: Request, exc: _HTTPError) -> JSONResponse:
    return JSONResponse(exc.body, status_code=exc.status)


async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's own 422 echoes the offending value, which will not serialize.

    A body carrying `NaN` fails validation on that very value, and its detail
    embeds it: the response encoding then raises and the caller gets a 500. The
    message is kept, the value is not.
    """
    first = exc.errors()[0]
    loc = ".".join(str(part) for part in first["loc"][1:]) or "body"
    return JSONResponse(
        error_body(
            f"{loc}: {first['msg']}",
            type_="invalid_request_error",
            param=loc,
            code="validation_error",
        ),
        status_code=422,
    )
