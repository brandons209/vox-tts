"""A bundle that proxies to another OpenAI-compatible speech server.

The engine lives somewhere else: Kokoro-FastAPI, a container on another host, a
vendor API. This backend speaks the one request shape every one of them
implements (`POST /v1/audio/speech`) and asks only for the format this package
consumes natively: headerless little-endian int16 mono, streamed. So no
decoding, no resampling and no new dependency: the body is the audio, and
`stream` is the upstream's own chunked transfer.

Voices carry no reference audio. Each names the upstream's voice as
`upstream_voice`, which is what the manifest's reference-free rule allows.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..manifest import UPSTREAM_VOICE, ModelManifest
from .base import BackendError, SynthRequest, SynthResult

log = logging.getLogger(__name__)

# OpenAI's `pcm` is 24 kHz int16 mono, which is what Kokoro-FastAPI emits too.
SAMPLE_RATE = 24_000
BYTES_PER_SAMPLE = 2
# Ask for this much audio before releasing a fragment, so a caller streaming at
# HTTP chunk granularity is not woken per kilobyte.
FRAGMENT_SECONDS = 0.25
# A reachability probe is a courtesy, not a dependency: short and non-fatal.
PROBE_TIMEOUT_S = 5.0
# An upstream error page can be a whole stack trace.
MAX_ERROR_CHARS = 300
# A ceiling on one response, so a runaway upstream cannot exhaust the worker's
# memory: about 23 minutes of 24 kHz int16, far past any input the server accepts.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def _validated_url(bundle_id: str, raw: Any) -> str:
    """A bundle's `url`, checked as a server address rather than as a string.

    `urlopen` follows `file://` and friends, so a manifest naming a local path
    would read a file off disk into the response. Only a network address with a
    host is a server.
    """
    text = str(raw or "").strip().rstrip("/")
    if not text:
        raise BackendError(f"{bundle_id}: backend_config has no 'url'")
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise BackendError(
            f"{bundle_id}: backend_config url {text!r} must be http:// or https:// with a host"
        )
    return text


@dataclass(frozen=True)
class _Config:
    """One bundle's `backend_config`, already parsed and validated."""

    base_url: str
    model: str
    api_key_env: str
    sample_rate: int
    timeout_s: float


def _positive(bundle_id: str, key: str, raw: Any, cast: Any, what: str) -> Any:
    """A `backend_config` number that is present, so it has to be positive."""
    try:
        value = cast(raw)
    except (TypeError, ValueError) as exc:
        raise BackendError(f"{bundle_id}: backend_config {key} {raw!r} is not {what}") from exc
    if value <= 0:
        raise BackendError(f"{bundle_id}: backend_config {key} {raw!r} is not {what}")
    return value


def _config(manifest: ModelManifest) -> _Config:
    """Every `backend_config` value at once, so a bad one fails before a swap.

    Absent keys keep their defaults; a present one must be usable, so a `0` is
    an error rather than a silent default.
    """
    config = manifest.backend_config
    raw_rate = config.get("sample_rate")
    raw_timeout = config.get("timeout_s")
    return _Config(
        base_url=_validated_url(manifest.id, config.get("url")),
        model=str(config.get("model") or manifest.id),
        api_key_env=str(config.get("api_key_env") or ""),
        sample_rate=_positive(manifest.id, "sample_rate", raw_rate, int, "a positive integer")
        if raw_rate is not None
        else SAMPLE_RATE,
        timeout_s=_positive(manifest.id, "timeout_s", raw_timeout, float, "a positive number")
        if raw_timeout is not None
        else 120.0,
    )


def _auth(req: urllib.request.Request, key: str) -> None:
    """Attach the bearer token where a redirect cannot carry it.

    urllib copies ordinary headers onto a redirected request, so a key sent to
    one host would follow a redirect to another. Unredirected headers do not.
    """
    if key:
        req.add_unredirected_header("Authorization", f"Bearer {key}")


class OpenAIUpstreamBackend:
    """One upstream server, serving every bundle that points at it.

    Retargeting between such bundles costs a manifest swap: there are no weights,
    only a URL and a set of voice names.
    """

    def __init__(self, manifest: ModelManifest, **_: Any) -> None:
        self.manifest = manifest
        config = _config(manifest)
        self.base_url = config.base_url
        self.model = config.model
        self.api_key_env = config.api_key_env
        self.sample_rate = config.sample_rate
        self.timeout_s = config.timeout_s
        self._cancelled = False
        self._response: Any = None

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        """Probe the upstream, and warn if it is not answering.

        A server that is down right now must not keep this worker from starting:
        the upstream is somebody else's process, and it comes back. A URL that
        is wrong shows up in the log and in every request's error, which is the
        visibility that matters.
        """
        try:
            # The probe is a reachability check, so it gets its own short
            # timeout: a synthesis timeout would park worker startup.
            with urllib.request.urlopen(self._probe_request(), timeout=PROBE_TIMEOUT_S):
                pass
            log.info("%s: upstream %s answered the probe", self.manifest.id, self.base_url)
        except urllib.error.HTTPError as exc:
            # The server answered, which is all the probe asks. The probe reads
            # the base URL, and an OpenAI server 404s that while serving
            # /audio/speech just fine.
            log.info(
                "%s: upstream %s answered the probe with %s",
                self.manifest.id,
                self.base_url,
                exc.code,
            )
        except Exception as exc:  # noqa: BLE001 - a probe failure is never fatal
            log.warning(
                "%s: upstream %s is not answering: %s", self.manifest.id, self.base_url, exc
            )

    def retarget(self, manifest: ModelManifest) -> None:
        # Parsed in full before anything is reassigned: a bundle that fails must
        # leave this engine pointed at the bundle it was serving.
        config = _config(manifest)
        self.manifest = manifest
        self.base_url = config.base_url
        self.model = config.model
        self.api_key_env = config.api_key_env
        self.sample_rate = config.sample_rate
        self.timeout_s = config.timeout_s
        log.info("retargeted to %s at %s", manifest.id, self.url)

    def close(self) -> None:
        self._drop_response()

    def cancel(self) -> None:
        """Stop at the next fragment boundary, and wake a read that is waiting.

        Called from another thread while `stream` runs, so this only sets a
        flag and closes the connection; the blocked `read` raises, and the
        loop's own flag check handles the tidy exit.
        """
        self._cancelled = True
        self._drop_response()

    # -- synthesis ---------------------------------------------------------

    def synthesize(self, request: SynthRequest) -> SynthResult:
        self._cancelled = False
        response = self._open(self._speech_request(request))
        self._response = response
        try:
            body = response.read(MAX_RESPONSE_BYTES + 1)
        except Exception as exc:  # noqa: BLE001 - a half-read body is not audio
            raise self._died(exc) from exc
        finally:
            self._drop_response()
        if len(body) > MAX_RESPONSE_BYTES:
            raise self._too_large()
        samples = _to_float32(body)
        if not samples.size:
            raise BackendError(f"upstream returned no audio ({self.url})")
        return SynthResult(sample_rate=self.sample_rate, samples=samples)

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        self._cancelled = False
        target = max(1, int(self.sample_rate * FRAGMENT_SECONDS)) * BYTES_PER_SAMPLE
        response = self._open(self._speech_request(request))
        self._response = response
        buffered = bytearray()
        yielded = False
        received = 0
        try:
            while not self._cancelled:
                chunk = response.read(4096)
                if not chunk:
                    break
                received += len(chunk)
                if received > MAX_RESPONSE_BYTES:
                    raise self._too_large()
                buffered += chunk
                # Sample alignment: an odd byte here would shift every following
                # fragment by half a sample, so only whole samples are released.
                take = len(buffered) - (len(buffered) % BYTES_PER_SAMPLE)
                if take >= target:
                    yield self._fragment(buffered[:take])
                    yielded = True
                    del buffered[:take]
        except BackendError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self._cancelled:
                # `cancel()` closed this connection to wake the read, so the
                # read failing is the cancellation, not a fault to report.
                log.info("%s: cancelled at %.1f kB", self.manifest.id, len(buffered) / 1000)
                return
            raise self._died(exc) from exc
        finally:
            self._drop_response()

        if self._cancelled:
            return
        # A leftover shorter than a whole sample is the odd byte of a truncated
        # body, not audio, so it must not count as a yielded fragment.
        take = len(buffered) - (len(buffered) % BYTES_PER_SAMPLE)
        if take:
            yield self._fragment(buffered[:take])
            yielded = True
        if not yielded and not self._cancelled:
            raise BackendError(f"upstream returned no audio ({self.url})")

    # -- the request -------------------------------------------------------

    @property
    def url(self) -> str:
        return f"{self.base_url}/audio/speech"

    def _payload(self, request: SynthRequest) -> dict[str, Any]:
        voice = request.voice.params.get(UPSTREAM_VOICE)
        if not voice:
            name = request.voice.name
            raise BackendError(f"{self.manifest.id}: voice {name!r} has no voice name")
        # `pcm` is the only format worth asking for: it arrives as the samples
        # this package serves, so nothing here decodes anything.
        return {
            "model": self.model,
            "input": request.text,
            "voice": str(voice),
            "response_format": "pcm",
            "speed": request.speed,
            "stream": True,
        }

    def _speech_request(self, request: SynthRequest) -> urllib.request.Request:
        body = json.dumps(self._payload(request)).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/octet-stream"}
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        _auth(req, self._api_key())
        return req

    def _probe_request(self) -> urllib.request.Request:
        req = urllib.request.Request(
            self.base_url, headers={"Accept": "application/json"}, method="GET"
        )
        _auth(req, self._api_key())
        return req

    def _api_key(self) -> str:
        if not self.api_key_env:
            return ""
        value = os.environ.get(self.api_key_env, "").strip()
        if not value:
            raise BackendError(f"{self.manifest.id}: env var {self.api_key_env!r} is not set")
        return value

    def _open(self, req: urllib.request.Request) -> Any:
        try:
            return urllib.request.urlopen(req, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except urllib.error.URLError as exc:
            raise BackendError(f"upstream {self.url} unreachable: {exc.reason}") from exc
        except (OSError, ValueError) as exc:
            raise BackendError(f"upstream {self.url} unreachable: {exc}") from exc

    def _http_error(self, exc: urllib.error.HTTPError) -> BackendError:
        """An upstream 4xx/5xx, with its own message, truncated."""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - the status is the reportable part
            detail = ""
        return BackendError(
            f"upstream {self.url} returned {exc.code}: {_truncate(_error_message(detail))}"
        )

    def _too_large(self) -> BackendError:
        return BackendError(
            f"upstream {self.url} sent over the {MAX_RESPONSE_BYTES} byte limit for one response"
        )

    def _died(self, exc: BaseException) -> BackendError:
        return BackendError(f"upstream {self.url} failed mid-response: {exc}")

    def _fragment(self, payload: bytes | bytearray) -> SynthResult:
        samples = _to_float32(bytes(payload))
        return SynthResult(sample_rate=self.sample_rate, samples=samples)

    def _drop_response(self) -> None:
        response, self._response = self._response, None
        if response is not None:
            with contextlib.suppress(Exception):  # nothing left to report
                response.close()


def _to_float32(payload: bytes) -> NDArray[np.float32]:
    """Raw int16 little-endian to float32 in [-1, 1], dropping a trailing odd byte."""
    usable = len(payload) - (len(payload) % BYTES_PER_SAMPLE)
    ints = np.frombuffer(payload[:usable], dtype="<i2")
    return ints.astype(np.float32) / 32768.0


def _error_message(body: str) -> str:
    """The `error.message` of an OpenAI-shaped error body, else the body."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body.strip()
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if isinstance(error, str):
            return error
        return str(parsed)
    return body.strip()


def _truncate(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= MAX_ERROR_CHARS else f"{flat[:MAX_ERROR_CHARS]}..."
