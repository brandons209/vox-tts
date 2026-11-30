"""Routing across several synthesis workers.

Each worker owns one engine and one bundle, so the pool's job is to hand a
request to a worker that can answer it without disturbing another. Every
decision reads parent-side state only, which is what lets the pick and the
worker's own `_admit` run back to back; see `_pick`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass

from .backends import SynthResult
from .catalog import Catalog, CatalogError, Resolution
from .gpus import child_env, visible_device
from .service import ModelNotLoaded, ServiceBusy, ServiceNotReady, State, SynthesisService
from .settings import Settings, WorkerSpec

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerPlan:
    """What one `VOX_WORKERS` entry resolves to: a bundle, a scope, a card."""

    home: str
    scope: frozenset[str]
    pinned: bool
    device: str
    env: dict[str, str]


class WorkerStream:
    """The fragments of a routed request, and the worker that took it.

    The pick runs inside the generator, so the worker is known as soon as the
    first fragment is pulled, which is when the API needs it, since it pulls one
    before building the response.
    """

    def __init__(
        self, fragments: AsyncGenerator[SynthResult, None], chosen: list[SynthesisService]
    ) -> None:
        self._fragments = fragments
        self._chosen = chosen

    @property
    def worker(self) -> SynthesisService:
        if not self._chosen:
            raise RuntimeError("no worker chosen; pull the first fragment first")
        return self._chosen[0]

    def __aiter__(self) -> AsyncIterator[SynthResult]:
        return self

    async def __anext__(self) -> SynthResult:
        return await self._fragments.__anext__()

    async def aclose(self) -> None:
        """Stop the request now: the worker's slot and cancel follow from here,
        not from whenever this object is garbage collected."""
        await self._fragments.aclose()


class WorkerPool:
    def __init__(self, services: Sequence[SynthesisService]) -> None:
        self._services = tuple(services)
        if not self._services:
            raise ValueError("a worker pool needs at least one worker")

    @classmethod
    def from_settings(cls, catalog: Catalog, settings: Settings) -> WorkerPool:
        plans = [_plan(catalog, spec, index) for index, spec in enumerate(settings.worker_specs)]
        pool = cls(
            [
                SynthesisService(
                    catalog,
                    settings,
                    index=index,
                    home_model=plan.home,
                    scope=plan.scope,
                    pinned=plan.pinned,
                    device=plan.device,
                    env=plan.env,
                )
                for index, plan in enumerate(plans)
            ]
        )
        _warn_unserved(catalog, pool._services)
        return pool

    # -- workers -----------------------------------------------------------

    @property
    def workers(self) -> tuple[SynthesisService, ...]:
        return self._services

    @property
    def ready(self) -> bool:
        return any(svc.ready for svc in self._services)

    @property
    def state(self) -> str:
        """`ready` if any worker is serving, `loading` if any is still starting."""
        if self.ready:
            return State.READY.value
        if any(svc.state is State.LOADING for svc in self._services):
            return State.LOADING.value
        return State.ERROR.value

    def can_serve(self, model_id: str) -> bool:
        return any(svc.can_serve(model_id) for svc in self._services)

    def is_loaded(self, model_id: str) -> bool:
        return any(svc.is_loaded(model_id) for svc in self._services)

    def start(self) -> list[asyncio.Task[None]]:
        return [svc.start() for svc in self._services]

    async def aclose(self) -> None:
        await asyncio.gather(*(svc.aclose() for svc in self._services))

    # -- routing -----------------------------------------------------------

    def _pick(self, target_id: str) -> SynthesisService:
        """The worker that should take this request.

        Prefers one already holding the bundle and idle, so a steady stream to
        one voice never moves a checkpoint; a swap is only spent on a worker that
        is doing nothing.

        Every filter reads parent-side state only, so the pick and the worker's
        own `_admit` can run back to back with no await between them. That is
        what makes the routing race-free: the service admits synchronously at the
        top of its coroutine, so two concurrent requests can never be routed onto
        the same slot.
        """
        candidates = [svc for svc in self._services if svc.accepts(target_id)]
        if not candidates:
            raise ModelNotLoaded(
                f"no worker can serve {target_id!r}; workers serve "
                f"{[sorted(svc.scope) for svc in self._services]}"
            )
        ready = [svc for svc in candidates if svc.ready]
        if not ready:
            raise ServiceNotReady(
                next(svc.error or f"worker {svc.index} is {svc.state.value}" for svc in candidates)
            )
        free = [svc for svc in ready if svc.inflight < svc.capacity]
        if not free:
            raise ServiceBusy(
                f"every worker that can serve {target_id!r} is at its limit of "
                f"{max(svc.capacity for svc in ready)} requests"
            )
        return min(free, key=lambda svc: _route_key(svc, target_id))

    async def synthesize(
        self,
        resolution: Resolution,
        text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
    ) -> tuple[SynthesisService, SynthResult]:
        """Route and synthesize; the worker comes back for the response headers.

        The pick and the admit are back to back: see `_pick`.
        """
        svc = self._pick(resolution.manifest.id)
        result = await svc.synthesize(resolution, text, seed=seed, speed=speed)
        return svc, result

    def stream(
        self,
        resolution: Resolution,
        text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
    ) -> WorkerStream:
        """Route a streamed request, picking during the first `__anext__`.

        Handing back an object rather than an async generator keeps the pick in
        the same synchronous stretch as the admit: see `_pick`.
        """
        chosen: list[SynthesisService] = []

        async def forward() -> AsyncGenerator[SynthResult, None]:
            svc = self._pick(resolution.manifest.id)
            chosen.append(svc)
            async for fragment in svc.stream(resolution, text, seed=seed, speed=speed):
                yield fragment

        return WorkerStream(forward(), chosen)

    async def ensure_loaded(self, model_id: str) -> tuple[SynthesisService, float | None]:
        """Pre-warm `model_id` on a worker that can take it.

        A worker already committed to it answers as-is, so pre-warming the
        station's usual voice costs nothing and moves nothing.
        """
        held = [
            svc
            for svc in self._services
            if svc.ready and svc.accepts(model_id) and svc.committed_model_id == model_id
        ]
        if held:
            return min(held, key=lambda svc: svc.index), None
        svc = self._pick(model_id)
        took = await svc.ensure_loaded(model_id)
        return svc, took


def _route_key(svc: SynthesisService, target_id: str) -> tuple[int, int, int]:
    """Tier, then load, then index: idle and holding the bundle, idle, holding
    it with the least queued, least queued."""
    holding = svc.committed_model_id == target_id
    idle = svc.inflight == 0
    tier = (0 if holding else 1) if idle else (2 if holding else 3)
    return (tier, svc.inflight, svc.index)


def _plan(catalog: Catalog, spec: WorkerSpec, index: int) -> WorkerPlan:
    home, scope, pinned = _resolve_target(catalog, spec)
    device, env = _worker_env(spec, index)
    return WorkerPlan(home=home, scope=scope, pinned=pinned, device=device, env=env)


def _resolve_target(catalog: Catalog, spec: WorkerSpec) -> tuple[str, frozenset[str], bool]:
    """The bundle a worker starts on and every bundle it may serve.

    Naming a bundle pins the worker to it: it loads that bundle and never swaps,
    so the voice is always hot there. Other workers whose scope includes the
    bundle can still take it when the pinned one is busy. Naming an engine gives
    the worker that engine's whole scope, retargeting between its bundles.
    """
    if spec.model is None:
        engine = catalog.models[catalog.default_model].backend
        scope = frozenset(m.id for m in catalog.backend_scope(engine).manifests)
        return catalog.default_model, scope, False

    try:
        resolved = catalog.resolve_scope(spec.model)
    except CatalogError as exc:
        raise ValueError(
            f"VOX_WORKERS entry {spec.device}@{spec.model}: {exc}; "
            f"name a bundle {sorted(catalog.models)}, an alias {sorted(catalog.aliases)}, "
            f"an engine {catalog.backends()}, or omit it for the default engine"
        ) from exc
    # The scope's head is where an unqualified voice resolves, and the default
    # model keeps its role when the scope serves it.
    return resolved.head.id, frozenset(m.id for m in resolved.manifests), resolved.pinned


def _worker_env(spec: WorkerSpec, index: int) -> tuple[str, dict[str, str]]:
    """The child's CUDA environment, so a worker sees only its own card.

    The engine is always told `cuda:0` and the child is given exactly one device.
    """
    if spec.device == "cpu":
        return "cpu", {"CUDA_VISIBLE_DEVICES": ""}
    visible = visible_device(spec.device, f"VOX_WORKERS worker {index}")
    return "cuda:0", child_env(visible)


def _warn_unserved(catalog: Catalog, services: Sequence[SynthesisService]) -> None:
    reachable = {mid for svc in services for mid in svc.scope}
    unreachables = sorted(set(catalog.models) - reachable)
    if unreachables:
        log.warning("no worker can serve %s; name their engine in VOX_WORKERS", unreachables)
