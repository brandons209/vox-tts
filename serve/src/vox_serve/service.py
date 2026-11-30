"""Lifecycle and scheduling around a loaded backend.

Two jobs. First, keep the blocking CUDA call off the event loop, so a 4-second
synthesis does not stall health checks. Second, make sure only one synthesis
runs at a time, because the one loaded GPU model is not safe to share across
concurrent calls, without letting a burst of Home Assistant notifications queue
without bound.

Serialization is the executor's single worker, not a semaphore. A semaphore
would release on cancellation while the thread is still inside the model.

`stream` holds that same worker for the whole life of its generator, so the
invariant survives unchanged: fragments cross into the event loop through a
queue, but the model itself is still only ever running once.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

from .backends import Backend, BackendError, SynthRequest, SynthResult
from .catalog import Catalog, Resolution
from .manifest import ModelManifest
from .settings import Settings
from .worker import ProcessBackend, WorkerDied

log = logging.getLogger(__name__)

# How long to wait before reloading a worker that died, per consecutive
# failure. The last value is the ceiling: a machine with no GPU left is not
# helped by a faster retry.
RESTART_BACKOFF_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0)


def op_timeout_s(settings: Settings) -> float:
    """A child's budget for one op, generous against the caller's own deadline.

    The request times out first, so a live child is never cut off; this is the
    backstop for a child that stops answering at all, which would otherwise park
    its worker thread forever.
    """
    return max(2 * settings.request_timeout_s, 60.0)


class State(str, Enum):
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


class ServiceBusy(RuntimeError):
    """The queue is full; the caller should retry."""


class ServiceNotReady(RuntimeError):
    """Weights are still loading, or loading failed."""


class ModelNotLoaded(RuntimeError):
    """A request resolved to a bundle outside the scope of every worker asked."""


class SynthesisTimeout(RuntimeError):
    """Synthesis exceeded the configured ceiling."""


class _Job:
    """One request's turn on the worker thread, which its caller may give up.

    The caller can time out or hang up while the job is queued or running, and
    the lock decides which happened first. A job given up before its turn skips
    its synthesis, and a cancel is only sent while the job holds the engine:
    the engine's cancel flag is shared, so cancelling for a queued or finished
    request would stop whichever request holds the engine.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = False
        self._finished = False
        self._abandoned = False

    def begin(self) -> bool:
        """Worker thread: take the turn. False if the caller already gave up."""
        with self._lock:
            if self._abandoned:
                return False
            self._started = True
            return True

    def finish(self) -> None:
        """Worker thread: the engine is done with this job."""
        with self._lock:
            self._finished = True

    def abandon(self, cancel: Callable[[], None] | None = None) -> bool:
        """Event loop: give the job up. True if it has started.

        `cancel` runs only if the job still holds the engine, and under the
        lock, so the worker cannot finish this job and start the next one
        between the check and the call.
        """
        with self._lock:
            self._abandoned = True
            if cancel is not None and self._started and not self._finished:
                cancel()
            return self._started


class SynthesisService:
    """One worker: one loaded bundle, one engine, one queue.

    A pool of these shares the requests; each one owns a `ProcessBackend` child
    and the state of the bundle that child holds.
    """

    def __init__(
        self,
        catalog: Catalog,
        settings: Settings,
        backend: Backend | None = None,
        *,
        index: int = 0,
        home_model: str | None = None,
        scope: frozenset[str] | None = None,
        pinned: bool = False,
        device: str,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.catalog = catalog
        self.settings = settings
        self._index = index
        self._device = device
        # The physical card, as the child's CUDA_VISIBLE_DEVICES names it: every
        # GPU worker's engine is told `cuda:0`, so `device` alone cannot say.
        self._gpu = (env or {}).get("CUDA_VISIBLE_DEVICES") or None
        self._pinned = pinned
        self._home_model = home_model or catalog.default_model
        self.model_id = self._home_model
        if self.model_id not in catalog.models:
            raise ModelNotLoaded(f"worker {index}: unknown home bundle {self.model_id!r}")
        if scope is None:
            home = catalog.models[self.model_id]
            scope = frozenset(m.id for m in catalog.models.values() if home.can_retarget_to(m))
        self._scope = frozenset(scope)
        self._committed_model_id = self.model_id
        manifest = catalog.models[self.model_id]
        if backend is None:
            # Production: the engine runs in a child process, and this service
            # is what restarts it. `manifest.id` is the bundle it starts on.
            self._backend: Backend = ProcessBackend(
                manifest,
                index=index,
                options=settings.backend_options(device),
                extra_backends=settings.extra_backend_map,
                env=env,
                log_level=settings.log_level,
                on_death=self._on_backend_death,
                python=settings.backend_python_for(manifest.backend),
                load_timeout_s=settings.load_timeout_s,
                op_timeout_s=op_timeout_s(settings),
            )
        else:
            self._backend = backend
        self._state = State.LOADING
        self._error: str | None = None
        self._last_synthesis_s: float | None = None
        self._last_first_chunk_s: float | None = None
        self._last_retarget_s: float | None = None
        self._inflight = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vox-synth")
        self._load_task: asyncio.Task[None] | None = None
        # The loop, captured the first time anything runs on it, so a death
        # reported from the proxy's thread can be handed back to us.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._restart_task: asyncio.Task[None] | None = None
        # Set when a child dies while a restart is already running, so the
        # restart does not report ready on a child that is already gone.
        self._died_during_restart = False
        self._backoff_index = 0

    # -- state -------------------------------------------------------------

    @property
    def index(self) -> int:
        """Position in the pool, matching the worker's child index."""
        return self._index

    @property
    def device(self) -> str:
        """The device keyword this worker's engine was built with."""
        return self._device

    @property
    def gpu(self) -> str | None:
        """The card this worker's child sees, or None for a CPU worker."""
        return self._gpu

    @property
    def pinned(self) -> bool:
        """Whether this worker is confined to its home bundle."""
        return self._pinned

    @property
    def scope(self) -> frozenset[str]:
        """Bundle ids this worker may serve."""
        return self._scope

    @property
    def inflight(self) -> int:
        """Requests admitted and not finished, including queued ones."""
        return self._inflight

    @property
    def state(self) -> State:
        return self._state

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def ready(self) -> bool:
        return self._state is State.READY

    @property
    def last_synthesis_s(self) -> float | None:
        return self._last_synthesis_s

    @property
    def last_first_chunk_s(self) -> float | None:
        """Time to the first audio fragment of the last streamed request."""
        return self._last_first_chunk_s

    @property
    def last_retarget_s(self) -> float | None:
        """How long the last checkpoint swap took."""
        return self._last_retarget_s

    @property
    def committed_model_id(self) -> str:
        """The bundle the worker will hold once everything admitted has run.

        `model_id` is what is loaded right now, so while the worker is behind it
        lags the queue. This is the target the service has promised, which is what
        a caller deciding whether to prewarm needs.
        """
        return self._committed_model_id

    @property
    def capacity(self) -> int:
        """One in flight plus however many are allowed to wait."""
        return 1 + self.settings.max_queue

    def is_loaded(self, model_id: str) -> bool:
        """Whether this bundle is the one currently targeted."""
        return model_id == self.model_id and self.ready

    def can_serve(self, model_id: str) -> bool:
        """Whether this bundle is servable now, retargeting if it has to."""
        return self.ready and self.accepts(model_id)

    def accepts(self, model_id: str) -> bool:
        """Whether this bundle is in this worker's scope, readiness aside.

        Routing needs the scope question answered while a worker is still
        loading, so a request for a bundle it will serve waits (503) rather than
        being refused (400).
        """
        return self._refusal(model_id) is None

    def _refusal(self, target_id: str) -> str | None:
        """Why this worker cannot serve `target_id`, or None if it can.

        Scope and pinning are decided from the bundle ids alone, so a caller can
        ask the question from the event loop without touching engine state.
        """
        if target_id not in self._scope:
            return (
                f"worker {self._index} serves {sorted(self._scope)} and cannot retarget to "
                f"{target_id!r}: it needs a different engine or a different base model"
            )
        if self._pinned and target_id != self._home_model:
            return (
                f"worker {self._index} is pinned to {self._home_model!r} and will not "
                f"retarget to {target_id!r}"
            )
        return None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> asyncio.Task[None]:
        """Begin loading weights without blocking the server from binding."""
        self._loop = asyncio.get_running_loop()
        if self._load_task is None:
            self._load_task = asyncio.create_task(self.load())
        return self._load_task

    async def load(self) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        started = time.monotonic()
        try:
            await loop.run_in_executor(self._executor, self._backend.load)
            if self.settings.warmup:
                await loop.run_in_executor(self._executor, self._warmup)
        except Exception as exc:
            self._state = State.ERROR
            self._error = str(exc)
            log.exception("failed to load %s; retrying in %.0fs", self.model_id, self._backoff())
            # Retried like a crash: an upstream that is not up yet, or a card
            # another process still holds, is gone a minute later. A death
            # during the attempt may already have started the retry.
            if self._restart_task is None or self._restart_task.done():
                self._restart_task = asyncio.create_task(self._restart())
            return
        self._state = State.READY
        self._error = None
        self._last_synthesis_s = None
        log.info("%s ready in %.1fs", self.model_id, time.monotonic() - started)

    def _warmup(self) -> None:
        """Synthesize one throwaway line before reporting ready.

        Loading weights is not the expensive part of the first request: CUDA
        kernel selection and graph capture are, and they cost ~20s. Paying that
        here keeps it behind the 503 that /health is already returning, so the
        first real caller sees steady-state latency instead of a timeout.

        Warms the path `VOX_STREAM` selects; a request that overrides `stream`
        pays the first-call cost on the other path once. Both run in this
        worker thread and `stream` is an ordinary generator here, so neither
        needs the queue.
        """
        started = time.monotonic()
        manifest = self.catalog.models[self.model_id]
        request = SynthRequest(
            text="Warming up.",
            voice=manifest.voice(manifest.default_voice),
            seed=self._resolve_seed(None),
        )
        if self.settings.stream:
            for _ in self._backend.stream(request):
                pass
        else:
            self._backend.synthesize(request)
        log.info("warmup synthesis took %.1fs", time.monotonic() - started)

    async def aclose(self) -> None:
        if self._load_task is not None:
            self._load_task.cancel()
        if self._restart_task is not None:
            self._restart_task.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
        await asyncio.to_thread(self._backend.close)

    # -- worker death -------------------------------------------------------

    def _on_backend_death(self) -> None:
        """Called from the proxy's thread, so nothing here may touch service
        state; hand the restart to the loop.
        """
        loop = self._loop
        if loop is None:
            return  # nothing was ever loaded on a loop, so nothing is serving
        loop.call_soon_threadsafe(self._handle_death)

    def _handle_death(self) -> None:
        if self._restart_task is not None and not self._restart_task.done():
            self._died_during_restart = True
            return
        self._state = State.LOADING
        self._error = "worker died; restarting"
        log.warning("worker died; reloading")
        self._restart_task = asyncio.create_task(self._restart())

    def _backoff(self) -> float:
        return RESTART_BACKOFF_S[min(self._backoff_index, len(RESTART_BACKOFF_S) - 1)]

    async def _restart(self) -> None:
        """Reload the worker, backing off, until it answers or we are closed.

        The reload goes into the same executor as every request, so it queues
        behind a synthesis still running rather than joining it. Requests
        admitted before the death fail on their own (the proxy is dead) and
        requests admitted after get a 503 from the LOADING state.
        """
        loop = self._loop or asyncio.get_running_loop()
        started = time.monotonic()
        while True:
            await asyncio.sleep(self._backoff())
            self._died_during_restart = False
            try:
                # A child that loaded and then failed its warmup is still
                # holding the engine; a second load into it would hold two.
                await asyncio.to_thread(self._backend.close)
                # Reload on the home bundle, not the one the proxy last held: a
                # bundle that kills the child on every synthesis would otherwise
                # be reloaded on every restart, forever.
                self._backend.manifest = self.catalog.models[self._home_model]
                await loop.run_in_executor(self._executor, self._backend.load)
                self.model_id = self._committed_model_id = self._home_model
                if self.settings.warmup:
                    await loop.run_in_executor(self._executor, self._warmup)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._state = State.ERROR
                self._error = str(exc)
                self._backoff_index += 1
                log.exception("worker reload failed; retrying in %.0fs", self._backoff())
                continue
            if self._died_during_restart:
                self._backoff_index += 1
                log.warning("worker died again while reloading; reloading once more")
                continue
            self._state = State.READY
            self._error = None
            self._backoff_index = 0
            log.info("worker reloaded %s in %.1fs", self.model_id, time.monotonic() - started)
            return

    # -- synthesis ---------------------------------------------------------

    async def synthesize(
        self,
        resolution: Resolution,
        text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
    ) -> SynthResult:
        request, target = self._admit(resolution, text, seed=seed, speed=speed)

        job = _Job()
        self._inflight += 1
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self._executor, self._run, job, target, request)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(future), timeout=self.settings.request_timeout_s
            )
        except BaseException as exc:
            self._give_up(job, future)
            if isinstance(exc, asyncio.TimeoutError):
                raise SynthesisTimeout(
                    f"synthesis exceeded {self.settings.request_timeout_s:g}s"
                ) from exc
            raise
        self._inflight -= 1
        if result is None:  # only an abandoned job returns None
            raise RuntimeError(f"worker {self._index}: synthesis job was abandoned")
        self._last_synthesis_s = time.monotonic() - started
        return result

    def _give_up(
        self,
        job: _Job,
        future: asyncio.Future[SynthResult | None] | asyncio.Future[None],
        cancel: Callable[[], None] | None = None,
    ) -> None:
        """The caller stopped waiting: free its slot once the worker has.

        A job still queued skips its synthesis, so its slot is free now. One
        already running holds the worker until it returns, and routing reads
        `inflight`, so its slot stays taken until then. `cancel` asks a running
        engine to stop early; see `_Job.abandon`.
        """
        if future.done() or not job.abandon(cancel):
            self._inflight -= 1
            return

        def release(_: object) -> None:
            self._inflight -= 1

        future.add_done_callback(release)

    async def stream(
        self,
        resolution: Resolution,
        text: str,
        *,
        seed: int | None = None,
        speed: float = 1.0,
    ) -> AsyncIterator[SynthResult]:
        """Yield fragments as the backend decodes them.

        The generator runs in the executor's one worker and hands fragments
        across through a queue, so the model stays serialized exactly as it is
        for `synthesize`. The timeout is per fragment rather than per request:
        once audio is flowing, a slow utterance is not a stuck one.
        """
        request, target = self._admit(resolution, text, seed=seed, speed=speed)

        loop = asyncio.get_running_loop()
        # Fragments, then either an exception or the None sentinel. Unbounded is
        # fine: max_input_chars caps an utterance at a few MB of int16.
        queue: asyncio.Queue[SynthResult | BaseException | None] = asyncio.Queue()
        job = _Job()

        def pump() -> None:
            try:
                # The swap runs even for a job given up in the queue, so the
                # worker ends up holding the bundle `_admit` committed it to.
                self._apply_retarget(target)
                if not job.begin():
                    return
                for fragment in self._backend.stream(request):
                    loop.call_soon_threadsafe(queue.put_nowait, fragment)
            except BaseException as exc:  # surfaced to the consumer, not swallowed
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                job.finish()
                loop.call_soon_threadsafe(queue.put_nowait, None)

        self._inflight += 1
        started = time.monotonic()
        first = True
        done = False
        future = loop.run_in_executor(self._executor, pump)
        try:
            while True:
                try:
                    item = await asyncio.wait_for(
                        queue.get(), timeout=self.settings.request_timeout_s
                    )
                except asyncio.TimeoutError as exc:
                    raise SynthesisTimeout(
                        f"no audio for {self.settings.request_timeout_s:g}s"
                    ) from exc
                if item is None:
                    done = True
                    if first:
                        # The engine produced nothing and raised nothing; without
                        # this the caller gets a bare 500 with no error body.
                        raise BackendError(f"worker {self._index}: the engine returned no audio")
                    break
                if isinstance(item, BaseException):
                    done = True
                    raise item
                if first:
                    self._last_first_chunk_s = time.monotonic() - started
                    first = False
                yield item
            self._last_synthesis_s = time.monotonic() - started
        finally:
            # Nothing here awaits: the caller gets its error now, and a lost
            # decrement never comes back (`capacity` of them and every request
            # is a 503 until the process restarts).
            if done:
                self._inflight -= 1
            else:
                # Timed out, or the consumer stopped early, usually a
                # disconnected client. A generating engine is told to stop at
                # the next fragment.
                self._give_up(job, future, cancel=self._backend.cancel)

    def _admit(
        self,
        resolution: Resolution,
        text: str,
        *,
        seed: int | None,
        speed: float,
    ) -> tuple[SynthRequest, ModelManifest]:
        """Reject what cannot be served, then build the fully-resolved request.

        Returns the bundle to serve alongside the request, and commits the
        service to it: the worker retargets to that bundle before synthesizing,
        so a queued request gets the weights it asked for rather than whatever
        the worker held when it was admitted. Recording the commitment here, on
        the event loop and in arrival order, is what keeps queued requests for
        different bundles from collapsing onto the first one.
        """
        if not self.ready:
            raise ServiceNotReady(self._error or f"model is {self._state.value}")

        target = resolution.manifest
        refused = self._refusal(target.id)
        if refused is not None:
            raise ModelNotLoaded(refused)

        if self._inflight >= self.capacity:
            raise ServiceBusy(
                f"{self._inflight} requests in flight or queued, limit {self.capacity}"
            )
        request = SynthRequest(
            text=text,
            voice=resolution.voice,
            seed=self._resolve_seed(seed),
            speed=speed,
        )
        self._committed_model_id = target.id
        return request, target

    # -- retargeting -------------------------------------------------------

    def _run(self, job: _Job, target: ModelManifest, request: SynthRequest) -> SynthResult | None:
        """Swap checkpoints if needed, then synthesize, in one worker job.

        One job rather than two on purpose. The swap cannot be separated from
        the request that asked for it, so it needs no queue slot of its own and
        cannot leak one, which is why `_inflight` accounting is kept this boring.

        The swap runs even when the caller gave up while the job was queued, so
        the worker ends up holding the bundle `_admit` committed it to; only the
        synthesis is skipped, and None is returned to nobody.
        """
        self._apply_retarget(target)
        if not job.begin():
            return None
        return self._backend.synthesize(request)

    def _apply_retarget(self, target: ModelManifest) -> None:
        """Point the loaded engine at `target`. Runs on the worker thread, so
        the comparison against `self.model_id` reads what the engine actually
        holds.
        """
        if target.id == self.model_id:
            return
        started = time.monotonic()
        try:
            self._backend.retarget(target)
        except WorkerDied as exc:
            # A worker-side retarget failure kills the child, which is already
            # restarting it. Marking the service permanently dead here would
            # stop that restart from ever being noticed.
            log.warning("retarget to %s killed the worker: %s", target.id, exc)
            raise
        except Exception as exc:
            # The engine can now hold one bundle's first stage over another's
            # second, which no manifest describes. There is no rolling that
            # back, and answering the next request from it would mean answering
            # in a voice that is half of each, so stop serving instead.
            self._state = State.ERROR
            self._error = f"retarget from {self.model_id!r} to {target.id!r} failed: {exc}"
            log.exception("retarget to %s failed; the loaded model is now undefined", target.id)
            raise
        self.model_id = target.id
        self._last_retarget_s = time.monotonic() - started
        log.info("retargeted to %s in %.2fs", target.id, self._last_retarget_s)

    async def ensure_loaded(self, model_id: str) -> float | None:
        """Retarget ahead of time, so the next request does not pay for it.

        A caller that knows which voice comes next (a DJ handing off between
        characters) can pay the swap during the previous track instead of at the
        top of the next line. Returns the time it took, or None if that
        bundle is already the target, including one a queued request committed to.
        """
        if not self.ready:
            raise ServiceNotReady(self._error or f"model is {self._state.value}")
        target = self.catalog.models.get(model_id)
        if target is None:
            raise ModelNotLoaded(f"unknown model {model_id!r}")
        if target.id == self._committed_model_id:
            return None
        refused = self._refusal(target.id)
        if refused is not None:
            raise ModelNotLoaded(refused)
        if self._inflight >= self.capacity:
            raise ServiceBusy(
                f"{self._inflight} requests in flight or queued, limit {self.capacity}"
            )

        self._inflight += 1
        self._committed_model_id = target.id
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self._apply_retarget, target)
        finally:
            self._inflight -= 1
        return self._last_retarget_s

    def _resolve_seed(self, seed: int | None) -> int:
        """Per-request seed, else the pinned one, else let the engine pick.

        -1 is the "unseeded" sentinel, which is the right default: a fixed seed
        would make every rendering of a sentence identical.
        """
        if seed is not None:
            return seed
        if self.settings.seed is not None:
            return self.settings.seed
        return -1
