from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from typing import Any

import numpy as np
import pytest

from vox_serve.backends import SynthResult
from vox_serve.catalog import Catalog
from vox_serve.manifest import ModelManifest
from vox_serve.service import (
    ModelNotLoaded,
    ServiceBusy,
    ServiceNotReady,
    State,
    SynthesisService,
    SynthesisTimeout,
)
from vox_serve.settings import Settings

from .conftest import SAMPLE_RATE, FakeBackend


def make_service(
    catalog: Catalog, settings: Settings, backend: Any | None = None
) -> SynthesisService:
    backend = backend or FakeBackend(catalog.models[catalog.default_model])
    return SynthesisService(catalog, settings, backend=backend, device="cpu")


async def test_starts_loading_and_becomes_ready(catalog: Catalog, settings: Settings) -> None:
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)

    assert service.state is State.LOADING
    assert not service.ready
    assert not service.is_loaded("model_a")

    await service.load()

    assert service.state is State.READY
    assert service.ready
    assert backend.loaded
    assert service.is_loaded("model_a")
    assert not service.is_loaded("model_b")
    await service.aclose()


async def test_a_failing_load_leaves_the_service_unready(
    catalog: Catalog, settings: Settings
) -> None:
    """A broken backend must surface on /health, not take the process down."""

    class Broken(FakeBackend):
        def load(self) -> None:
            raise RuntimeError("no such checkpoint")

    service = make_service(catalog, settings, Broken(catalog.models["model_a"]))
    await service.load()

    assert service.state is State.ERROR
    assert service.error == "no such checkpoint"
    with pytest.raises(ServiceNotReady, match="no such checkpoint"):
        await service.synthesize(catalog.resolve(), "hello")
    await service.aclose()


async def test_start_is_idempotent(catalog: Catalog, settings: Settings) -> None:
    service = make_service(catalog, settings)
    first = service.start()
    assert service.start() is first
    await first
    assert service.ready
    await service.aclose()


async def test_synthesis_before_ready_is_refused(catalog: Catalog, settings: Settings) -> None:
    service = make_service(catalog, settings)
    with pytest.raises(ServiceNotReady, match="loading"):
        await service.synthesize(catalog.resolve(), "hello")
    await service.aclose()


async def test_a_sibling_bundle_is_retargeted_rather_than_refused(
    catalog: Catalog, settings: Settings
) -> None:
    """Both bundles run on the same engine, so asking for the other swaps weights."""
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    result = await service.synthesize(catalog.resolve(model="model_b"), "hello")

    assert result.samples.size
    assert backend.retargets == ["model_b"]
    assert service.model_id == "model_b"
    assert service.last_retarget_s is not None
    await service.aclose()


async def test_a_bundle_already_loaded_is_not_retargeted_again(
    catalog: Catalog, settings: Settings
) -> None:
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    await service.synthesize(catalog.resolve(model="model_b"), "hello")
    await service.synthesize(catalog.resolve(model="model_b"), "again")

    assert backend.retargets == ["model_b"]
    await service.aclose()


async def test_a_bundle_needing_another_engine_is_still_refused(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    """The guard that keeps a swap from answering in half of each voice."""
    backend = FakeBackend(mixed_catalog.models["model_a"])
    service = make_service(mixed_catalog, mixed_settings, backend)
    await service.load()

    with pytest.raises(ModelNotLoaded, match="cannot retarget to 'other_engine'"):
        await service.synthesize(mixed_catalog.resolve(model="other_engine"), "hello")

    assert backend.retargets == []
    assert service.model_id == "model_a"
    await service.aclose()


async def test_a_failed_retarget_stops_the_service(catalog: Catalog, settings: Settings) -> None:
    """Half a swap is two voices at once, so it must not be served past."""

    class Failing(FakeBackend):
        def retarget(self, manifest: ModelManifest) -> None:
            raise RuntimeError("truncated checkpoint")

    service = make_service(catalog, settings, Failing(catalog.models["model_a"]))
    await service.load()

    with pytest.raises(RuntimeError, match="truncated checkpoint"):
        await service.synthesize(catalog.resolve(model="model_b"), "hello")

    assert service.state is State.ERROR
    assert service.error is not None and "model_b" in service.error
    with pytest.raises(ServiceNotReady):
        await service.synthesize(catalog.resolve(model="model_a"), "hello")
    await service.aclose()


async def test_ensure_loaded_prewarms_without_synthesizing(
    catalog: Catalog, settings: Settings
) -> None:
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    took = await service.ensure_loaded("model_b")

    assert took is not None
    assert backend.retargets == ["model_b"]
    assert backend.requests == []
    # Already loaded now, so a second call reports no work rather than redoing it.
    assert await service.ensure_loaded("model_b") is None
    assert backend.retargets == ["model_b"]
    await service.aclose()


async def test_ensure_loaded_releases_its_queue_slot(catalog: Catalog, settings: Settings) -> None:
    """A prewarm is the one retarget with a slot of its own, so it must give it back."""
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    for model_id in ("model_b", "model_a") * (service.capacity + 2):
        await service.ensure_loaded(model_id)

    result = await service.synthesize(catalog.resolve(model="model_a"), "hello")
    assert result.samples.size
    await service.aclose()


class Recording(FakeBackend):
    """Records which bundle's weights were loaded when each request was served."""

    def __init__(self, manifest: ModelManifest, **kwargs: Any) -> None:
        super().__init__(manifest, **kwargs)
        self.served: list[str] = []

    def synthesize(self, request: Any) -> Any:
        self.served.append(self.manifest.id)
        return super().synthesize(request)

    def stream(self, request: Any) -> Any:
        self.served.append(self.manifest.id)
        yield from super().stream(request)


async def test_a_queued_request_is_served_by_the_bundle_it_asked_for(
    catalog: Catalog, settings: Settings
) -> None:
    """Requests admitted behind a busy worker keep the bundle each asked for.

    Admission records a commitment per request; it is not a comparison against
    whatever the worker happens to hold when it gets there.
    """

    class Slow(Recording):
        def synthesize(self, request: Any) -> Any:
            time.sleep(0.2)
            return super().synthesize(request)

    backend = Slow(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    await asyncio.gather(
        service.synthesize(catalog.resolve(model="model_a"), "a"),
        service.synthesize(catalog.resolve(model="model_b"), "b"),
        service.synthesize(catalog.resolve(model="model_a"), "c"),
    )

    assert backend.served == ["model_a", "model_b", "model_a"]
    assert service.model_id == "model_a"
    await service.aclose()


async def test_a_queued_stream_is_served_by_the_bundle_it_asked_for(
    catalog: Catalog, settings: Settings
) -> None:
    class Slow(Recording):
        def stream(self, request: Any) -> Any:
            time.sleep(0.2)
            yield from super().stream(request)

    backend = Slow(catalog.models["model_a"], fragments=2)
    service = make_service(catalog, settings, backend)
    await service.load()

    await asyncio.gather(
        drain(service.stream(catalog.resolve(model="model_a"), "a")),
        drain(service.stream(catalog.resolve(model="model_b"), "b")),
        drain(service.stream(catalog.resolve(model="model_a"), "c")),
    )

    assert backend.served == ["model_a", "model_b", "model_a"]
    assert service.model_id == "model_a"
    await service.aclose()


async def test_committed_model_id_reports_the_bundle_the_worker_will_hold(
    catalog: Catalog, settings: Settings
) -> None:
    """The queue's target is readable while the worker is behind."""

    class Blocked(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            time.sleep(0.2)
            return super().synthesize(request)

    service = make_service(catalog, settings, Blocked(catalog.models["model_a"]))
    await service.load()
    assert service.committed_model_id == "model_a"

    busy = asyncio.create_task(service.synthesize(catalog.resolve(model="model_a"), "a"))
    queued = asyncio.create_task(service.synthesize(catalog.resolve(model="model_b"), "b"))
    await asyncio.sleep(0.01)  # let both admissions run
    assert service.committed_model_id == "model_b"
    assert service.model_id == "model_a"

    await asyncio.gather(busy, queued)
    assert service.committed_model_id == "model_b"
    assert service.model_id == "model_b"
    await service.aclose()


async def test_ensure_loaded_counts_a_swap_it_already_queued(
    catalog: Catalog, settings: Settings
) -> None:
    """A prewarm behind a busy worker is already coming, so it reports no work."""

    class Blocked(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            time.sleep(0.2)
            return super().synthesize(request)

    backend = Blocked(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    busy = asyncio.create_task(service.synthesize(catalog.resolve(model="model_a"), "a"))
    queued = asyncio.create_task(service.synthesize(catalog.resolve(model="model_b"), "b"))
    await asyncio.sleep(0.01)
    assert service.committed_model_id == "model_b"

    assert await service.ensure_loaded("model_b") is None
    assert backend.retargets == []

    await asyncio.gather(busy, queued)
    assert backend.retargets == ["model_b"]
    await service.aclose()


async def test_result_and_timing(catalog: Catalog, settings: Settings) -> None:
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    result = await service.synthesize(catalog.resolve(voice="only_a"), "hello")

    assert result.sample_rate == 32_000
    assert len(result.samples) > 0
    assert service.last_synthesis_s is not None and service.last_synthesis_s >= 0
    assert backend.requests[0].text == "hello"
    assert backend.requests[0].voice.name == "only_a"
    await service.aclose()


async def test_calls_never_overlap(catalog: Catalog, settings: Settings) -> None:
    """The loaded GPU model is not safe to share, so this is a correctness gate."""

    class Slow(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            time.sleep(0.05)
            return super().synthesize(request)

    backend = Slow(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    resolution = catalog.resolve()
    await asyncio.gather(*(service.synthesize(resolution, f"line {i}") for i in range(5)))

    assert backend.max_concurrent == 1
    assert len(backend.requests) == 5
    await service.aclose()


async def test_queue_depth_is_bounded(catalog: Catalog, settings: Settings) -> None:
    class Slow(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            time.sleep(0.2)
            return super().synthesize(request)

    service = make_service(catalog, settings, Slow(catalog.models["model_a"]))
    await service.load()
    assert service.capacity == 5  # one in flight plus max_queue=4

    resolution = catalog.resolve()
    results = await asyncio.gather(
        *(service.synthesize(resolution, f"line {i}") for i in range(6)),
        return_exceptions=True,
    )

    rejected = [r for r in results if isinstance(r, ServiceBusy)]
    assert len(rejected) == 1
    assert "limit 5" in str(rejected[0])
    await service.aclose()


async def test_zero_queue_still_accepts_one(catalog: Catalog, models_dir: Any) -> None:
    settings = Settings(models_dir=models_dir, default_model="model_a", max_queue=0)
    service = make_service(catalog, settings)
    await service.load()
    assert service.capacity == 1
    result = await service.synthesize(catalog.resolve(), "hello")
    # Content, not just an object: a zero-length result would satisfy `is not
    # None` while shipping silence.
    assert len(result.samples) > 0
    assert result.sample_rate > 0
    await service.aclose()


async def test_timeout_releases_the_caller(catalog: Catalog, models_dir: Any) -> None:
    settings = Settings(models_dir=models_dir, default_model="model_a", request_timeout_s=0.05)

    class Slow(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            time.sleep(0.4)
            return super().synthesize(request)

    service = make_service(catalog, settings, Slow(catalog.models["model_a"]))
    await service.load()
    with pytest.raises(SynthesisTimeout, match="0.05s"):
        await service.synthesize(catalog.resolve(), "hello")
    await service.aclose()


@pytest.mark.parametrize(
    ("configured", "requested", "expected"),
    [(None, None, -1), (None, 42, 42), (1337, None, 1337), (1337, 42, 42)],
)
async def test_seed_precedence(
    catalog: Catalog, models_dir: Any, configured: int | None, requested: int | None, expected: int
) -> None:
    """-1 is the engine's "pick one"; a fixed default would freeze every line."""
    settings = Settings(models_dir=models_dir, default_model="model_a", seed=configured)
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()
    await service.synthesize(catalog.resolve(), "hello", seed=requested)
    assert backend.requests[-1].seed == expected
    await service.aclose()


async def test_speed_is_passed_through(catalog: Catalog, settings: Settings) -> None:
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()
    await service.synthesize(catalog.resolve(), "hello", speed=1.25)
    assert backend.requests[-1].speed == 1.25
    await service.aclose()


async def test_aclose_is_safe_before_start(catalog: Catalog, settings: Settings) -> None:
    service = make_service(catalog, settings)
    await service.aclose()


async def test_warmup_runs_before_ready(catalog: Catalog, models_dir: Any) -> None:
    """The first CUDA call is the expensive one; pay it behind the 503."""
    settings = Settings(models_dir=models_dir, default_model="model_a", warmup=True)
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)

    await service.load()

    assert service.ready
    assert len(backend.requests) == 1
    assert backend.requests[0].text == "Warming up."
    assert backend.requests[0].voice.name == catalog.models["model_a"].default_voice
    # The throwaway must not be reported as a real synthesis timing.
    assert service.last_synthesis_s is None
    await service.aclose()


async def test_warmup_uses_whichever_path_will_serve_requests(
    catalog: Catalog, models_dir: Any
) -> None:
    """CUDA graph capture is paid per path, so warm the one that gets used."""
    settings = Settings(models_dir=models_dir, default_model="model_a", warmup=True, stream=False)

    class Tracked(FakeBackend):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.buffered = 0
            self.streamed = 0

        def synthesize(self, request: Any) -> Any:
            self.buffered += 1
            return super().synthesize(request)

        def stream(self, request: Any) -> Any:
            self.streamed += 1
            yield from super().stream(request)

    backend = Tracked(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    assert (backend.buffered, backend.streamed) == (1, 0)
    await service.aclose()


async def test_warmup_can_be_turned_off(catalog: Catalog, models_dir: Any) -> None:
    settings = Settings(models_dir=models_dir, default_model="model_a", warmup=False)
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)

    await service.load()

    assert service.ready
    assert backend.requests == []
    await service.aclose()


async def test_a_failing_warmup_leaves_the_service_unready(
    catalog: Catalog, models_dir: Any
) -> None:
    settings = Settings(models_dir=models_dir, default_model="model_a", warmup=True)

    class Broken(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            raise RuntimeError("CUDA out of memory")

        def stream(self, request: Any) -> Any:
            raise RuntimeError("CUDA out of memory")

    service = make_service(catalog, settings, Broken(catalog.models["model_a"]))
    await service.load()

    assert service.state is State.ERROR
    assert service.error == "CUDA out of memory"
    await service.aclose()


# -- streaming --------------------------------------------------------------


async def drain(agen: Any) -> list[Any]:
    return [fragment async for fragment in agen]


async def test_streaming_yields_fragments_that_rebuild_the_whole_utterance(
    catalog: Catalog, settings: Settings
) -> None:
    backend = FakeBackend(catalog.models["model_a"], fragments=3)
    service = make_service(catalog, settings, backend)
    await service.load()

    fragments = await drain(service.stream(catalog.resolve(voice="only_a"), "hello"))

    assert len(fragments) == 3
    assert all(f.sample_rate == 32_000 for f in fragments)
    # The point of the fake: streamed audio is the buffered audio, in pieces.
    rebuilt = np.concatenate([f.samples for f in fragments])
    assert np.array_equal(rebuilt, backend.tone())
    assert backend.requests[-1].voice.name == "only_a"
    await service.aclose()


async def test_streaming_records_both_timings(catalog: Catalog, settings: Settings) -> None:
    """first-chunk vs total is the whole argument for streaming, on /health.

    The gap has to be real. Both timings merely existing, or both being taken at
    the end, would still satisfy `first <= total` and would make the number
    /health reports meaningless while looking healthy.
    """

    class Dawdling(FakeBackend):
        """Slow to the first fragment, and slow again before the last one.

        The second delay is what keeps the strict comparison below off the
        clock's resolution: without it the tail is instantaneous and the two
        timings differ by microseconds.
        """

        def stream(self, request: Any) -> Any:
            time.sleep(0.05)
            for fragment in super().stream(request):
                yield fragment
                time.sleep(0.02)

    service = make_service(catalog, settings, Dawdling(catalog.models["model_a"], fragments=3))
    await service.load()

    await drain(service.stream(catalog.resolve(), "hello"))

    assert service.last_first_chunk_s is not None
    assert service.last_synthesis_s is not None
    assert service.last_first_chunk_s >= 0.05
    # Strict: measured at the first fragment, not at completion.
    assert service.last_first_chunk_s < service.last_synthesis_s
    await service.aclose()


async def test_streaming_calls_never_overlap(catalog: Catalog, settings: Settings) -> None:
    """The queue bridges threads; it must not also let two syntheses run."""

    class Slow(FakeBackend):
        def stream(self, request: Any) -> Any:
            time.sleep(0.05)
            yield from super().stream(request)

    backend = Slow(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    resolution = catalog.resolve()
    await asyncio.gather(*(drain(service.stream(resolution, f"line {i}")) for i in range(5)))

    assert backend.max_concurrent == 1
    assert len(backend.requests) == 5
    await service.aclose()


async def test_streaming_queue_depth_is_bounded(catalog: Catalog, settings: Settings) -> None:
    class Slow(FakeBackend):
        def stream(self, request: Any) -> Any:
            time.sleep(0.2)
            yield from super().stream(request)

    service = make_service(catalog, settings, Slow(catalog.models["model_a"]))
    await service.load()

    resolution = catalog.resolve()
    results = await asyncio.gather(
        *(drain(service.stream(resolution, f"line {i}")) for i in range(6)),
        return_exceptions=True,
    )

    assert len([r for r in results if isinstance(r, ServiceBusy)]) == 1
    await service.aclose()


async def test_streaming_before_ready_is_refused(catalog: Catalog, settings: Settings) -> None:
    service = make_service(catalog, settings)
    with pytest.raises(ServiceNotReady, match="loading"):
        await drain(service.stream(catalog.resolve(), "hello"))
    await service.aclose()


async def test_streaming_a_sibling_bundle_retargets_before_the_first_fragment(
    catalog: Catalog, settings: Settings
) -> None:
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    fragments = await drain(service.stream(catalog.resolve(model="model_b"), "hello"))

    assert fragments
    assert backend.retargets == ["model_b"]
    assert service.model_id == "model_b"
    await service.aclose()


async def test_streaming_a_bundle_needing_another_engine_is_still_refused(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    service = make_service(mixed_catalog, mixed_settings)
    await service.load()
    with pytest.raises(ModelNotLoaded, match="cannot retarget to 'other_engine'"):
        await drain(service.stream(mixed_catalog.resolve(model="other_engine"), "hello"))
    await service.aclose()


async def test_a_hangup_mid_retarget_does_not_leak_a_queue_slot(
    catalog: Catalog, settings: Settings
) -> None:
    """A retarget rides in the same worker job as the request that asked for it,
    so it holds no slot of its own, but a client dropping while it runs still has
    to give back the slot the request took.
    """
    backend = FakeBackend(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    for model_id in ("model_b", "model_a") * (service.capacity + 2):
        stream = service.stream(catalog.resolve(model=model_id), "hello")
        await anext(stream)
        await stream.aclose()

    result = await service.synthesize(catalog.resolve(model="model_a"), "hello")
    assert result.samples.size
    await service.aclose()


async def test_a_backend_failure_mid_stream_reaches_the_caller(
    catalog: Catalog, settings: Settings
) -> None:
    class Failing(FakeBackend):
        def stream(self, request: Any) -> Any:
            yield from super().stream(request)
            raise RuntimeError("decoder exploded")

    service = make_service(catalog, settings, Failing(catalog.models["model_a"]))
    await service.load()

    with pytest.raises(RuntimeError, match="decoder exploded"):
        await drain(service.stream(catalog.resolve(), "hello"))
    await service.aclose()


async def test_a_stalled_stream_times_out_and_cancels(catalog: Catalog, models_dir: Any) -> None:
    """The ceiling is per fragment: a long utterance is not a stuck one."""
    settings = Settings(models_dir=models_dir, default_model="model_a", request_timeout_s=0.05)

    class Stalled(FakeBackend):
        def stream(self, request: Any) -> Any:
            time.sleep(0.4)
            yield from super().stream(request)

    backend = Stalled(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    with pytest.raises(SynthesisTimeout, match="0.05s"):
        await drain(service.stream(catalog.resolve(), "hello"))

    assert backend.cancelled >= 1
    await service.aclose()


async def test_hanging_up_early_cancels_and_frees_the_worker(
    catalog: Catalog, settings: Settings
) -> None:
    """A disconnected client must not leave the GPU decoding into nothing."""
    backend = Interruptible(catalog.models["model_a"], fragments=5)
    service = make_service(catalog, settings, backend)
    await service.load()

    agen = service.stream(catalog.resolve(), "hello")
    assert await anext(agen) is not None
    await agen.aclose()

    assert backend.cancelled >= 1
    # The worker is free again: the next caller is served rather than queued.
    assert len(await drain(service.stream(catalog.resolve(), "again"))) == 5
    await service.aclose()


async def test_hanging_up_after_the_last_fragment_cancels_nothing(
    catalog: Catalog, settings: Settings
) -> None:
    """Once the engine has finished a stream there is nothing to stop.

    The client can still be reading when the worker has moved on, so a cancel
    sent then would stop whichever request the engine is running next.
    """
    backend = FakeBackend(catalog.models["model_a"], fragments=3)
    service = make_service(catalog, settings, backend)
    await service.load()

    agen = service.stream(catalog.resolve(), "hello")
    for _ in range(3):
        await anext(agen)
    await asyncio.sleep(0.05)  # the engine is done; only the end marker is unread
    await agen.aclose()

    assert backend.cancelled == 0
    assert service.inflight == 0
    await service.aclose()


async def test_a_streamed_timeout_answers_now_and_frees_the_slot_later(
    catalog: Catalog, models_dir: Any
) -> None:
    """The 504 does not wait for an engine that ignores cancel; the slot does,
    because routing reads `inflight` and the worker is still busy."""
    import threading

    settings = Settings(
        models_dir=models_dir, default_model="model_a", warmup=False, request_timeout_s=0.2
    )
    release = threading.Event()

    class Stuck(FakeBackend):
        def stream(self, request: Any) -> Any:
            release.wait(5)
            yield SynthResult(SAMPLE_RATE, self.tone())

    service = make_service(catalog, settings, Stuck(catalog.models["model_a"]))
    await service.load()
    started = time.monotonic()
    with pytest.raises(SynthesisTimeout):
        await drain(service.stream(catalog.resolve(), "hello"))
    assert time.monotonic() - started < 1.0
    assert service.inflight == 1

    release.set()
    for _ in range(100):
        if service.inflight == 0:
            break
        await asyncio.sleep(0.02)
    assert service.inflight == 0
    assert len(await drain(service.stream(catalog.resolve(), "again"))) == 1
    await service.aclose()


async def test_a_failed_first_load_is_retried(
    catalog: Catalog, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An upstream not up yet, or a card still held, clears on its own."""
    from vox_serve import service as service_module

    monkeypatch.setattr(service_module, "RESTART_BACKOFF_S", (0.05,))

    class FlakyOnce(FakeBackend):
        attempts = 0
        closes = 0

        def load(self) -> None:
            FlakyOnce.attempts += 1
            if FlakyOnce.attempts == 1:
                raise RuntimeError("CUDA out of memory")
            super().load()

        def close(self) -> None:
            FlakyOnce.closes += 1

    service = make_service(catalog, settings, FlakyOnce(catalog.models["model_a"]))
    await service.load()
    assert service.state is State.ERROR
    for _ in range(100):
        if service.ready:
            break
        await asyncio.sleep(0.02)
    assert service.ready
    assert FlakyOnce.attempts == 2
    # The retry retires whatever the failed attempt left before loading again.
    assert FlakyOnce.closes >= 1
    await service.aclose()


def test_the_unseeded_sentinel_does_not_pin_indextts_to_one_sample() -> None:
    """-1 means "unseeded", and torch treats it as an ordinary fixed seed.

    Honouring the sentinel froze every unseeded request onto a single sample, so
    a line that generated badly generated badly forever rather than once.
    """
    from vox_serve.backends.indextts import pins_the_rng

    assert not pins_the_rng(-1)
    assert pins_the_rng(0)
    assert pins_the_rng(1337)


async def test_a_death_during_a_restart_is_not_lost(
    catalog: Catalog, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from vox_serve import service as service_module

    monkeypatch.setattr(service_module, "RESTART_BACKOFF_S", (0.0,))
    gate = threading.Event()
    loads = 0

    class GatedLoad(FakeBackend):
        def load(self) -> None:
            nonlocal loads
            loads += 1
            if loads == 2:
                gate.wait(5)
            super().load()

    service = make_service(catalog, settings, GatedLoad(catalog.models["model_a"]))
    await service.load()
    service._handle_death()
    while loads < 2:
        await asyncio.sleep(0.01)
    # The reloaded child dies before the restart has reported it.
    service._handle_death()
    gate.set()
    for _ in range(200):
        if service.ready:
            break
        await asyncio.sleep(0.01)

    assert service.ready
    assert loads == 3
    await service.aclose()


async def test_a_death_during_a_restart_backs_off(
    catalog: Catalog, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that dies on every reload is a real failure, not a free retry."""
    import threading

    from vox_serve import service as service_module

    monkeypatch.setattr(service_module, "RESTART_BACKOFF_S", (0.0, 30.0))
    gate = threading.Event()
    loads = 0

    class GatedLoad(FakeBackend):
        def load(self) -> None:
            nonlocal loads
            loads += 1
            if loads == 2:
                gate.wait(5)
            super().load()

    service = make_service(catalog, settings, GatedLoad(catalog.models["model_a"]))
    await service.load()
    service._handle_death()
    while loads < 2:
        await asyncio.sleep(0.01)
    service._handle_death()
    gate.set()
    for _ in range(200):
        if service._backoff_index == 1:
            break
        await asyncio.sleep(0.01)

    assert service._backoff_index == 1
    assert not service.ready
    await service.aclose()


class Interruptible(FakeBackend):
    """Honours `cancel()` the way the shipped engines do: cleared at the start
    of each call, checked between fragments, which are slow enough to queue
    behind."""

    def __init__(self, manifest: ModelManifest, **kwargs: Any) -> None:
        super().__init__(manifest, **kwargs)
        self._stop = False
        self.started: list[str] = []

    def stream(self, request: Any) -> Any:
        self._stop = False
        self.started.append(request.text)
        for piece in np.array_split(self.tone(), self.fragments):
            if self._stop:
                return
            time.sleep(0.05)
            yield SynthResult(SAMPLE_RATE, piece)

    def synthesize(self, request: Any) -> Any:
        self.started.append(request.text)
        time.sleep(0.3)
        return super().synthesize(request)

    def cancel(self) -> None:
        super().cancel()
        self._stop = True


async def test_a_queued_stream_timing_out_leaves_the_running_one_alone(
    catalog: Catalog, models_dir: Any
) -> None:
    """Giving up on a request still in the queue must not stop the one running.

    The running stream sends a fragment every 50 ms, well inside its timeout;
    the one queued behind it waits longer than that for its first and times out.
    """
    settings = Settings(
        models_dir=models_dir, default_model="model_a", request_timeout_s=0.2, warmup=False
    )
    backend = Interruptible(catalog.models["model_a"], fragments=10)
    service = make_service(catalog, settings, backend)
    await service.load()

    running = asyncio.create_task(drain(service.stream(catalog.resolve(), "running")))
    await asyncio.sleep(0.01)
    with pytest.raises(SynthesisTimeout):
        await drain(service.stream(catalog.resolve(), "queued"))

    assert len(await running) == 10
    assert backend.cancelled == 0
    await asyncio.sleep(0.1)
    assert backend.started == ["running"]
    assert service.inflight == 0
    await service.aclose()


async def test_a_buffered_request_given_up_in_the_queue_is_never_run(
    catalog: Catalog, models_dir: Any
) -> None:
    """A 504 frees the caller; the work it asked for must not run afterwards,
    and the slot of one still running stays taken until it lets go, because
    routing reads `inflight`."""
    settings = Settings(
        models_dir=models_dir, default_model="model_a", request_timeout_s=0.1, warmup=False
    )
    backend = Interruptible(catalog.models["model_a"])
    service = make_service(catalog, settings, backend)
    await service.load()

    async def one(text: str) -> None:
        with suppress(SynthesisTimeout):
            await service.synthesize(catalog.resolve(), text)

    await asyncio.gather(one("first"), one("second"), one("third"))
    # "first" is still on the worker; the two behind it were given up.
    assert service.inflight == 1
    await asyncio.sleep(0.5)
    assert backend.started == ["first"]
    assert service.inflight == 0
    await service.aclose()
