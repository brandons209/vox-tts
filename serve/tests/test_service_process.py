"""The service driving a real worker child, and healing when that child dies.

These use the production construction path: no `backend=` is injected, so the
service builds its own `ProcessBackend` and spawns a child running
`tests.fakes:ChildFake`. The restart backoff is shortened so a reload lands in
milliseconds; nothing here needs torch or a GPU.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vox_serve import service as service_module
from vox_serve import worker as worker_module
from vox_serve.api import create_app
from vox_serve.backends.base import BackendError, SynthRequest, SynthResult
from vox_serve.catalog import Catalog
from vox_serve.service import ServiceNotReady, State, SynthesisService
from vox_serve.settings import Settings
from vox_serve.worker import WorkerDied

from .conftest import (
    CHILD_BACKEND_TARGET,
    build_bundle,
    child_pythonpath,
    worker_pids,
)

SPEECH = "/v1/audio/speech"


@pytest.fixture
def child_models(tmp_path: Path) -> Path:
    """Three bundles on the `fake` engine, one of them a retarget target that fails."""
    root = tmp_path / "models"
    build_bundle(root, "model_a", voices={"only_a": 4.0}, backend="fake")
    build_bundle(root, "model_b", voices={"only_b": 4.5}, backend="fake")
    build_bundle(root, "bad", voices={"only_b": 4.5}, backend="fake")
    return root


@pytest.fixture
def child_settings(child_models: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    child_pythonpath(monkeypatch)
    monkeypatch.setattr(service_module, "RESTART_BACKOFF_S", (0.05, 0.1))
    return Settings(
        models_dir=child_models,
        default_model="model_a",
        default_voice="only_a",
        api_keys="",
        default_format="wav",
        max_queue=4,
        warmup=False,
        extra_backends=f"fake={CHILD_BACKEND_TARGET}",
        request_timeout_s=10.0,
    )


@pytest.fixture
def slow_restart_settings(child_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Long enough a reload is still pending when the test looks at the state."""
    monkeypatch.setattr(service_module, "RESTART_BACKOFF_S", (5.0,))
    return child_settings


@pytest.fixture
async def service(child_settings: Settings) -> Any:
    catalog = Catalog.scan(
        child_settings.models_dir,
        default_model=child_settings.default_model,
        default_voice=child_settings.default_voice,
    )
    svc = SynthesisService(catalog, child_settings, device="cpu")
    await svc.load()
    try:
        yield svc
    finally:
        await svc.aclose()


async def wait_state(svc: SynthesisService, state: State, budget_s: float = 5.0) -> None:
    """Poll until the service settles, so a restart is observed, not assumed."""
    deadline = time.monotonic() + budget_s
    while svc.state is not state:
        assert time.monotonic() < deadline, f"never reached {state}: {svc.state} {svc.error}"
        await asyncio.sleep(0.02)


async def wait_error_containing(svc: SynthesisService, needle: str, budget_s: float = 5.0) -> None:
    """The reload retries on a short backoff, so an ERROR state is a passing moment."""
    deadline = time.monotonic() + budget_s
    while needle not in (svc.error or ""):
        assert time.monotonic() < deadline, f"never saw {needle!r} in {svc.error!r}"
        await asyncio.sleep(0.01)


async def wait_child_replaced(svc: SynthesisService, old_pid: int, budget_s: float = 5.0) -> None:
    """Wait for a new child and a ready service.

    The state is still READY right after an idle death, so watching the state
    alone would return before the death was even noticed.
    """
    deadline = time.monotonic() + budget_s
    while True:
        proc = svc._backend._proc  # type: ignore[attr-defined]
        if svc.state is State.READY and proc is not None and proc.pid != old_pid:
            return
        assert time.monotonic() < deadline, f"child {old_pid} still there: {svc.state} {svc.error}"
        await asyncio.sleep(0.02)


async def test_synthesize_and_stream_through_a_child(service: SynthesisService) -> None:
    catalog = service.catalog
    resolution = catalog.resolve(model="model_a")
    result = await service.synthesize(resolution, "hello")
    assert result.sample_rate and result.samples.size

    pieces = [f async for f in service.stream(resolution, "hello")]
    assert b"".join(p.samples.tobytes() for p in pieces) == result.samples.tobytes()
    assert service._inflight == 0


async def test_a_crash_kills_the_child_and_the_service_heals(
    service: SynthesisService,
) -> None:
    resolution = service.catalog.resolve(model="model_a")
    with pytest.raises(BackendError):
        await service.synthesize(resolution, "crash")
    await wait_state(service, State.READY)
    result = await service.synthesize(resolution, "hello")
    assert result.samples.size
    assert service._inflight == 0
    assert service.model_id == "model_a"


async def test_requests_queued_behind_a_crash_all_finish(service: SynthesisService) -> None:
    """A dead proxy must fail the queue, not park it, and must free its slots.

    The queued requests are not re-queued onto the restart: they report the
    worker as gone, which is the 500 the API turns a `BackendError` into.
    """
    resolution = service.catalog.resolve(model="model_a")
    outcomes = await asyncio.gather(
        *[
            service.synthesize(resolution, "crash" if i == 0 else "hello")
            for i in range(service.capacity)
        ],
        return_exceptions=True,
    )
    assert len(outcomes) == service.capacity
    assert all(isinstance(o, (SynthResult, BackendError)) for o in outcomes)
    assert any(isinstance(o, WorkerDied) for o in outcomes)
    await wait_state(service, State.READY)
    assert service._inflight == 0
    assert (await service.synthesize(resolution, "hello")).samples.size


async def test_requests_arriving_during_a_restart_are_refused(
    slow_restart_settings: Settings,
) -> None:
    """The reload is in flight, so the service says 503 rather than queueing."""
    catalog = Catalog.scan(
        slow_restart_settings.models_dir,
        default_model=slow_restart_settings.default_model,
        default_voice=slow_restart_settings.default_voice,
    )
    svc = SynthesisService(catalog, slow_restart_settings, device="cpu")
    try:
        await svc.load()
        resolution = catalog.resolve(model="model_a")
        with pytest.raises(BackendError):
            await svc.synthesize(resolution, "crash")
        assert svc.state is State.LOADING
        with pytest.raises(ServiceNotReady):
            await svc.synthesize(resolution, "hello")
        assert svc._inflight == 0
    finally:
        await svc.aclose()


async def test_a_failed_retarget_restarts_the_worker_on_the_original_bundle(
    service: SynthesisService,
) -> None:
    """The swap left the child untrustworthy, so it is replaced on its last good bundle."""
    resolution = service.catalog.resolve(model="bad")
    with pytest.raises(WorkerDied):
        await service.synthesize(resolution, "hello")
    assert service.state is not State.ERROR
    await wait_state(service, State.READY)

    # The child reports the bundle its engine holds as the error message.
    manifest = service.catalog.models["model_a"]
    probe = SynthRequest(
        text="x",
        voice=manifest.voice(manifest.default_voice),
        seed=1,
        params={"echo_manifest": True},
    )
    with pytest.raises(BackendError, match="model_a"):
        await asyncio.to_thread(service._backend.synthesize, probe)
    assert (
        await service.synthesize(service.catalog.resolve(model="model_a"), "hello")
    ).samples.size


async def test_a_restart_after_a_retarget_returns_to_the_home_bundle(
    service: SynthesisService,
) -> None:
    """A bundle that kills the child on every synthesis must not be reloaded forever.

    The reload is the service's decision, not the child's, so it goes back to
    the bundle the worker was configured with; the next request retargets again.
    """
    resolution = service.catalog.resolve(model="model_b")
    assert (await service.synthesize(resolution, "hello")).samples.size
    assert service.model_id == "model_b"

    proc = service._backend._proc  # type: ignore[attr-defined]
    assert proc is not None
    os.kill(proc.pid, signal.SIGKILL)
    await wait_child_replaced(service, proc.pid)
    assert service.model_id == "model_a"
    assert service.committed_model_id == "model_a"

    assert (await service.synthesize(resolution, "hello")).samples.size
    assert service.model_id == "model_b"


async def test_a_reload_that_fails_reports_the_error_and_keeps_trying(
    service: SynthesisService,
) -> None:
    """A worker that will not come back is reported, then retried, not given up on."""
    manifest_path = service.settings.models_dir / "model_a" / "model.yaml"
    original = manifest_path.read_text()
    proc = service._backend._proc  # type: ignore[attr-defined]
    assert proc is not None
    # The reload starts from the home bundle, so that is the one that has to fail.
    manifest_path.write_text(original.replace("backend: fake", "backend: nosuchengine"))
    os.kill(proc.pid, signal.SIGKILL)
    await wait_error_containing(service, "unknown backend")

    manifest_path.write_text(original)
    await wait_state(service, State.READY)
    assert service.error is None
    assert (
        await service.synthesize(service.catalog.resolve(model="model_a"), "hello")
    ).samples.size


async def test_a_child_that_dies_idle_is_replaced(service: SynthesisService) -> None:
    """Nothing is in flight, so only the pipe drain notices the child is gone."""
    proc = service._backend._proc  # type: ignore[attr-defined]
    assert proc is not None
    os.kill(proc.pid, signal.SIGKILL)
    await wait_child_replaced(service, proc.pid)
    assert (
        await service.synthesize(service.catalog.resolve(model="model_a"), "hello")
    ).samples.size


async def test_aclose_reaps_the_child(child_settings: Settings) -> None:
    before = set(worker_pids())
    catalog = Catalog.scan(
        child_settings.models_dir,
        default_model=child_settings.default_model,
        default_voice=child_settings.default_voice,
    )
    svc = SynthesisService(catalog, child_settings, device="cpu")
    await svc.load()
    assert set(worker_pids()) - before
    await svc.aclose()
    deadline = time.monotonic() + 5.0
    while set(worker_pids()) - before and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert set(worker_pids()) - before == set()


def test_a_per_engine_interpreter_is_the_one_that_runs(
    child_settings: Settings, registry: dict[str, Any], tmp_path: Path
) -> None:
    """`VOX_BACKEND_PYTHON=fake=/path/to/python` reaches the child's spawn.

    The interpreter is a wrapper that records its use and hands over to this
    one, standing in for a second virtualenv holding the engine's own pinned
    dependency set.
    """
    marker = tmp_path / "used"
    wrapper = tmp_path / "engine-python"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        f"open({str(marker)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
    )
    wrapper.chmod(0o755)
    settings = child_settings.model_copy(
        update={"backend_python": f"fake={wrapper}", "workers": "cpu"}
    )
    with TestClient(create_app(settings)) as client:
        for _ in range(250):
            if client.get("/health").status_code == 200:
                break
            time.sleep(0.02)
        assert client.get("/health").status_code == 200, client.get("/health").json()
        response = client.post(SPEECH, json={"input": "hello", "response_format": "pcm"})
        assert response.status_code == 200, response.text
        assert len(response.content) > 1000

    used = marker.read_text()
    assert "-m vox_serve.worker" in used, "the worker did not run under the configured interpreter"


def test_the_app_builds_its_own_workers_on_children(
    child_settings: Settings, registry: dict[str, Any]
) -> None:
    """`create_app(settings)`: catalog, pool and every worker child all from settings."""
    with TestClient(create_app(child_settings)) as client:
        for _ in range(250):
            if client.get("/health").status_code == 200:
                break
            time.sleep(0.02)
        assert client.get("/health").status_code == 200
        response = client.post(SPEECH, json={"input": "hello", "response_format": "pcm"})
        assert response.status_code == 200
        assert len(response.content) > 1000


def test_two_child_workers_serve_two_concurrent_requests(
    child_settings: Settings, registry: dict[str, Any]
) -> None:
    """The real path, end to end: two children, and the pool spreads a burst.

    The pick and the worker's admit share one synchronous stretch of the event
    loop, so the second request admitted necessarily sees the first one in flight
    and is routed to the other worker: the split below is a property of the
    routing, not a race a test happens to win.
    """
    settings = child_settings.model_copy(update={"workers": "cpu,cpu"})
    before = set(worker_pids())
    with TestClient(create_app(settings)) as client:
        for _ in range(250):
            body = client.get("/health").json()
            if all(w["state"] == "ready" for w in body["workers"]):
                break
            time.sleep(0.02)
        assert [w["index"] for w in body["workers"]] == [0, 1]
        assert [w["device"] for w in body["workers"]] == ["cpu", "cpu"]
        assert len(set(worker_pids()) - before) == 2

        outcomes: list[tuple[str, bytes]] = []
        start = threading.Barrier(2, timeout=30)

        def speak() -> None:
            start.wait()
            response = client.post(
                SPEECH,
                json={"input": "hello", "response_format": "pcm", "seed": 7, "stream": False},
            )
            assert response.status_code == 200, response.text
            outcomes.append((response.headers["x-vox-worker"], response.content))

        threads = [threading.Thread(target=speak) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads)

        assert sorted(worker for worker, _ in outcomes) == ["0", "1"]
        first, second = (body for _, body in outcomes)
        assert first == second  # same seed, same engine: byte-identical
        assert len(first) > 1000

    deadline = time.monotonic() + 5.0
    while set(worker_pids()) - before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert set(worker_pids()) - before == set()


async def test_a_wedged_child_is_cut_off_and_the_service_heals(
    child_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that stops answering is replaced; the worker is not parked on it."""
    monkeypatch.setattr(service_module, "op_timeout_s", lambda settings: 0.5)
    catalog = Catalog.scan(
        child_settings.models_dir,
        default_model=child_settings.default_model,
        default_voice=child_settings.default_voice,
    )
    svc = SynthesisService(catalog, child_settings, device="cpu")
    try:
        await svc.load()
        resolution = catalog.resolve(model="model_a")
        started = time.monotonic()
        with pytest.raises(WorkerDied, match="gave no reply to synth"):
            await svc.synthesize(resolution, "wedge")
        assert time.monotonic() - started < 3.0
        await wait_state(svc, State.READY)
        assert (await svc.synthesize(resolution, "hello")).samples.size
    finally:
        await svc.aclose()


async def test_hanging_up_on_a_finished_stream_leaves_the_next_request_running(
    service: SynthesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client can still be reading a stream the engine finished long ago.

    Its hang-up must not cancel the request the worker took on next.
    """
    monkeypatch.setattr(worker_module, "EXIT_GRACE_S", 0.2)
    resolution = service.catalog.resolve(model="model_a")
    first = service.stream(resolution, "hello")
    for _ in range(3):
        await anext(first)
    await asyncio.sleep(0.3)  # every fragment generated; only the end marker is unread
    wedged = asyncio.create_task(service.synthesize(resolution, "wedge"))
    await asyncio.sleep(0.2)
    await first.aclose()

    await asyncio.sleep(0.6)
    assert not wedged.done()
    assert service.state is State.READY
    wedged.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await wedged
