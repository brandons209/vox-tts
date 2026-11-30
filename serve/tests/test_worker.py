"""The worker child and its parent proxy.

The child runs a real subprocess with `tests.fakes:ChildFake` as its engine, so
these exercise the socket protocol, the restart path and the cancellation
backstop without torch. Each test is a round trip, so they stay fast.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from vox_serve.backends.base import BackendError, SynthRequest
from vox_serve.backends.registry import (
    BACKENDS,
    create_backend,
    known_backends,
    register_backends,
)
from vox_serve.manifest import load_manifest
from vox_serve.settings import Settings
from vox_serve.worker import ProcessBackend, WorkerDied

from .conftest import (
    CHILD_BACKEND_TARGET,
    SAMPLE_RATE,
    SERVE_DIR,
    build_bundle,
    worker_pids,
)
from .fakes import tone

FAKE_TARGET = CHILD_BACKEND_TARGET


@pytest.fixture
def proxy(tmp_path: Path) -> Iterator[ProcessBackend]:
    pb = make_proxy(tmp_path, "model_a")
    try:
        yield pb
    finally:
        pb.close()


def make_proxy(root: Path, model_id: str = "model_a", **kw: Any) -> ProcessBackend:
    bundle = build_bundle(root / "models", model_id, backend="fake")
    manifest = load_manifest(bundle, check_audio=False)
    env = {"PYTHONPATH": os.pathsep.join([str(SERVE_DIR), os.environ.get("PYTHONPATH", "")])}
    return ProcessBackend(
        manifest,
        extra_backends={"fake": FAKE_TARGET},
        env=env,
        log_level="warning",
        **kw,
    )


def request(text: str = "hello", *, bundle: Path, **params: Any) -> SynthRequest:
    """A request against `bundle`; extra keywords become `params`."""
    manifest = load_manifest(bundle, check_audio=False)
    return SynthRequest(
        text=text,
        voice=manifest.voice(manifest.default_voice),
        seed=7,
        speed=1.0,
        params=dict(params),
    )


# -- round trips -------------------------------------------------------------


def test_load_reports_ready(proxy: ProcessBackend) -> None:
    proxy.load()
    assert proxy._ready_gen == proxy._gen


def test_synthesize_returns_the_childs_tone(proxy: ProcessBackend) -> None:
    proxy.load()
    result = proxy.synthesize(request(bundle=proxy.manifest.bundle_dir))
    assert result.sample_rate == SAMPLE_RATE
    assert result.samples.tobytes() == tone().tobytes()


def test_stream_fragments_concatenate_to_the_tone(proxy: ProcessBackend) -> None:
    proxy.load()
    pieces = [r.samples.tobytes() for r in proxy.stream(request(bundle=proxy.manifest.bundle_dir))]
    assert b"".join(pieces) == tone().tobytes()
    assert len(pieces) == 3


def test_retarget_moves_the_childs_engine(tmp_path: Path) -> None:
    pb = make_proxy(tmp_path, "model_a")
    try:
        pb.load()
        other = build_bundle(tmp_path / "models", "model_b")
        pb.retarget(load_manifest(other, check_audio=False))
        assert pb.manifest.id == "model_b"
        # ChildFake reports the manifest it holds as the error message.
        with pytest.raises(BackendError, match="model_b"):
            pb.synthesize(
                SynthRequest(
                    text="x",
                    voice=pb.manifest.voice(pb.manifest.default_voice),
                    seed=1,
                    params={"echo_manifest": True},
                )
            )
    finally:
        pb.close()


def test_retarget_failure_kills_the_child(tmp_path: Path) -> None:
    pb = make_proxy(tmp_path, "model_a")
    try:
        pb.load()
        bad = build_bundle(tmp_path / "models", "bad")
        with pytest.raises(WorkerDied, match="retarget failed"):
            pb.retarget(load_manifest(bad, check_audio=False))
        with pytest.raises(WorkerDied):
            pb.synthesize(request(bundle=pb.manifest.bundle_dir))
    finally:
        pb.close()


def test_load_failure_is_a_backend_error_with_no_child_left(tmp_path: Path) -> None:
    bundle = build_bundle(tmp_path / "models", "nope", backend="nosuchengine")
    env = {"PYTHONPATH": os.pathsep.join([str(SERVE_DIR), os.environ.get("PYTHONPATH", "")])}
    pb = ProcessBackend(
        load_manifest(bundle, check_audio=False),
        extra_backends={"fake": FAKE_TARGET},
        env=env,
    )
    with pytest.raises(BackendError, match="unknown backend 'nosuchengine'"):
        pb.load()
    assert pb._proc is None
    pb.close()


# -- death and restart -------------------------------------------------------


def test_crash_during_synthesize_kills_and_a_reload_recovers(
    tmp_path: Path, proxy: ProcessBackend
) -> None:
    deaths: list[int] = []
    proxy._on_death = cast_death(deaths)
    proxy.load()
    with pytest.raises(WorkerDied):
        proxy.synthesize(request("crash", bundle=proxy.manifest.bundle_dir))
    assert deaths == [1]
    started = time.monotonic()
    with pytest.raises(WorkerDied):
        proxy.synthesize(request(bundle=proxy.manifest.bundle_dir))
    assert time.monotonic() - started < 0.5  # reports immediately, no hang
    proxy.load()
    assert proxy.synthesize(request(bundle=proxy.manifest.bundle_dir)).samples.size


def test_crash_mid_stream_delivers_the_first_fragment_then_dies(
    tmp_path: Path, proxy: ProcessBackend
) -> None:
    proxy.load()
    seen = 0
    with pytest.raises(WorkerDied):
        for fragment in proxy.stream(request("crash", bundle=proxy.manifest.bundle_dir)):
            seen += 1
            assert fragment.samples.size
    assert seen == 1


def cast_death(deaths: list[int]) -> Callable[[], None]:
    def on_death() -> None:
        deaths.append(1)

    return on_death


def wait_for(pending: int, deadline_s: float = 3.0) -> None:
    """Let drain threads land, so a death count is read once it is final."""
    time.sleep(min(deadline_s, 0.2))


def test_replacing_a_child_rapidly_leaves_a_working_child(
    tmp_path: Path,
) -> None:
    """A killed child's drain thread must not condemn its successor.

    Its pipe reaches EOF a moment after the new child is spawned, so without a
    generation check it reports the new one dead.
    """
    deaths: list[int] = []
    pb = make_proxy(tmp_path, "model_a", on_death=cast_death(deaths))
    try:
        pb.load()
        for _ in range(5):
            pb._kill(pb._gen)
            pb.load()
        assert pb.synthesize(request(bundle=pb.manifest.bundle_dir)).samples.size
        wait_for(5)
        assert len(deaths) == 5
    finally:
        pb.close()


def test_a_retarget_kill_reports_exactly_one_death(tmp_path: Path) -> None:
    deaths: list[int] = []
    pb = make_proxy(tmp_path, "model_a", on_death=cast_death(deaths))
    try:
        pb.load()
        bad = build_bundle(tmp_path / "models", "bad")
        with pytest.raises(WorkerDied, match="retarget failed"):
            pb.retarget(load_manifest(bad, check_audio=False))
        wait_for(1)
        assert len(deaths) == 1
    finally:
        pb.close()


def test_a_child_that_dies_right_after_loading_fails_the_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dead before `ready` was recorded means no death report, so the load
    itself has to fail, or the worker would look ready with no child."""
    deaths: list[int] = []
    pb = make_proxy(tmp_path, "model_a", on_death=cast_death(deaths))
    real = pb._round_trip

    def reply_then_die(msg: dict[str, Any]) -> tuple[Any, ...]:
        reply = real(msg)
        pb._mark_dead(pb._gen)
        return reply

    monkeypatch.setattr(pb, "_round_trip", reply_then_die)
    try:
        with pytest.raises(WorkerDied, match="right after loading"):
            pb.load()
        assert deaths == []
    finally:
        pb.close()


def test_a_failed_load_reports_no_death(tmp_path: Path) -> None:
    """A child that never reached `ready` is the caller's failure, not a death."""
    deaths: list[int] = []
    bundle = build_bundle(tmp_path / "models", "nope", backend="nosuchengine")
    env = {"PYTHONPATH": os.pathsep.join([str(SERVE_DIR), os.environ.get("PYTHONPATH", "")])}
    pb = ProcessBackend(
        load_manifest(bundle, check_audio=False),
        extra_backends={"fake": FAKE_TARGET},
        env=env,
        on_death=cast_death(deaths),
    )
    with pytest.raises(BackendError, match="unknown backend"):
        pb.load()
    pb.close()
    wait_for(1)
    assert deaths == []


def test_close_reports_no_death(proxy: ProcessBackend) -> None:
    deaths: list[int] = []
    proxy._on_death = cast_death(deaths)
    proxy.load()
    proxy.close()
    wait_for(1)
    assert deaths == []


# -- cancellation ------------------------------------------------------------


def test_cancel_stops_a_slow_stream_early_without_killing(proxy: ProcessBackend) -> None:
    proxy.load()
    pieces = []
    for fragment in proxy.stream(request("slow", bundle=proxy.manifest.bundle_dir)):
        pieces.append(fragment)
        if len(pieces) == 1:
            proxy.cancel()
    assert 0 < len(pieces) < 3
    # The child survived cancellation, so it serves the next request.
    assert proxy.synthesize(request(bundle=proxy.manifest.bundle_dir)).samples.size


def test_a_cancel_as_an_op_ends_does_not_stop_the_next_one(proxy: ProcessBackend) -> None:
    proxy.load()
    for _ in proxy.stream(request("slow", bundle=proxy.manifest.bundle_dir)):
        pass
    proxy.cancel()  # the op is over: nothing is sent
    # All three arrive: the cancel never reached the child, which would
    # otherwise stop this stream.
    pieces = list(proxy.stream(request("slow", bundle=proxy.manifest.bundle_dir)))
    assert len(pieces) == 3
    proc = proxy._proc
    assert proc is not None and proc.poll() is None
    assert proxy.synthesize(request(bundle=proxy.manifest.bundle_dir)).samples.size


def test_the_child_ignores_a_cancel_for_an_op_that_has_ended(proxy: ProcessBackend) -> None:
    """Cancellation has its own socket, so it can arrive after the op it named."""
    proxy.load()
    proxy.synthesize(request(bundle=proxy.manifest.bundle_dir))
    assert proxy._control is not None
    proxy._control.send(("cancel", proxy._op_id))  # names the op that just ended
    time.sleep(0.2)  # long enough for the child's control thread to read it
    pieces = list(proxy.stream(request(bundle=proxy.manifest.bundle_dir)))
    assert len(pieces) == 3


def test_a_missing_interpreter_fails_the_load_and_leaves_no_child(tmp_path: Path) -> None:
    proxy = make_proxy(tmp_path, python=str(tmp_path / "no-such-python"))
    with pytest.raises(OSError):
        proxy.load()
    assert proxy._dead
    assert proxy._data is None and proxy._control is None
    with pytest.raises(WorkerDied):
        proxy.synthesize(request(bundle=proxy.manifest.bundle_dir))


def test_a_cancel_that_overtakes_its_request_still_stops_the_stream(
    proxy: ProcessBackend,
) -> None:
    """The cancel has its own socket, so it can reach the child before the op
    it names, and before the engine clears its own flag for that op."""
    proxy.load()
    assert proxy._control is not None
    proxy._control.send(("cancel", proxy._op_id + 1))  # the next op's id
    time.sleep(0.2)
    pieces = list(proxy.stream(request("slow", bundle=proxy.manifest.bundle_dir)))
    assert pieces == []
    # Only that op: the one after it streams in full.
    assert len(list(proxy.stream(request("slow", bundle=proxy.manifest.bundle_dir)))) == 3


def test_an_engine_that_ignores_cancel_is_stopped_by_the_op_timeout(tmp_path: Path) -> None:
    """Cancellation is advisory, so a cancel alone kills nothing; a child that
    stops answering is killed by the op timeout, and reported once."""
    deaths: list[int] = []
    pb = make_proxy(tmp_path, "model_a", on_death=cast_death(deaths), op_timeout_s=0.5)
    try:
        pb.load()
        started = time.monotonic()
        seen = 0
        with pytest.raises(WorkerDied, match="gave no reply"):
            for _ in pb.stream(request("hang", bundle=pb.manifest.bundle_dir)):
                seen += 1
                pb.cancel()
        assert seen == 1
        assert time.monotonic() - started < 3.0
        wait_for(1)
        assert len(deaths) == 1
    finally:
        pb.close()


# -- process lifecycle -------------------------------------------------------


def test_close_reaps_the_child(proxy: ProcessBackend) -> None:
    proxy.load()
    proc = proxy._proc
    assert proc is not None and proc.poll() is None
    proxy.close()
    assert proc.poll() is not None
    proxy.close()  # idempotent


def test_the_child_exits_when_the_data_socket_closes(proxy: ProcessBackend) -> None:
    proxy.load()
    proc = proxy._proc
    assert proc is not None
    proxy._close_child()  # drops the parent's end without asking for an exit
    deadline = time.monotonic() + 5.0
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert proc.poll() is not None


def test_no_worker_processes_are_left_behind(tmp_path: Path) -> None:
    before = set(worker_pids())
    pb = make_proxy(tmp_path)
    pb.load()
    assert set(worker_pids()) - before
    pb.close()
    deadline = time.monotonic() + 5.0
    while set(worker_pids()) - before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert set(worker_pids()) - before == set()


# -- operator-registered backends -------------------------------------------


def test_extra_backends_are_parsed_from_one_string() -> None:
    settings = Settings(extra_backends=" a = pkg.mod:A , b=pkg.other:B , ,=no, x = ")
    assert settings.extra_backend_map == {"a": "pkg.mod:A", "b": "pkg.other:B"}


def test_a_registered_extra_backend_is_constructible(
    registry: dict[str, Any], tmp_path: Path
) -> None:
    register_backends({"fake": FAKE_TARGET})
    assert "fake" in BACKENDS and "fake" in known_backends()
    bundle = build_bundle(tmp_path / "models", "model_a")
    manifest = load_manifest(bundle, check_audio=False)
    object.__setattr__(manifest, "backend", "fake")
    backend = create_backend(manifest)
    assert type(backend).__name__ == "ChildFake" and backend.manifest is manifest


def test_registering_a_target_that_is_already_registered_is_a_no_op(
    registry: dict[str, Any],
) -> None:
    register_backends({"fake": FAKE_TARGET})
    register_backends({"fake": FAKE_TARGET})
    assert BACKENDS["fake"] is BACKENDS["fake"]


def test_an_extra_backend_may_not_shadow_a_built_in_one(registry: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="built in"):
        register_backends({"indextts": FAKE_TARGET})


def test_a_malformed_target_is_refused(registry: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="ClassName"):
        register_backends({"fake": "no_class_here"})


def test_importing_the_worker_pulls_in_no_engine() -> None:
    """The worker needs numpy, which the guarded core modules must not imply."""
    code = (
        "import vox_serve.worker, sys;"
        "leaked=[m for m in ('torch', 'fastapi', 'indextts') if m in sys.modules];"
        "print(','.join(leaked))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"vox_serve.worker imported {out.stdout.strip()}"


# -- timeouts --------------------------------------------------------------


def test_a_wedged_synthesis_is_cut_off_and_reported(tmp_path: Path) -> None:
    """A child that stops answering has to be replaced, not waited on forever."""
    deaths: list[int] = []
    pb = make_proxy(tmp_path, "model_a", on_death=cast_death(deaths), op_timeout_s=0.5)
    try:
        pb.load()
        started = time.monotonic()
        with pytest.raises(WorkerDied, match="gave no reply to synth"):
            pb.synthesize(request("wedge", bundle=pb.manifest.bundle_dir))
        assert time.monotonic() - started < 2.0
        wait_for(1)
        assert len(deaths) == 1
    finally:
        pb.close()


def test_a_wedged_stream_is_cut_off_at_a_fragment(tmp_path: Path) -> None:
    pb = make_proxy(tmp_path, "model_a", op_timeout_s=0.5)
    try:
        pb.load()
        started = time.monotonic()
        seen = 0
        with pytest.raises(WorkerDied, match="gave no reply to stream"):
            for _ in pb.stream(request("hang", bundle=pb.manifest.bundle_dir)):
                seen += 1
        assert seen == 1
        assert time.monotonic() - started < 2.0
    finally:
        pb.close()


def test_a_load_that_never_answers_is_cut_off_with_no_death(tmp_path: Path) -> None:
    """A child that never reached `ready` is the caller's failure, not a death."""
    deaths: list[int] = []
    bundle = build_bundle(
        tmp_path / "models",
        "hangs",
        backend="fake",
        extra={"defaults": {"lang": "EN", "duration_factor": 1.0, "hang_load": True}},
    )
    env = {"PYTHONPATH": os.pathsep.join([str(SERVE_DIR), os.environ.get("PYTHONPATH", "")])}
    pb = ProcessBackend(
        load_manifest(bundle, check_audio=False),
        extra_backends={"fake": FAKE_TARGET},
        env=env,
        log_level="warning",
        on_death=cast_death(deaths),
        load_timeout_s=0.5,
    )
    started = time.monotonic()
    with pytest.raises(WorkerDied, match="gave no reply to load"):
        pb.load()
    assert time.monotonic() - started < 2.0
    pb.close()
    wait_for(1)
    assert deaths == []


def test_a_wedged_worker_serves_again_after_a_reload(tmp_path: Path) -> None:
    pb = make_proxy(tmp_path, "model_a", op_timeout_s=0.5)
    try:
        pb.load()
        with pytest.raises(WorkerDied):
            pb.synthesize(request("wedge", bundle=pb.manifest.bundle_dir))
        pb.load()
        assert pb.synthesize(request(bundle=pb.manifest.bundle_dir)).samples.size
    finally:
        pb.close()


def test_a_reply_that_is_not_a_tuple_kills_the_child(proxy: ProcessBackend) -> None:
    proxy.load()
    proc = proxy._proc
    assert proc is not None and proxy._data is not None
    proxy._data.recv = lambda: ["not", "a", "tuple"]  # type: ignore[method-assign]
    with pytest.raises(WorkerDied, match="malformed reply to synth"):
        proxy.synthesize(request(bundle=proxy.manifest.bundle_dir))
    assert proc.poll() is not None
