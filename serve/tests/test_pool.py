"""Routing across several workers, with the engines stood in for.

Every test here builds services around `FakeBackend`, so the pool's decisions
are observed in milliseconds and no GPU is touched. The construction path
(`from_settings`) is exercised with the worker child replaced, the same way
`test_api` does it; the real child is in `test_service_process`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from vox_serve import gpus as gpus_module
from vox_serve.catalog import Catalog
from vox_serve.gpus import driver_gpu_count, visible_device
from vox_serve.pool import WorkerPlan, WorkerPool, _plan
from vox_serve.service import (
    ModelNotLoaded,
    ServiceBusy,
    ServiceNotReady,
    State,
    SynthesisService,
)
from vox_serve.settings import Settings, WorkerSpec

from .conftest import FakeBackend


def worker(
    catalog: Catalog,
    settings: Settings,
    *,
    index: int = 0,
    home_model: str | None = None,
    scope: frozenset[str] | None = None,
    pinned: bool = False,
) -> SynthesisService:
    """One ready-in-waiting worker on its own fake backend."""
    home = home_model or catalog.default_model
    return SynthesisService(
        catalog,
        settings,
        backend=FakeBackend(catalog.models[home]),
        index=index,
        home_model=home_model,
        scope=scope,
        pinned=pinned,
        device="cpu",
    )


def ready(*services: SynthesisService) -> None:
    """Mark workers ready without loading anything."""
    for svc in services:
        svc._state = State.READY


def commit(svc: SynthesisService, model_id: str, inflight: int = 0) -> SynthesisService:
    """What this worker has promised and how busy it is: the pool's whole view."""
    svc._committed_model_id = model_id
    svc._inflight = inflight
    return svc


# -- VOX_WORKERS parsing -----------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", [("0", None)]),
        ("0,1", [("0", None), ("1", None)]),
        (" 0 , 0 ,1@model_b ", [("0", None), ("0", None), ("1", "model_b")]),
        ("cpu", [("cpu", None)]),
        ("1@indextts", [("1", "indextts")]),
    ],
)
def test_worker_specs_parse(raw: str, expected: list[tuple[str, str | None]]) -> None:
    specs = Settings(workers=raw).worker_specs
    assert [(s.device, s.model) for s in specs] == expected


@pytest.mark.parametrize("raw", ["", "x", "-1", "0@", ",", "0,,1", "1@ ", "@x"])
def test_a_bad_worker_spec_names_the_setting(raw: str) -> None:
    with pytest.raises(ValueError, match="VOX_WORKERS"):
        specs = Settings(workers=raw).worker_specs
        assert specs


# -- from_settings -----------------------------------------------------------


def pool_from(catalog: Catalog, settings: Settings, monkeypatch: pytest.MonkeyPatch) -> WorkerPool:
    """`from_settings` with the worker child stood in for."""
    import vox_serve.service as service_module

    monkeypatch.setattr(
        service_module, "ProcessBackend", lambda manifest, **_: FakeBackend(manifest)
    )
    return WorkerPool.from_settings(catalog, settings)


def plans(catalog: Catalog, raw: str) -> list[WorkerPlan]:
    specs = Settings(workers=raw).worker_specs
    return [_plan(catalog, spec, index) for index, spec in enumerate(specs)]


def test_an_omitted_target_gives_the_default_engine(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    plan = plans(mixed_catalog, "0")[0]
    assert plan.home == "model_a"
    # A bundle on another engine is not in scope: a swap cannot cross engines.
    assert plan.scope == frozenset({"model_a", "model_b"})
    assert plan.pinned is False


def test_naming_a_bundle_pins_the_worker_to_it(mixed_catalog: Catalog) -> None:
    plan = plans(mixed_catalog, "0@model_b")[0]
    assert plan.home == "model_b"
    assert plan.scope == frozenset({"model_b"})
    assert plan.pinned is True


def test_a_pinned_target_resolves_through_an_alias(mixed_settings: Settings) -> None:
    settings = Settings(
        models_dir=mixed_settings.models_dir,
        default_model="model_a",
        model_aliases="buddy=model_b",
        workers="0@buddy",
    )
    catalog = Catalog.scan(settings.models_dir, default_model="model_a", aliases=settings.alias_map)
    plan = _plan(catalog, settings.worker_specs[0], 0)
    assert (plan.home, plan.pinned, plan.scope) == ("model_b", True, frozenset({"model_b"}))


def test_naming_an_engine_takes_its_whole_scope(mixed_catalog: Catalog) -> None:
    plan = plans(mixed_catalog, "0@indextts")[0]
    assert plan.home == "model_a"  # the default model is in this engine
    assert plan.scope == frozenset({"model_a", "model_b"})
    assert plan.pinned is False


def test_an_engine_scope_starts_on_its_head_when_the_default_is_elsewhere(
    mixed_models_dir: Any,
) -> None:
    settings = Settings(
        models_dir=mixed_models_dir, default_model="other_engine", workers="0@indextts"
    )
    catalog = Catalog.scan(mixed_models_dir, default_model="other_engine")
    plan = _plan(catalog, settings.worker_specs[0], 0)
    assert plan.home == "model_a"
    assert plan.scope == frozenset({"model_a", "model_b"})


def test_an_unknown_target_names_the_valid_choices(mixed_catalog: Catalog) -> None:
    with pytest.raises(ValueError, match=r"@nope.*model_a.*indextts"):
        plans(mixed_catalog, "0@nope")


def test_from_settings_builds_one_worker_per_entry(
    mixed_catalog: Catalog, mixed_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        models_dir=mixed_settings.models_dir,
        default_model="model_a",
        workers="0,0,1@model_b",
        warmup=False,
    )
    pool = pool_from(mixed_catalog, settings, monkeypatch)
    assert [svc.index for svc in pool.workers] == [0, 1, 2]
    assert [svc.device for svc in pool.workers] == ["cuda:0", "cuda:0", "cuda:0"]
    assert pool.workers[2].pinned is True
    assert pool.workers[2].model_id == "model_b"
    assert pool.workers[0].model_id == "model_a"


def test_a_bundle_no_worker_can_reach_is_warned_about(
    mixed_catalog: Catalog, mixed_settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    settings = Settings(
        models_dir=mixed_settings.models_dir, default_model="model_a", workers="0", warmup=False
    )
    with caplog.at_level("WARNING"):
        pool_from(mixed_catalog, settings, monkeypatch)
    assert "other_engine" in caplog.text


# -- CUDA visibility ---------------------------------------------------------


@pytest.fixture(autouse=True)
def no_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plans must not depend on the GPUs of the machine running the tests."""
    monkeypatch.setattr(gpus_module, "driver_gpu_count", lambda: None)


def test_a_gpu_worker_gets_the_index_when_the_parent_lists_nothing(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    plan = plans(mixed_catalog, "1")[0]
    assert plan.device == "cuda:0"
    assert plan.env == {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


@pytest.mark.parametrize(
    ("parent", "spec", "expected"),
    [
        ("3,5", "0", ["3"]),
        ("3,5", "1", ["5"]),
        ("0", "0,0", ["0", "0"]),
        ("3,5", "1,1", ["5", "5"]),
    ],
)
def test_a_gpu_number_counts_within_the_parent_device_list(
    mixed_catalog: Catalog,
    monkeypatch: pytest.MonkeyPatch,
    parent: str,
    spec: str,
    expected: list[str],
) -> None:
    """GPU n is the parent's n-th visible card, whichever worker asks for it."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", parent)
    assert [p.env["CUDA_VISIBLE_DEVICES"] for p in plans(mixed_catalog, spec)] == expected


def test_uuid_entries_survive_the_reindexing(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
    plan = _plan(mixed_catalog, WorkerSpec(device="1"), 1)
    assert plan.env["CUDA_VISIBLE_DEVICES"] == "GPU-bbb"
    assert plan.device == "cuda:0"


def test_a_gpu_index_the_parent_hid_is_refused_at_startup(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with pytest.raises(ValueError, match="worker 0 needs GPU 2"):
        _plan(mixed_catalog, WorkerSpec(device="2"), 0)


def test_a_blank_parent_entry_is_refused_at_startup(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`0,` would otherwise hand worker 1 an empty list, which means no GPU."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,")
    with pytest.raises(ValueError, match="entry 1 .* is blank"):
        _plan(mixed_catalog, WorkerSpec(device="1"), 0)


def test_a_gpu_index_the_driver_does_not_have_is_refused_at_startup(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpus_module, "driver_gpu_count", lambda: 1)
    assert _plan(mixed_catalog, WorkerSpec(device="0"), 0).env["CUDA_VISIBLE_DEVICES"] == "0"
    with pytest.raises(ValueError, match="driver shows 1 GPU"):
        _plan(mixed_catalog, WorkerSpec(device="1"), 1)


def test_the_driver_count_reads_one_device_node_per_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A container given cards 1 and 2 has nodes for those two only, plus the
    control nodes, which are not GPUs."""
    for name in ("nvidia1", "nvidia2", "nvidiactl", "nvidia-uvm", "nvidia-modeset", "null"):
        (tmp_path / name).touch()
    monkeypatch.setattr(gpus_module, "DEVICE_DIR", tmp_path)
    assert driver_gpu_count() == 2
    for name in ("nvidia1", "nvidia2"):
        (tmp_path / name).unlink()
    assert driver_gpu_count() is None
    monkeypatch.setattr(gpus_module, "DEVICE_DIR", tmp_path / "absent")
    assert driver_gpu_count() is None


@pytest.mark.parametrize("index", ["-1", "abc", "1.5", ""])
def test_a_gpu_number_has_to_be_a_non_negative_integer(
    monkeypatch: pytest.MonkeyPatch, index: str
) -> None:
    """`VOX_WORKERS=-1` reaches here as a string; a negative index would count
    back from the end of the parent's list and name a card nobody asked for."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="worker needs GPU"):
        visible_device(index, "worker")


def test_a_cpu_worker_sees_no_gpu(mixed_catalog: Catalog) -> None:
    plan = plans(mixed_catalog, "cpu")[0]
    assert plan.device == "cpu"
    assert plan.env == {"CUDA_VISIBLE_DEVICES": ""}


def test_an_explicit_device_order_is_left_alone(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "LD_ORDER")
    assert "CUDA_DEVICE_ORDER" not in plans(mixed_catalog, "0")[0].env


# -- routing -----------------------------------------------------------------


def two_workers(
    catalog: Catalog, settings: Settings
) -> tuple[WorkerPool, tuple[SynthesisService, SynthesisService]]:
    """Two ready workers, one starting on each bundle of the engine.

    Both can retarget across the whole engine, so every routing rule is decided
    by load and commitment alone.
    """
    services = (
        worker(catalog, settings, index=0, home_model="model_a"),
        worker(catalog, settings, index=1, home_model="model_b"),
    )
    ready(*services)
    return WorkerPool(services), services


def test_a_worker_holding_the_bundle_wins_over_one_that_is_idle(
    catalog: Catalog, settings: Settings
) -> None:
    """Rule 1: a steady stream to one voice never moves a checkpoint."""
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_b")
    commit(w1, "model_a")
    assert pool._pick("model_a") is w1


def test_a_busy_worker_loses_to_an_idle_one(catalog: Catalog, settings: Settings) -> None:
    """Rule 2: the swap is spent on the worker that is doing nothing."""
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_a", inflight=1)
    commit(w1, "model_b")
    assert pool._pick("model_a") is w1


def test_among_busy_workers_the_one_holding_the_bundle_wins(
    catalog: Catalog, settings: Settings
) -> None:
    """Rule 3: queued requests for the same bundle land on the same worker."""
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_a", inflight=1)
    commit(w1, "model_b", inflight=1)
    assert pool._pick("model_a") is w0


def test_among_busy_workers_the_least_loaded_wins(catalog: Catalog, settings: Settings) -> None:
    """Rule 4: neither holds it, so spread the queue."""
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_b", inflight=2)
    commit(w1, "model_b", inflight=1)
    assert pool._pick("model_a") is w1


def test_a_tie_goes_to_the_lowest_index(catalog: Catalog, settings: Settings) -> None:
    pool, (w0, _) = two_workers(catalog, settings)
    for _ in range(2):
        assert pool._pick("model_a") is w0


def test_a_pinned_worker_refuses_every_other_bundle(catalog: Catalog, settings: Settings) -> None:
    pinned = worker(catalog, settings, index=1, home_model="model_b", pinned=True)
    ready(pinned)
    assert pinned.can_serve("model_b")
    assert not pinned.can_serve("model_a")
    assert not pinned.accepts("model_a")

    with pytest.raises(ModelNotLoaded, match="worker 1 is pinned to 'model_b'"):
        pinned._committed_model_id = "model_a"
        pinned._admit(catalog.resolve(model="model_a"), "hello", seed=None, speed=1.0)


def test_a_target_outside_every_scope_is_a_400(catalog: Catalog, settings: Settings) -> None:
    pool, _ = two_workers(catalog, settings)
    with pytest.raises(ModelNotLoaded, match="no worker can serve 'nope'"):
        pool._pick("nope")


def test_every_worker_pinned_elsewhere_is_a_400(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    """The bundle exists and is on this engine, but no worker may take it."""
    services = [
        worker(mixed_catalog, mixed_settings, index=i, home_model="model_a", pinned=True)
        for i in (0, 1)
    ]
    ready(*services)
    pool = WorkerPool(services)
    assert pool.ready
    with pytest.raises(ModelNotLoaded, match="model_b"):
        pool._pick("model_b")


def test_every_worker_at_its_limit_is_a_503(catalog: Catalog, settings: Settings) -> None:
    pool, workers = two_workers(catalog, settings)
    for svc in workers:
        commit(svc, "model_a", inflight=svc.capacity)
    with pytest.raises(ServiceBusy):
        pool._pick("model_a")


def test_no_worker_ready_is_a_503(catalog: Catalog, settings: Settings) -> None:
    services = [worker(catalog, settings, index=0)]
    services[0]._error = "loading weights"
    with pytest.raises(ServiceNotReady, match="loading weights"):
        WorkerPool(services)._pick("model_a")


def test_a_worker_still_loading_is_a_503_not_a_400(catalog: Catalog, settings: Settings) -> None:
    """The bundle is in scope, so the caller waits for it rather than being refused."""
    services = [worker(catalog, settings, index=0)]
    with pytest.raises(ServiceNotReady):
        WorkerPool(services)._pick("model_b")


# -- the routed calls --------------------------------------------------------


async def test_synthesize_reports_the_worker_that_answered(
    catalog: Catalog, settings: Settings
) -> None:
    pool, (w0, w1) = two_workers(catalog, settings)
    svc, result = await pool.synthesize(catalog.resolve(model="model_b"), "hello")
    assert svc is w1  # the worker already holding it
    assert result.samples.size
    assert w1.inflight == 0
    await pool.aclose()


async def test_two_bundles_two_idle_workers_cost_no_swaps(
    catalog: Catalog, settings: Settings
) -> None:
    """Rule 1 decides both requests, so neither worker moves its weights.

    Each worker already holds one of the two bundles, so both requests take a
    worker that is idle *and* committed to what they asked for: the pool serves
    both at once with zero retargets.
    """
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_a")
    commit(w1, "model_b")

    (s0, _), (s1, _) = await asyncio.gather(
        pool.synthesize(catalog.resolve(model="model_a"), "hello"),
        pool.synthesize(catalog.resolve(model="model_b"), "hello"),
    )
    assert (s0.index, s1.index) == (0, 1)
    backends = (w0._backend, w1._backend)  # type: ignore[attr-defined]
    assert [b.retargets for b in backends] == [[], []]
    await pool.aclose()


async def test_streaming_picks_atomically(catalog: Catalog, settings: Settings) -> None:
    """Two concurrent streams do not both land on the worker that is already busy.

    The pick runs inside the first `__anext__`, in the same synchronous stretch
    as the worker's admit, which is what keeps a second stream off a slot the
    first one took.
    """
    pool, _ = two_workers(catalog, settings)
    first = pool.stream(catalog.resolve(model="model_a"), "hello")
    second = pool.stream(catalog.resolve(model="model_a"), "again")

    # The worker is only known once a fragment has been pulled.
    with pytest.raises(RuntimeError, match="pull the first fragment"):
        assert first.worker
    await anext(first)
    assert first.worker.index == 0
    await anext(second)
    assert second.worker.index == 1

    async def drain(stream: Any) -> int:
        count = 1
        async for _ in stream:
            count += 1
        return count

    assert await drain(first) == await drain(second) == 3
    await pool.aclose()


async def test_ensure_loaded_warms_the_worker_that_can_take_it(
    catalog: Catalog, settings: Settings
) -> None:
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_a")
    commit(w1, "model_b")

    svc, took = await pool.ensure_loaded("model_b")
    assert svc is w1
    assert took is None  # already committed, so nothing was done and nothing claimed
    assert w0.model_id == "model_a"

    svc, took = await pool.ensure_loaded("model_a")
    assert svc is w0
    assert took is None
    await pool.aclose()


async def test_ensure_loaded_swaps_a_worker_that_holds_something_else(
    catalog: Catalog, settings: Settings
) -> None:
    pool, (w0, w1) = two_workers(catalog, settings)
    commit(w0, "model_a")
    commit(w1, "model_a")

    svc, took = await pool.ensure_loaded("model_b")
    assert svc.index in (0, 1)
    assert took is not None
    assert svc.model_id == "model_b"
    assert svc.inflight == 0
    await pool.aclose()


# -- pool state --------------------------------------------------------------


def test_pool_state_and_aggregates(catalog: Catalog, settings: Settings) -> None:
    w0 = worker(catalog, settings, index=0, home_model="model_a")
    w1 = worker(catalog, settings, index=1, home_model="model_b")
    pool = WorkerPool([w0, w1])
    assert pool.state == "loading"
    assert not pool.ready
    assert not pool.can_serve("model_a")

    ready(w0)
    assert pool.state == "ready"
    assert pool.can_serve("model_a") and pool.can_serve("model_b")
    assert pool.is_loaded("model_a") and not pool.is_loaded("model_b")

    # One worker down is still a serving server; the other is still loading.
    w0._state = State.ERROR
    assert pool.state == "loading"

    w1._state = State.ERROR
    assert pool.state == "error"
    assert not pool.can_serve("model_a")


def test_an_unknown_home_bundle_is_refused(catalog: Catalog, settings: Settings) -> None:
    with pytest.raises(ModelNotLoaded, match="worker 3: unknown home bundle 'nope'"):
        SynthesisService(catalog, settings, backend=None, index=3, home_model="nope", device="cpu")


def test_an_empty_pool_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one worker"):
        WorkerPool([])


def test_a_gpu_worker_is_refused_when_the_parent_sees_no_gpu(
    mixed_catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty list is a set one, and it names no card to hand out."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES is empty"):
        _plan(mixed_catalog, WorkerSpec(device="0"), 0)


async def test_closing_a_routed_stream_frees_its_slot_without_the_collector(
    catalog: Catalog, settings: Settings
) -> None:
    """The response body closes the stream when a client hangs up; that alone
    has to release the worker, not a later garbage collection."""
    import gc

    svc = worker(catalog, settings)
    ready(svc)
    pool = WorkerPool([svc])
    fragments = pool.stream(catalog.resolve(), "hello")
    gc.disable()
    try:
        await anext(fragments)
        assert svc.inflight == 1
        await fragments.aclose()
        # Free once the engine lets go of the fragments nobody will read.
        for _ in range(50):
            if svc.inflight == 0:
                break
            await asyncio.sleep(0.02)
        assert svc.inflight == 0
    finally:
        gc.enable()
    await pool.aclose()
