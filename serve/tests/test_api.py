from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from vox_serve.api import build_catalog, create_app
from vox_serve.catalog import Catalog
from vox_serve.pool import WorkerPool
from vox_serve.schemas import SPEED_MAX
from vox_serve.service import SynthesisService
from vox_serve.settings import Settings

from .conftest import SAMPLE_RATE, FakeBackend

SPEECH = "/v1/audio/speech"


@pytest.fixture
def backend(catalog: Catalog) -> FakeBackend:
    return FakeBackend(catalog.models["model_a"])


@pytest.fixture
def client(catalog: Catalog, settings: Settings, backend: FakeBackend) -> Iterator[TestClient]:
    service = SynthesisService(catalog, settings, backend=backend, device="cpu")
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        yield client


def wait_ready(client: TestClient) -> None:
    for _ in range(100):
        if client.get("/health").status_code == 200:
            return
    raise AssertionError("service never became ready")


# -- speech ----------------------------------------------------------------


def test_home_assistant_payload_round_trips(client: TestClient, backend: FakeBackend) -> None:
    """The exact body sfortis/openai_tts sends, including the fields we ignore."""
    wait_ready(client)
    response = client.post(
        SPEECH,
        json={
            "model": "tts-1",
            "input": "Master, the kitchen lights are now on.",
            "voice": "only_a",
            "response_format": "wav",
            "speed": 1.0,
            "instructions": "speak warmly",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-vox-model"] == "model_a"
    assert response.headers["x-vox-voice"] == "only_a"
    assert response.headers["x-vox-sample-rate"] == str(SAMPLE_RATE)
    assert sf.info(io.BytesIO(response.content)).samplerate == SAMPLE_RATE
    assert backend.requests[-1].text == "Master, the kitchen lights are now on."


def test_defaults_apply_when_the_client_sends_only_input(
    client: TestClient, backend: FakeBackend
) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello"})
    assert response.status_code == 200
    assert response.headers["x-vox-voice"] == "only_a"


def test_response_format_falls_back_to_the_configured_default(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello"})
    assert response.headers["content-type"] == "audio/wav"


def test_seed_reaches_the_backend(client: TestClient, backend: FakeBackend) -> None:
    wait_ready(client)
    client.post(SPEECH, json={"input": "hello", "seed": 1337})
    assert backend.requests[-1].seed == 1337


def test_speed_is_clamped_before_the_backend(client: TestClient, backend: FakeBackend) -> None:
    wait_ready(client)
    client.post(SPEECH, json={"input": "hello", "speed": 99})
    assert backend.requests[-1].speed == 4.0


@pytest.mark.parametrize("fmt", ["wav", "flac", "pcm"])
def test_formats_that_need_no_ffmpeg(client: TestClient, fmt: str) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "response_format": fmt})
    assert response.status_code == 200
    assert len(response.content) > 0


def test_unknown_voice_is_a_400_naming_the_alternatives(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "voice": "nope"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "voice"
    assert "model_a/only_a" in error["message"]


def test_unknown_model_is_a_400(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "model": "nope"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "model"


def test_asking_for_a_sibling_bundle_retargets(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "model": "model_b"})
    assert response.status_code == 200
    assert response.headers["X-Vox-Model"] == "model_b"
    assert client.get("/health").json()["workers"][0]["model"] == "model_b"


def test_prewarming_a_bundle_reports_what_it_did(client: TestClient) -> None:
    wait_ready(client)

    first = client.post("/v1/models/model_b/load")
    assert first.status_code == 200
    assert first.json()["retargeted"] is True
    assert first.json()["model"] == "model_b"
    assert first.json()["worker"] == 0

    # Already there, so nothing to do and nothing claimed.
    again = client.post("/v1/models/model_b/load")
    assert again.json()["retargeted"] is False
    assert again.json()["took_s"] is None


def test_prewarming_an_unknown_bundle_is_a_400(client: TestClient) -> None:
    wait_ready(client)
    response = client.post("/v1/models/nope/load")
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "model"


def test_over_long_input_is_a_400(client: TestClient, settings: Settings) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "x" * (settings.max_input_chars + 1)})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "string_above_max_length"


def test_input_that_grows_past_the_limit_when_rewritten_is_a_400(
    client: TestClient, settings: Settings
) -> None:
    """`hehe ` is five characters and comes out as `Heh heh `, eight."""
    wait_ready(client)
    text = ("hehe " * settings.max_input_chars)[: settings.max_input_chars]
    response = client.post(SPEECH, json={"input": text})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "string_above_max_length"
    assert "rewritten" in response.json()["error"]["message"]


def test_health_names_each_workers_card(
    catalog: Catalog, settings: Settings, backend: FakeBackend
) -> None:
    """Every GPU engine is told `cuda:0`, so `gpu` is what tells two cards apart."""
    services = [
        SynthesisService(
            catalog,
            settings,
            backend=backend,
            index=0,
            env={"CUDA_VISIBLE_DEVICES": "GPU-bbb"},
            device="cuda:0",
        ),
        SynthesisService(
            catalog,
            settings,
            backend=FakeBackend(catalog.models[catalog.default_model]),
            index=1,
            device="cpu",
            env={"CUDA_VISIBLE_DEVICES": ""},
        ),
    ]
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool(services))) as client:
        wait_ready(client)
        workers = client.get("/health").json()["workers"]
    assert [(w["device"], w["gpu"]) for w in workers] == [("cuda:0", "GPU-bbb"), ("cpu", None)]


def test_empty_input_is_a_400(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "   "})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "input"


def test_unknown_format_is_a_400(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "response_format": "m4a"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "response_format"


def test_an_unknown_format_is_refused_before_the_engine_runs(
    client: TestClient, backend: FakeBackend
) -> None:
    """A format the encoder cannot write must not cost a synthesis."""
    wait_ready(client)
    response = client.post(
        SPEECH, json={"input": "hello", "response_format": "m4a", "stream": False}
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "response_format"
    assert "wav" in error["message"]
    assert backend.requests == []


def test_a_bad_default_format_stops_startup(
    models_dir: Path, catalog: Catalog, backend: FakeBackend
) -> None:
    """Every request naming no format would be a 400, so this is the operator's bug."""
    settings = Settings(
        models_dir=models_dir,
        default_model="model_a",
        api_keys="",
        default_format="m4a",
        warmup=False,
    )
    with pytest.raises(ValueError, match="VOX_DEFAULT_FORMAT.*wav"):
        create_app(
            settings,
            catalog=catalog,
            pool=WorkerPool([SynthesisService(catalog, settings, backend=backend, device="cpu")]),
        )


def test_input_of_only_invisible_characters_is_a_400(client: TestClient) -> None:
    """`strip()` leaves a zero-width space, a BOM and a combining mark behind."""
    wait_ready(client)
    for text in ("\u200b", "\ufeff", "\u0301"):
        response = client.post(SPEECH, json={"input": text})
        assert response.status_code == 400, text
        assert response.json()["error"]["param"] == "input"


def test_an_invisible_character_inside_text_still_synthesizes(
    client: TestClient, backend: FakeBackend
) -> None:
    """The text is passed on as written, not scrubbed."""
    wait_ready(client)
    spoken = "he\u200bllo"
    response = client.post(SPEECH, json={"input": spoken})
    assert response.status_code == 200
    assert backend.requests[-1].text == spoken


def test_a_backend_failure_is_a_500(catalog: Catalog, settings: Settings) -> None:
    from vox_serve.backends import BackendError

    class Broken(FakeBackend):
        def synthesize(self, request: Any) -> Any:
            raise BackendError("CUDA out of memory")

    service = SynthesisService(
        catalog, settings, backend=Broken(catalog.models["model_a"]), device="cpu"
    )
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        wait_ready(client)
        response = client.post(SPEECH, json={"input": "hello"})
    assert response.status_code == 500
    assert "CUDA out of memory" in response.json()["error"]["message"]


def test_requests_before_ready_get_503(catalog: Catalog, settings: Settings) -> None:
    import threading

    gate = threading.Event()

    class Blocked(FakeBackend):
        def load(self) -> None:
            gate.wait(timeout=5)
            super().load()

    service = SynthesisService(
        catalog, settings, backend=Blocked(catalog.models["model_a"]), device="cpu"
    )
    try:
        with TestClient(
            create_app(settings, catalog=catalog, pool=WorkerPool([service]))
        ) as client:
            response = client.post(SPEECH, json={"input": "hello"})
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "model_loading"
    finally:
        gate.set()


# -- models and health -----------------------------------------------------


def test_models_lists_one_entry_per_bundle_with_its_voices(client: TestClient) -> None:
    """Not one model per voice, which is the usual way to get this wrong."""
    wait_ready(client)
    data = client.get("/v1/models").json()

    assert data["object"] == "list"
    entries = {m["id"]: m for m in data["data"]}
    assert entries["model_a"]["voices"] == ["only_a", "shared"]
    # Both are servable, because one engine covers both; only one is active.
    assert entries["model_a"]["loaded"] is True
    assert entries["model_b"]["loaded"] is True
    assert entries["model_a"]["active"] is True
    assert entries["model_b"]["active"] is False
    assert entries["model_a"]["object"] == "model"
    assert entries["model_a"]["default_voice"] == "shared"


def test_models_advertises_the_engine_ahead_of_its_bundles(client: TestClient) -> None:
    """The engine entry is what a station-wide `model` setting can point at.

    It is not a bundle on disk, so it is listed first and carries the union of
    every voice its bundles define, deduplicated: `shared` is in both and
    resolves to one of them.
    """
    wait_ready(client)
    data = client.get("/v1/models").json()["data"]

    assert data[0]["id"] == "indextts"  # engines precede bundles
    assert [m["id"] for m in data[1:]] == ["model_a", "model_b"]
    engine = data[0]
    assert engine["voices"] == ["only_a", "only_b", "shared"]
    assert engine["backend"] == "indextts"
    assert engine["default_voice"] == "shared"
    assert engine["loaded"] is True
    assert engine["active"] is True


def test_an_engine_name_serves_every_character_under_it(client: TestClient) -> None:
    """The whole point: one station-wide model, voice picks the bundle."""
    wait_ready(client)
    for voice, expected in (("only_a", "model_a"), ("only_b", "model_b"), ("shared", "model_a")):
        response = client.post(
            "/v1/audio/speech", json={"input": "Hello.", "model": "indextts", "voice": voice}
        )
        assert response.status_code == 200, response.text
        assert response.headers["X-Vox-Model"] == expected
        assert response.headers["X-Vox-Voice"] == voice


def test_prewarming_an_engine_needs_a_voice(client: TestClient) -> None:
    wait_ready(client)
    refused = client.post("/v1/models/indextts/load")
    assert refused.status_code == 400
    assert "is an engine, not a bundle" in refused.json()["error"]["message"]

    accepted = client.post("/v1/models/indextts/load", params={"voice": "only_b"})
    assert accepted.status_code == 200
    assert accepted.json()["model"] == "model_b"

    unknown = client.post("/v1/models/indextts/load", params={"voice": "nope"})
    assert unknown.status_code == 400


def test_health_reports_loading_then_ready(catalog: Catalog, settings: Settings) -> None:
    import threading

    gate = threading.Event()

    class Blocked(FakeBackend):
        def load(self) -> None:
            gate.wait(timeout=5)
            super().load()

    service = SynthesisService(
        catalog, settings, backend=Blocked(catalog.models["model_a"]), device="cuda:0"
    )
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        first = client.get("/health")
        assert first.status_code == 503
        assert first.json()["status"] == "loading"

        gate.set()
        wait_ready(client)

        ready = client.get("/health").json()
        assert ready["status"] == "ready"
        assert len(ready["workers"]) == 1
        worker = ready["workers"][0]
        assert worker["index"] == 0
        assert worker["model"] == "model_a"
        assert worker["committed_model"] == "model_a"
        assert worker["device"] == "cuda:0"
        assert worker["pinned"] is False


def test_health_reports_a_load_failure(catalog: Catalog, settings: Settings) -> None:
    class Broken(FakeBackend):
        def load(self) -> None:
            raise RuntimeError("checkpoint not found")

    service = SynthesisService(
        catalog, settings, backend=Broken(catalog.models["model_a"]), device="cpu"
    )
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        for _ in range(100):
            body = client.get("/health").json()
            if body["status"] == "error":
                break
        assert body["status"] == "error"
        assert body["workers"][0]["detail"] == "checkpoint not found"


# -- a pool of workers -------------------------------------------------------


def pool_client(
    settings: Settings, catalog: Catalog, services: list[SynthesisService]
) -> TestClient:
    """A client over an explicit pool, so a test decides the topology."""
    return TestClient(create_app(settings, catalog=catalog, pool=WorkerPool(services)))


def test_health_lists_every_worker_and_one_ready_one_is_enough(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    """A card that failed to load is reported, not hidden, and does not take the server down."""

    class Broken(FakeBackend):
        def load(self) -> None:
            raise RuntimeError("no such checkpoint")

    good = SynthesisService(
        mixed_catalog,
        mixed_settings,
        backend=FakeBackend(mixed_catalog.models["model_a"]),
        index=0,
        device="cpu",
    )
    bad = SynthesisService(
        mixed_catalog,
        mixed_settings,
        backend=Broken(mixed_catalog.models["model_b"]),
        index=1,
        home_model="model_b",
        pinned=True,
        device="cpu",
    )
    with pool_client(mixed_settings, mixed_catalog, [good, bad]) as client:
        for _ in range(100):
            body = client.get("/health").json()
            if body["status"] == "ready":
                break
        assert body["status"] == "ready"
        by_index = {w["index"]: w for w in body["workers"]}
        assert by_index[0]["state"] == "ready"
        assert by_index[1]["state"] == "error"
        assert by_index[1]["detail"] == "no such checkpoint"
        assert by_index[1]["pinned"] is True
        assert by_index[1]["model"] == "model_b"


def test_health_is_503_when_no_worker_is_ready(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    class Broken(FakeBackend):
        def load(self) -> None:
            raise RuntimeError("no such checkpoint")

    services = [
        SynthesisService(
            mixed_catalog,
            mixed_settings,
            backend=Broken(mixed_catalog.models["model_a"]),
            index=i,
            device="cpu",
        )
        for i in (0, 1)
    ]
    with pool_client(mixed_settings, mixed_catalog, services) as client:
        for _ in range(100):
            body = client.get("/health")
            if body.status_code == 503 and body.json()["status"] == "error":
                break
        assert body.status_code == 503
        assert len(body.json()["workers"]) == 2


def test_the_worker_that_answered_is_in_the_headers(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    """A bundle pinned to one card is answered by that card, and says so."""
    pinned_b = SynthesisService(
        mixed_catalog,
        mixed_settings,
        backend=FakeBackend(mixed_catalog.models["model_b"]),
        index=1,
        home_model="model_b",
        pinned=True,
        device="cpu",
    )
    pinned_a = SynthesisService(
        mixed_catalog,
        mixed_settings,
        backend=FakeBackend(mixed_catalog.models["model_a"]),
        index=0,
        home_model="model_a",
        pinned=True,
        device="cpu",
    )
    with pool_client(mixed_settings, mixed_catalog, [pinned_a, pinned_b]) as client:
        wait_ready(client)
        response = client.post(SPEECH, json={"input": "hello", "model": "model_b"})
        assert response.status_code == 200
        assert response.headers["x-vox-worker"] == "1"

        buffered = client.post(SPEECH, json={"input": "hello", "model": "model_a", "stream": False})
        assert buffered.headers["x-vox-worker"] == "0"


def test_a_bundle_no_worker_can_reach_is_not_loaded(
    mixed_catalog: Catalog, mixed_settings: Settings
) -> None:
    """`/v1/models` aggregates over workers.

    Two workers pinned to the engine's two bundles make both active at once,
    which one worker never can, and leave the bundle on the other engine with no
    worker able to reach it.
    """
    services = [
        SynthesisService(
            mixed_catalog,
            mixed_settings,
            backend=FakeBackend(mixed_catalog.models[home]),
            index=i,
            home_model=home,
            pinned=True,
            device="cpu",
        )
        for i, home in enumerate(("model_a", "model_b"))
    ]
    with pool_client(mixed_settings, mixed_catalog, services) as client:
        wait_ready(client)
        entries = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert entries["model_a"]["active"] is True
        assert entries["model_b"]["active"] is True
        # Both bundles of the engine are active at once, which one worker cannot do.
        assert entries["indextts"]["active"] is True
        # On another engine, so no worker here can serve it at all.
        assert entries["other_engine"]["loaded"] is False
        assert entries["other_engine"]["active"] is False


# -- auth ------------------------------------------------------------------


@pytest.fixture
def secured(catalog: Catalog, models_dir: Path, backend: FakeBackend) -> Iterator[TestClient]:
    settings = Settings(
        models_dir=models_dir,
        default_model="model_a",
        default_voice="only_a",
        api_keys="secret, second",
        default_format="wav",
    )
    service = SynthesisService(catalog, settings, backend=backend, device="cpu")
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        yield client


def test_auth_disabled_when_no_keys_are_set(client: TestClient) -> None:
    wait_ready(client)
    assert client.post(SPEECH, json={"input": "hello"}).status_code == 200


@pytest.mark.parametrize("key", ["secret", "second"])
def test_any_configured_key_is_accepted(secured: TestClient, key: str) -> None:
    response = secured.post(
        SPEECH, json={"input": "hello"}, headers={"Authorization": f"Bearer {key}"}
    )
    assert response.status_code in (200, 503)  # 503 only if weights are still loading
    assert response.status_code != 401


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "secret"},
        {"Authorization": "Basic secret"},
    ],
)
def test_missing_or_wrong_credentials_are_401(secured: TestClient, headers: dict[str, str]) -> None:
    response = secured.post(SPEECH, json={"input": "hello"}, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_auth_covers_the_model_list(secured: TestClient) -> None:
    assert secured.get("/v1/models").status_code == 401


def test_health_is_reachable_without_a_key(secured: TestClient) -> None:
    """The container healthcheck curls it with no credentials."""
    response = secured.get("/health")
    assert response.status_code in (200, 503)
    assert "status" in response.json()


@pytest.mark.parametrize(
    ("path", "status"),
    [("/health/", 307), ("//health", 404), ("/HEALTH", 404), ("/v1/models/../health", 404)],
)
def test_only_the_exact_health_path_answers(secured: TestClient, path: str, status: int) -> None:
    """A trailing slash is Starlette's redirect; anything else is not the route.

    None of these may answer 200 with the health body: that would be an
    unauthenticated way to read worker state.
    """
    response = secured.get(path, follow_redirects=False)
    assert response.status_code == status
    if status == 307:
        assert response.headers["location"].endswith("/health")


# -- wiring ----------------------------------------------------------------


def test_build_catalog_reads_the_configured_directory(settings: Settings) -> None:
    catalog = build_catalog(settings)
    assert sorted(catalog.models) == ["model_a", "model_b"]


def test_create_app_builds_its_own_catalog_and_workers(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production path: nothing injected, everything from settings.

    Only the worker child is stood in for, so the app really builds its own
    catalog and pool and really points each worker at a `ProcessBackend`.
    The same path against a real child is
    `test_service_process.test_the_app_builds_its_own_workers_on_children`.
    """
    import vox_serve.service as service_module

    monkeypatch.setattr(
        service_module, "ProcessBackend", lambda manifest, **_: FakeBackend(manifest)
    )
    with TestClient(create_app(settings)) as client:
        pool = client.app.state.pool
        assert len(pool.workers) == 1
        assert sorted(pool.workers[0].catalog.models) == ["model_a", "model_b"]
        assert pool.workers[0].model_id == "model_a"
        wait_ready(client)
        assert client.post(SPEECH, json={"input": "hello"}).status_code == 200


def test_audio_is_the_tone_the_backend_produced(client: TestClient) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "response_format": "pcm"})
    samples = np.frombuffer(response.content, dtype="<i2")
    assert len(samples) == SAMPLE_RATE // 4
    assert np.abs(samples).max() > 1000  # not silence


# -- streaming -------------------------------------------------------------


@pytest.fixture
def streaming(catalog: Catalog, models_dir: Path, backend: FakeBackend) -> Iterator[TestClient]:
    """Streaming on, pcm by default: the path with no ffmpeg dependency."""
    settings = Settings(
        models_dir=models_dir,
        default_model="model_a",
        default_voice="only_a",
        api_keys="",
        default_format="pcm",
        stream=True,
        warmup=False,
    )
    service = SynthesisService(catalog, settings, backend=backend, device="cpu")
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        yield client


def test_a_streamed_body_equals_the_buffered_one(streaming: TestClient) -> None:
    """Same audio, same bytes: streaming changes the timing, not the output."""
    wait_ready(streaming)
    streamed = streaming.post(SPEECH, json={"input": "hello"})
    buffered = streaming.post(SPEECH, json={"input": "hello", "stream": False})

    assert streamed.status_code == buffered.status_code == 200
    assert streamed.content == buffered.content
    assert len(np.frombuffer(streamed.content, dtype="<i2")) == SAMPLE_RATE // 4


def test_a_streamed_response_has_no_content_length(streaming: TestClient) -> None:
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello"})
    assert "content-length" not in response.headers
    assert response.headers["content-type"] == "audio/pcm"


def test_opting_out_restores_content_length(streaming: TestClient) -> None:
    """SUB/WAVE's escape hatch: a client that would rather have the length."""
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello", "stream": False})
    assert response.headers["content-length"] == str(len(response.content))


def test_wav_buffers_even_with_streaming_on(streaming: TestClient) -> None:
    """A streamed WAV would have to lie about its length in the header."""
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello", "response_format": "wav"})
    assert response.status_code == 200
    assert response.headers["content-length"] == str(len(response.content))
    assert sf.info(io.BytesIO(response.content)).samplerate == SAMPLE_RATE


def test_flac_buffers_even_with_streaming_on(streaming: TestClient) -> None:
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello", "response_format": "flac"})
    assert response.status_code == 200
    assert response.headers["content-length"] == str(len(response.content))


def test_an_unknown_format_is_refused_on_the_stream_path(
    streaming: TestClient, backend: FakeBackend
) -> None:
    """The stream path checks the format before it asks for a single fragment."""
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello", "response_format": "m4a"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "response_format"
    assert backend.requests == []


def test_a_streamed_response_still_carries_the_vox_headers(streaming: TestClient) -> None:
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello", "voice": "only_a"})
    assert response.headers["x-vox-model"] == "model_a"
    assert response.headers["x-vox-voice"] == "only_a"
    assert response.headers["x-vox-sample-rate"] == str(SAMPLE_RATE)
    # Streaming picks during the first fragment, so the worker is known by the
    # time the headers go out.
    assert response.headers["x-vox-worker"] == "0"


def test_health_reports_the_first_chunk_timing(streaming: TestClient) -> None:
    def worker() -> dict[str, Any]:
        return streaming.get("/health").json()["workers"][0]

    wait_ready(streaming)
    assert worker()["last_first_chunk_s"] is None

    streaming.post(SPEECH, json={"input": "hello"})

    body = worker()
    assert body["last_first_chunk_s"] is not None
    assert body["last_first_chunk_s"] <= body["last_synthesis_s"]


def test_a_missing_ffmpeg_is_a_400_not_a_truncated_stream(
    streaming: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason the check runs before the response is constructed."""
    import vox_serve.audio as audio_module

    wait_ready(streaming)
    monkeypatch.setattr(audio_module.shutil, "which", lambda _: None)
    response = streaming.post(SPEECH, json={"input": "hello", "response_format": "mp3"})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "response_format"


def test_a_backend_failure_before_the_first_fragment_is_a_500(
    catalog: Catalog, models_dir: Path
) -> None:
    """Nothing is on the wire yet, so this is still a JSON error."""
    from vox_serve.backends import BackendError

    settings = Settings(
        models_dir=models_dir,
        default_model="model_a",
        default_voice="only_a",
        api_keys="",
        default_format="pcm",
        stream=True,
        warmup=False,
    )

    class Broken(FakeBackend):
        def stream(self, request: Any) -> Any:
            raise BackendError("CUDA out of memory")
            yield  # pragma: no cover - unreachable, marks this a generator

    service = SynthesisService(
        catalog, settings, backend=Broken(catalog.models["model_a"]), device="cpu"
    )
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        wait_ready(client)
        response = client.post(SPEECH, json={"input": "hello"})

    assert response.status_code == 500
    assert "CUDA out of memory" in response.json()["error"]["message"]


def test_a_stream_that_yields_nothing_is_a_500_with_an_error_body(
    catalog: Catalog, models_dir: Path
) -> None:
    """An engine that returns no fragments and raises nothing must not be a bare 500."""
    settings = Settings(
        models_dir=models_dir,
        default_model="model_a",
        default_voice="only_a",
        api_keys="",
        default_format="pcm",
        stream=True,
        warmup=False,
    )

    class Silent(FakeBackend):
        def stream(self, request: Any) -> Any:
            return iter(())

    service = SynthesisService(
        catalog, settings, backend=Silent(catalog.models["model_a"]), device="cpu"
    )
    with TestClient(create_app(settings, catalog=catalog, pool=WorkerPool([service]))) as client:
        wait_ready(client)
        response = client.post(
            SPEECH, json={"input": "hello", "response_format": "pcm", "stream": True}
        )

    assert response.status_code == 500, response.text
    assert "no audio" in response.json()["error"]["message"]


def test_streaming_a_sibling_bundle_retargets(streaming: TestClient) -> None:
    wait_ready(streaming)
    response = streaming.post(SPEECH, json={"input": "hello", "model": "model_b"})
    assert response.status_code == 200
    assert response.headers["X-Vox-Model"] == "model_b"


# -- body size -------------------------------------------------------------


def _oversize(max_input_chars: int) -> int:
    """Just past the byte limit the middleware enforces."""
    return max(64 * 1024, 8 * max_input_chars) + 1


def test_a_body_over_the_declared_limit_is_refused_without_being_read(
    client: TestClient, settings: Settings
) -> None:
    """A `Content-Length` over the limit is answered before the body arrives."""
    body = b'{"input": "' + b"x" * _oversize(settings.max_input_chars) + b'"}'
    response = client.post(
        SPEECH,
        content=body,
        headers={"content-type": "application/json", "content-length": str(len(body))},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_a_chunked_body_over_the_limit_is_refused(client: TestClient, settings: Settings) -> None:
    """No `Content-Length` to trust, so the bytes are counted as they arrive."""
    chunk = b"x" * 4096
    over = _oversize(settings.max_input_chars) // len(chunk) + 2

    def body():
        for _ in range(over):
            yield chunk

    response = client.post(SPEECH, content=body(), headers={"content-type": "application/json"})
    assert response.status_code == 413, response.text
    assert response.json()["error"]["code"] == "request_too_large"


def test_a_normal_body_is_unaffected_by_the_size_guard(
    client: TestClient, backend: FakeBackend
) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hello", "response_format": "wav"})
    assert response.status_code == 200
    assert len(backend.requests) == 1


# -- input that is all stage direction -------------------------------------


def test_input_that_is_only_a_stage_direction_is_refused(
    client: TestClient, backend: FakeBackend
) -> None:
    """The engine gets an empty string and faults; the caller meant nothing."""
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "*waves*"})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "input"
    assert "stage directions" in response.json()["error"]["message"]
    assert backend.requests == []


def test_input_with_a_direction_and_words_still_speaks(
    client: TestClient, backend: FakeBackend
) -> None:
    wait_ready(client)
    response = client.post(
        SPEECH, json={"input": "*waves* Hello, Master.", "response_format": "wav"}
    )
    assert response.status_code == 200, response.text
    assert len(backend.requests) == 1


# -- speed and seed bounds -------------------------------------------------


def test_a_nan_speed_is_rejected(client: TestClient) -> None:
    """NaN survives a JSON body and would reach the engine as a garbage duration."""
    wait_ready(client)
    response = client.post(
        SPEECH,
        content=b'{"input": "hi", "speed": NaN}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, response.text


def test_an_infinite_speed_still_clamps(client: TestClient, backend: FakeBackend) -> None:
    wait_ready(client)
    response = client.post(
        SPEECH,
        content=b'{"input": "hi", "speed": Infinity}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 200, response.text
    assert backend.requests[-1].speed == SPEED_MAX


@pytest.mark.parametrize("seed", [2**64, -5, 2**63])
def test_a_seed_outside_the_supported_range_is_rejected(client: TestClient, seed: int) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hi", "seed": seed})
    assert response.status_code == 422, response.text


def test_the_largest_supported_seed_is_accepted(client: TestClient, backend: FakeBackend) -> None:
    wait_ready(client)
    response = client.post(SPEECH, json={"input": "hi", "seed": 2**63 - 1})
    assert response.status_code == 200, response.text
    assert backend.requests[-1].seed == 2**63 - 1
