"""The `openai` backend: a bundle that proxies to another speech server.

A stdlib `http.server` stands in for the upstream. It answers `POST
/v1/audio/speech` with headerless int16 mono, sent chunked, in odd-sized pieces:
that is the shape Kokoro-FastAPI documents, and the odd sizes are what exercise
the sample alignment across chunk boundaries.
"""

from __future__ import annotations

import io
import json
import logging
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from vox_serve.api import create_app
from vox_serve.backends import openai_upstream
from vox_serve.backends.base import BackendError, SynthRequest
from vox_serve.backends.openai_upstream import PROBE_TIMEOUT_S, OpenAIUpstreamBackend
from vox_serve.backends.registry import REFERENCE_FREE
from vox_serve.catalog import Catalog
from vox_serve.manifest import ManifestError, load_manifest
from vox_serve.settings import Settings

SAMPLE_RATE = 24_000
SPEECH = "/v1/audio/speech"


def pcm(seconds: float = 0.5, freq: float = 220.0) -> bytes:
    """The upstream's body: int16 little-endian mono at 24 kHz."""
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False, dtype=np.float32)
    wave = (12000.0 * np.sin(2 * np.pi * freq * t)).astype("<i2")
    return wave.tobytes()


def floats(payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0


class _Upstream(ThreadingHTTPServer):
    """The fake: `token` gates auth, `chunk_size` sets the piecewise delivery."""

    def __init__(self, chunk_size: int = 1021, chunk_sleep_s: float = 0.0) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.chunk_size = chunk_size
        self.chunk_sleep_s = chunk_sleep_s
        # Seconds to stop delivering audio after the first chunk, so a client's
        # read is parked with nothing coming.
        self.stall_s = 0.0
        # Overrides the audio the fake streams, for a body that is not a tone.
        self.audio: bytes | None = None
        # The status the fake answers the probe GET with.
        self.get_status = 200
        self.token = ""
        self.received: list[dict[str, Any]] = []
        self.auth_seen: list[str] = []
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    def start(self) -> str:
        self.thread.start()
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/v1"

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Upstream

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        body = b'{"object":"list","data":[]}'
        self.send_response(self.server.get_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != SPEECH:
            self._error(404, f"no route {self.path}")
            return
        self.server.auth_seen.append(self.headers.get("Authorization", ""))
        if self.server.token and self.headers.get("Authorization", "") != (
            f"Bearer {self.server.token}"
        ):
            self._error(401, "invalid api key")
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        self.server.received.append(payload)

        if payload.get("input") == "boom":
            self._error(400, "voice 'af_heart' is not available")
            return

        audio = pcm() if self.server.audio is None else self.server.audio
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        size = self.server.chunk_size
        for index, start in enumerate(range(0, len(audio), size)):
            piece = audio[start : start + size]
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            self.wfile.flush()
            if index == 0 and self.server.stall_s:
                time.sleep(self.server.stall_s)
            elif self.server.chunk_sleep_s:
                time.sleep(self.server.chunk_sleep_s)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _error(self, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "invalid_request_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def upstream() -> Any:
    server = _Upstream()
    yield server
    server.stop()


def openai_bundle(
    root: Path,
    url: str,
    model_id: str = "kokoro",
    *,
    voices: dict[str, str] | None = None,
    backend: str = "openai",
    extra_config: dict[str, Any] | None = None,
) -> Path:
    """A bundle whose voices are names on the upstream, with no reference audio."""
    voices = voices or {"heart": "af_heart", "bella": "af_bella"}
    bundle = root / model_id
    bundle.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {"url": url, "model": model_id}
    config.update(extra_config or {})
    (bundle / "model.yaml").write_text(
        yaml.safe_dump(
            {
                "id": model_id,
                "backend": backend,
                "default_voice": next(iter(voices)),
                "backend_config": config,
                "voices": {name: {"upstream_voice": v} for name, v in voices.items()},
            },
            allow_unicode=True,
        )
    )
    return bundle


def load_openai(bundle: Path) -> Any:
    """A reference-free bundle, loaded the way the catalog and the child load one."""
    return load_manifest(bundle, check_audio=False, reference_free=REFERENCE_FREE)


def backend_for(upstream: _Upstream, tmp_path: Path, **kwargs: Any) -> OpenAIUpstreamBackend:
    """The backend a bundle in `tmp_path` builds, pointed at the fake upstream."""
    return OpenAIUpstreamBackend(load_openai(openai_bundle(tmp_path, upstream.start(), **kwargs)))


def request_for(
    backend: OpenAIUpstreamBackend, text: str = "hello", voice: str = "heart"
) -> SynthRequest:
    return SynthRequest(text=text, voice=backend.manifest.voice(voice), seed=7, speed=1.0)


# -- synthesize --------------------------------------------------------------


def test_synthesize_returns_the_whole_body_as_floats(upstream: _Upstream, tmp_path: Path) -> None:
    backend = backend_for(upstream, tmp_path)
    result = backend.synthesize(request_for(backend))

    assert result.sample_rate == SAMPLE_RATE
    assert result.samples.dtype == np.float32
    assert np.array_equal(result.samples, floats(pcm()))
    assert np.all(np.abs(result.samples) <= 1.0)

    sent = upstream.received[-1]
    assert sent["input"] == "hello"
    assert sent["voice"] == "af_heart"
    assert sent["model"] == "kokoro"
    assert sent["response_format"] == "pcm"
    assert sent["stream"] is True
    assert sent["speed"] == 1.0


def test_an_upstream_4xx_becomes_a_backend_error_with_its_message(
    upstream: _Upstream, tmp_path: Path
) -> None:
    backend = backend_for(upstream, tmp_path)
    with pytest.raises(BackendError, match=r"400.*voice 'af_heart' is not available"):
        backend.synthesize(request_for(backend, text="boom"))


def dead_port() -> int:
    """A port nothing is listening on: the socket is closed straight away."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_refused_connection_names_the_url(tmp_path: Path) -> None:
    """A dead upstream is a message an operator can act on."""
    port = dead_port()
    url = f"http://127.0.0.1:{port}/v1"
    backend = OpenAIUpstreamBackend(load_openai(openai_bundle(tmp_path, url)))
    with pytest.raises(BackendError, match=f"upstream {url}/audio/speech unreachable"):
        backend.synthesize(request_for(backend))


def test_an_unauthorized_request_reports_the_status(upstream: _Upstream, tmp_path: Path) -> None:
    """No `api_key_env` means no header, which the upstream refuses."""
    upstream.token = "expected-token"
    backend = backend_for(upstream, tmp_path)
    with pytest.raises(BackendError, match=r"401.*invalid api key"):
        backend.synthesize(request_for(backend))
    assert upstream.auth_seen == [""]


# -- auth --------------------------------------------------------------------


def test_api_key_env_is_sent_as_a_bearer_token(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream.token = "sekret"
    monkeypatch.setenv("KOKORO_API_KEY", "sekret")
    backend = backend_for(upstream, tmp_path, extra_config={"api_key_env": "KOKORO_API_KEY"})
    assert backend.synthesize(request_for(backend)).samples.size
    assert upstream.auth_seen == ["Bearer sekret"]


def test_a_missing_api_key_env_fails_clearly(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KOKORO_API_KEY", raising=False)
    backend = backend_for(upstream, tmp_path, extra_config={"api_key_env": "KOKORO_API_KEY"})
    with pytest.raises(BackendError, match="KOKORO_API_KEY' is not set"):
        backend.synthesize(request_for(backend))


@pytest.mark.parametrize("probe", [True, False])
def test_the_key_is_not_carried_by_a_redirect(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: bool
) -> None:
    """urllib copies ordinary headers onto a redirected request; unredirected ones
    stay put, so a redirect to another host cannot leak the key."""
    monkeypatch.setenv("KOKORO_API_KEY", "sekret")
    backend = backend_for(upstream, tmp_path, extra_config={"api_key_env": "KOKORO_API_KEY"})
    req = backend._probe_request() if probe else backend._speech_request(request_for(backend))
    assert req.get_header("Authorization") == "Bearer sekret"
    assert "Authorization" not in req.headers, "the key must not ride along a redirect"


# -- streaming ---------------------------------------------------------------


def test_stream_fragments_concatenate_to_the_whole_body(
    upstream: _Upstream, tmp_path: Path
) -> None:
    backend = backend_for(upstream, tmp_path)
    fragments = list(backend.stream(request_for(backend)))

    assert sum(f.samples.size for f in fragments) * 2 == len(pcm())
    assert np.array_equal(np.concatenate([f.samples for f in fragments]), floats(pcm()))
    assert all(f.sample_rate == SAMPLE_RATE for f in fragments)
    for fragment in fragments[:-1]:
        assert fragment.samples.size >= int(SAMPLE_RATE * 0.25)
    assert len(fragments) > 1, "a single fragment proves nothing about chunking"


def test_odd_byte_chunk_boundaries_keep_samples_aligned(
    upstream: _Upstream, tmp_path: Path
) -> None:
    """1021-byte chunks land mid-sample, so alignment has to be carried over."""
    upstream.chunk_size = 1021
    backend = backend_for(upstream, tmp_path)
    fragments = list(backend.stream(request_for(backend)))

    assert sum(f.samples.size for f in fragments) * 2 == len(pcm())  # nothing lost, nothing doubled
    assert np.array_equal(np.concatenate([f.samples for f in fragments]), floats(pcm()))


def test_cancel_stops_at_the_next_fragment_boundary(upstream: _Upstream, tmp_path: Path) -> None:
    upstream.chunk_size = 2048
    upstream.chunk_sleep_s = 0.02
    backend = backend_for(upstream, tmp_path)
    seen = 0
    for fragment in backend.stream(request_for(backend)):
        seen += fragment.samples.size
        backend.cancel()
    assert 0 < seen < len(pcm()) // 2, "cancel() never arrived mid-stream"
    assert backend.synthesize(request_for(backend)).samples.size, "cancel() is not sticky"


def test_cancel_from_another_thread_wakes_a_blocked_read(
    upstream: _Upstream, tmp_path: Path
) -> None:
    """The worker's real calling pattern: `cancel()` arrives from a second thread.

    The upstream stops delivering after one chunk, so the read is parked.
    `cancel()` closes the connection, which is what unblocks it; the generator
    ends and raises nothing.
    """
    upstream.chunk_size = 1024
    upstream.stall_s = 2.0
    backend = backend_for(upstream, tmp_path)
    fragments = backend.stream(request_for(backend))
    first = next(fragments)

    threading.Timer(0.2, backend.cancel).start()
    deadline = time.monotonic() + 3.0
    while True:
        try:
            next(fragments)
        except StopIteration:
            break
        assert time.monotonic() < deadline, "cancel() did not wake the read"
    assert first.samples.size
    assert time.monotonic() < deadline - 1.0, "cancel() waited for the stall to expire"


def test_a_body_shorter_than_one_sample_is_reported_as_no_audio(
    upstream: _Upstream, tmp_path: Path
) -> None:
    """The odd trailing byte is not audio, and must not silence the error."""
    upstream.audio = b"\x01"
    backend = backend_for(upstream, tmp_path)
    with pytest.raises(BackendError, match="upstream returned no audio"):
        list(backend.stream(request_for(backend)))


def test_load_probes_the_upstream_without_raising(tmp_path: Path) -> None:
    """A server that is down now must not keep the worker from starting."""
    backend = OpenAIUpstreamBackend(
        load_openai(openai_bundle(tmp_path, f"http://127.0.0.1:{dead_port()}/v1"))
    )
    backend.load()  # logs a warning, raises nothing


def test_a_probe_that_answers_with_404_is_logged_as_answered(
    upstream: _Upstream, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An OpenAI server 404s its base URL while serving /audio/speech fine."""
    upstream.get_status = 404
    backend = backend_for(upstream, tmp_path)
    with caplog.at_level(logging.INFO, logger="vox_serve.backends.openai_upstream"):
        backend.load()
    text = caplog.text
    assert "answered the probe with 404" in text
    assert "not answering" not in text


def test_the_probe_uses_its_own_short_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker startup must not sit behind a synthesis-length timeout."""
    seen: dict[str, Any] = {}

    def fake_urlopen(req: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    backend = OpenAIUpstreamBackend(load_openai(openai_bundle(tmp_path, "http://up:1/v1")))
    backend.load()
    assert seen["timeout"] == PROBE_TIMEOUT_S
    assert seen["timeout"] < 120.0


def test_retarget_swaps_the_url_without_weights(tmp_path: Path) -> None:
    first = _Upstream()
    backend = backend_for(first, tmp_path)
    second = _Upstream()
    try:
        target = load_openai(
            openai_bundle(
                tmp_path / "b", second.start(), model_id="kokoro_b", voices={"nat": "af_nova"}
            )
        )
        backend.retarget(target)
        result = backend.synthesize(SynthRequest(text="hello", voice=target.voice("nat"), seed=1))
        assert result.samples.size
        assert second.received[-1]["voice"] == "af_nova"
        assert second.received[-1]["model"] == "kokoro_b"
    finally:
        first.stop()
        second.stop()


# -- backend_config ----------------------------------------------------------


@pytest.mark.parametrize("sample_rate", ["24k", 0, -1, "0"])
def test_a_sample_rate_that_is_not_a_positive_int_is_refused(
    tmp_path: Path, sample_rate: Any
) -> None:
    bundle = openai_bundle(tmp_path, "http://up:1/v1", extra_config={"sample_rate": sample_rate})
    with pytest.raises(BackendError, match="kokoro: backend_config sample_rate"):
        OpenAIUpstreamBackend(load_openai(bundle))


def test_a_retarget_to_a_bad_timeout_leaves_every_attribute_alone(
    tmp_path: Path, upstream: _Upstream
) -> None:
    """A bundle that fails to parse must not leave the engine half-pointed at it."""
    backend = backend_for(upstream, tmp_path)
    before = (
        backend.manifest.id,
        backend.base_url,
        backend.model,
        backend.api_key_env,
        backend.sample_rate,
        backend.timeout_s,
    )
    bad = load_openai(
        openai_bundle(tmp_path, "http://other:1/v1", model_id="evil", extra_config={"timeout_s": 0})
    )
    with pytest.raises(BackendError, match="evil: backend_config timeout_s"):
        backend.retarget(bad)
    after = (
        backend.manifest.id,
        backend.base_url,
        backend.model,
        backend.api_key_env,
        backend.sample_rate,
        backend.timeout_s,
    )
    assert after == before


# -- the manifest rule -------------------------------------------------------


def test_a_bundle_with_no_primary_loads_for_openai_and_not_for_indextts(
    tmp_path: Path,
) -> None:
    bundle = openai_bundle(tmp_path, "http://upstream:8880/v1")
    manifest = load_manifest(bundle, reference_free=REFERENCE_FREE)
    assert all(v.primary is None for v in manifest.voices.values())

    raw = yaml.safe_load((bundle / "model.yaml").read_text())
    raw["backend"] = "indextts"
    (bundle / "model.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ManifestError, match="no 'primary'"):
        load_manifest(bundle, reference_free=REFERENCE_FREE)


# -- end to end through a real child process ---------------------------------


def test_the_app_serves_an_openai_bundle_from_a_child_process(
    upstream: _Upstream, tmp_path: Path
) -> None:
    """The production path: `create_app`, a worker child, and the real backend."""
    models = tmp_path / "models"
    openai_bundle(models, upstream.start())
    settings = Settings(
        models_dir=models,
        default_model="kokoro",
        workers="cpu",
        api_keys="",
        default_format="pcm",
        warmup=False,
        request_timeout_s=20.0,
    )
    with TestClient(create_app(settings)) as client:
        for _ in range(250):
            if client.get("/health").status_code == 200:
                break
            time.sleep(0.02)
        assert client.get("/health").status_code == 200, client.get("/health").json()

        response = client.post(SPEECH, json={"input": "hello", "voice": "heart"})
        assert response.status_code == 200, response.text
        assert response.content == pcm()
        assert upstream.received[-1]["voice"] == "af_heart"

        streamed = client.post(SPEECH, json={"input": "hello", "voice": "bella", "stream": True})
        assert streamed.status_code == 200
        assert streamed.content == pcm()


def test_the_catalog_lists_the_openai_engine(upstream: _Upstream, tmp_path: Path) -> None:
    models = tmp_path / "models"
    openai_bundle(models, upstream.start())
    catalog = Catalog.scan(models, default_model="kokoro")
    assert catalog.backends() == ["openai"]
    assert catalog.resolve(model="openai", voice="heart").manifest.id == "kokoro"


# -- the url is a server address -------------------------------------------


@pytest.mark.parametrize(
    "url", ["file:///etc/", "ftp://x", "http://", "https://", "/v1", "not a url"]
)
def test_a_url_that_is_not_a_network_address_is_refused(tmp_path: Path, url: str) -> None:
    """`urlopen` follows `file://`, so a manifest must not be able to name a file."""
    bundle = openai_bundle(tmp_path, url)
    with pytest.raises(BackendError, match="must be http:// or https:// with a host"):
        OpenAIUpstreamBackend(load_openai(bundle))


def test_a_bundle_with_no_url_is_refused_by_name(tmp_path: Path) -> None:
    bundle = openai_bundle(tmp_path, "", model_id="kokoro")
    with pytest.raises(BackendError, match="kokoro: backend_config has no 'url'"):
        OpenAIUpstreamBackend(load_openai(bundle))


@pytest.mark.parametrize(
    "url", ["http://h:1/v1", "https://up.example:8443", "https://up.example/v1/"]
)
def test_a_network_address_is_accepted(tmp_path: Path, url: str) -> None:
    backend = OpenAIUpstreamBackend(load_openai(openai_bundle(tmp_path, url)))
    assert backend.url.endswith("/audio/speech")
    assert backend.url.startswith(("http://", "https://"))


def test_a_retarget_to_a_bad_url_is_refused_and_changes_nothing(
    tmp_path: Path, upstream: _Upstream
) -> None:
    """The engine keeps serving the bundle it had, rather than half-swapping."""
    backend = backend_for(upstream, tmp_path)
    good = backend.base_url
    bad = load_openai(openai_bundle(tmp_path, "file:///etc/passwd", model_id="evil"))
    with pytest.raises(BackendError, match="evil:"):
        backend.retarget(bad)
    assert backend.manifest.id == "kokoro"
    assert backend.base_url == good


def test_a_buffered_body_over_the_cap_is_refused(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = backend_for(upstream, tmp_path)
    monkeypatch.setattr(openai_upstream, "MAX_RESPONSE_BYTES", 1000)
    with pytest.raises(BackendError, match="over the 1000 byte limit"):
        backend.synthesize(request_for(backend))


def test_a_streamed_body_over_the_cap_is_refused(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = backend_for(upstream, tmp_path)
    monkeypatch.setattr(openai_upstream, "MAX_RESPONSE_BYTES", 1000)
    with pytest.raises(BackendError, match="over the 1000 byte limit"):
        list(backend.stream(request_for(backend)))
