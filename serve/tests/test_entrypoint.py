from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from vox_serve.backends.registry import BACKENDS, create_backend
from vox_serve.manifest import load_manifest


def test_main_serves_on_the_configured_address(monkeypatch: pytest.MonkeyPatch) -> None:
    import vox_serve.__main__ as entry

    seen: dict[str, Any] = {}
    monkeypatch.setenv("VOX_HOST", "127.0.0.1")
    monkeypatch.setenv("VOX_PORT", "9999")
    monkeypatch.setenv("VOX_LOG_LEVEL", "warning")
    monkeypatch.setattr(entry, "create_app", lambda settings: "app")
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))

    entry.main([])

    assert seen == {"app": "app", "host": "127.0.0.1", "port": 9999, "log_level": "warning"}


def test_the_serve_subcommand_is_the_same_server(monkeypatch: pytest.MonkeyPatch) -> None:
    import vox_serve.__main__ as entry

    seen: dict[str, Any] = {}
    monkeypatch.setenv("VOX_HOST", "127.0.0.1")
    monkeypatch.setenv("VOX_PORT", "9999")
    monkeypatch.setenv("VOX_LOG_LEVEL", "warning")
    monkeypatch.setattr(entry, "create_app", lambda settings: "app")
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))

    entry.main(["serve"])

    assert seen == {"app": "app", "host": "127.0.0.1", "port": 9999, "log_level": "warning"}


def test_an_unusable_models_dir_exits_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under a restart policy a traceback per restart buries the reason."""
    import vox_serve.__main__ as entry

    monkeypatch.setenv("VOX_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **kw: None)

    assert entry.main([]) == 2

    err = capsys.readouterr().err
    assert "no usable model bundles" in err
    assert "Traceback" not in err
    assert len([line for line in err.splitlines() if line]) == 1


def test_a_malformed_workers_setting_exits_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import vox_serve.__main__ as entry

    from .conftest import build_bundle

    build_bundle(tmp_path)
    monkeypatch.setenv("VOX_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("VOX_WORKERS", "x")
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **kw: None)

    assert entry.main([]) == 2

    err = capsys.readouterr().err
    assert "VOX_WORKERS" in err and "Traceback" not in err


def test_a_bad_env_value_exits_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`Settings()` itself can refuse a value, and it is the same report."""
    import vox_serve.__main__ as entry

    monkeypatch.setenv("VOX_PORT", "not-a-port")
    monkeypatch.setenv("VOX_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **kw: None)

    assert entry.main([]) == 2

    err = capsys.readouterr().err
    assert err.startswith("vox-serve:") and "Traceback" not in err


def test_the_fetch_subcommand_still_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import vox_serve.__main__ as entry

    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        entry.fetch,
        "run",
        lambda checkpoints, repo, revision, settings: (
            seen.update(checkpoints=checkpoints, repo=repo, revision=revision) or 0
        ),
    )

    assert entry.main(["fetch", "--repo", "some/repo"]) == 0
    assert seen == {"checkpoints": None, "repo": "some/repo", "revision": None}


def test_the_package_is_runnable_as_a_module() -> None:
    """`python -m vox_serve` is the container's CMD, so it must at least start."""
    out = subprocess.run(
        [sys.executable, "-c", "import vox_serve.__main__ as m; print(callable(m.main))"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "True"


# -- IndexTTS ---------------------------------------------------------------


def indextts_bundle(tmp_path: Path, **defaults: Any) -> Path:
    import yaml

    from .conftest import write_wav

    bundle = tmp_path / "idx"
    (bundle / "refs").mkdir(parents=True)
    write_wav(bundle / "refs/spk.wav", 5.0)
    write_wav(bundle / "refs/happy.wav", 6.0)
    (bundle / "model.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "voice_idx_v1",
                "backend": "indextts",
                "default_voice": "pinkie",
                "defaults": {"lang": "EN", "duration_factor": 1.0, **defaults},
                "voices": {
                    "pinkie": {"primary": "refs/spk.wav"},
                    "pinkie_happy": {
                        "primary": "refs/spk.wav",
                        "emo_ref": "refs/happy.wav",
                        "params": {"emo_alpha": 0.4},
                    },
                },
            }
        )
    )
    return bundle


def indextts_backend(tmp_path: Path, **defaults: Any) -> Any:
    manifest = load_manifest(indextts_bundle(tmp_path, **defaults), check_audio=False)
    return create_backend(manifest, {"idx_root": tmp_path / "engine", "device": "cpu"})


def test_the_indextts_loader_returns_the_class_without_importing_torch() -> None:
    backend_cls = BACKENDS["indextts"]()
    assert backend_cls.__name__ == "IndexTTSBackend"
    assert "torch" not in sys.modules


def test_the_indextts_backend_refuses_a_root_with_no_engine_in_it(tmp_path: Path) -> None:
    from vox_serve.backends.base import BackendError

    backend = indextts_backend(tmp_path)
    with pytest.raises(BackendError, match="no indextts/"):
        backend.load()


def test_indextts_synthesize_before_load_is_refused(tmp_path: Path) -> None:
    from vox_serve.backends.base import BackendError, SynthRequest

    backend = indextts_backend(tmp_path)
    request = SynthRequest(text="hi", voice=backend.manifest.voice("pinkie"), seed=1)
    with pytest.raises(BackendError, match="before load"):
        backend.synthesize(request)


def test_indextts_checkpoints_default_under_the_engine_root(tmp_path: Path) -> None:
    backend = indextts_backend(tmp_path)
    assert backend.checkpoints_dir == tmp_path / "engine" / "checkpoints"


def test_a_cpu_worker_follows_the_engine_off_bf16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine turns bf16 off on CPU; casting the fine-tuned GPT anyway leaves
    bf16 weights under fp32 inputs, and the first synthesis fails."""
    from vox_serve.backends import indextts

    class Engine:
        def __init__(self, *, use_bf16: bool, device: str, **_: object) -> None:
            self.use_bf16 = False if device == "cpu" else use_bf16
            self.gpt = self.s2mel = object()

    (tmp_path / "engine" / "indextts").mkdir(parents=True)
    (tmp_path / "engine" / "checkpoints").mkdir()
    (tmp_path / "engine" / "checkpoints" / "config.yaml").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(indextts, "_import_indextts", lambda root: (Engine, None))
    seen: list[bool] = []
    monkeypatch.setattr(
        indextts.IndexTTSBackend,
        "_load_finetuned",
        lambda self, key, module: seen.append(self.use_bf16),
    )

    backend = indextts_backend(tmp_path)
    assert backend.use_bf16 is True
    backend.load()
    assert backend.use_bf16 is False
    assert seen == [False, False]


def test_speed_becomes_the_reciprocal_duration_factor(tmp_path: Path) -> None:
    """`speed` multiplies rate; `duration_factor` multiplies length."""
    from vox_serve.backends.base import SynthRequest

    backend = indextts_backend(tmp_path)
    voice = backend.manifest.voice("pinkie")
    fast = backend._kwargs(SynthRequest(text="hi", voice=voice, seed=1, speed=2.0), "hi")
    slow = backend._kwargs(SynthRequest(text="hi", voice=voice, seed=1, speed=0.5), "hi")
    assert fast["duration_factor"] == pytest.approx(0.5)
    assert slow["duration_factor"] == pytest.approx(2.0)


def test_a_voice_without_an_emotion_reference_sends_no_alpha(tmp_path: Path) -> None:
    """With no reference the engine forces alpha to 1.0, so passing one lies."""
    from vox_serve.backends.base import SynthRequest

    backend = indextts_backend(tmp_path)
    kwargs = backend._kwargs(
        SynthRequest(text="hi", voice=backend.manifest.voice("pinkie"), seed=1), "hi"
    )
    assert "emo_audio_prompt" not in kwargs and "emo_alpha" not in kwargs


def test_an_emotion_voice_sends_its_reference_and_blend(tmp_path: Path) -> None:
    from vox_serve.backends.base import SynthRequest

    backend = indextts_backend(tmp_path)
    voice = backend.manifest.voice("pinkie_happy")
    kwargs = backend._kwargs(SynthRequest(text="hi", voice=voice, seed=1), "hi")
    assert kwargs["emo_audio_prompt"] == str(voice.emo_ref)
    assert kwargs["emo_alpha"] == pytest.approx(0.4)


def test_the_segment_cap_comes_from_the_bundle(tmp_path: Path) -> None:
    """It is what keeps a long line inside the range the model was trained on."""
    from vox_serve.backends.base import SynthRequest

    backend = indextts_backend(tmp_path, max_text_tokens_per_segment=40)
    kwargs = backend._kwargs(
        SynthRequest(text="hi", voice=backend.manifest.voice("pinkie"), seed=1), "hi"
    )
    assert kwargs["max_text_tokens_per_segment"] == 40


def test_the_engine_is_handed_speakable_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage direction must never reach the engine, which would read it aloud."""
    import types

    from vox_serve.backends.base import SynthRequest

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(manual_seed=lambda _: None))
    seen: dict[str, str] = {}

    class Engine:
        def infer(self, *, text: str, **_: object) -> None:
            seen["text"] = text

    backend = indextts_backend(tmp_path)
    backend._tts = Engine()
    voice = backend.manifest.voice("pinkie")
    backend._infer(SynthRequest(text="*giggles* Hahaha!", voice=voice, seed=1), stream=False)
    assert seen["text"] == "Hee hee! Ha ha ha!"


def test_engine_output_becomes_mono_float32(tmp_path: Path) -> None:
    """Buffered gives int16 (N, 1); streaming gives float in int16 range (1, N)."""
    import numpy as np

    from vox_serve.backends.indextts import _to_float32

    buffered = _to_float32(np.array([[32767], [-32767]], dtype=np.int16))
    streamed = _to_float32(np.array([[32767.0, -32767.0]], dtype=np.float32))
    assert buffered.shape == streamed.shape == (2,)
    assert buffered.dtype == streamed.dtype == np.float32
    np.testing.assert_allclose(buffered, streamed)
    assert abs(buffered).max() <= 1.0


def test_streamed_audio_truncates_exactly_as_the_buffered_path_does(tmp_path: Path) -> None:
    """The engine finishes buffered output with `.type(torch.int16)`, which
    truncates. Rounding the streamed side instead leaves the two bodies
    differing by an LSB on most samples."""
    import numpy as np

    from vox_serve.backends.indextts import _to_float32

    # What the engine yields while streaming: unrounded, in int16 range.
    streamed = _to_float32(np.array([[1.9, -1.9, 32766.4]], dtype=np.float32))
    # What it returns buffered, after its own truncation.
    buffered = _to_float32(np.array([[1], [-1], [32766]], dtype=np.int16))
    np.testing.assert_array_equal(streamed, buffered)


class FakeEngine:
    """Enough of IndexTTS2 to exercise segment-cap selection without weights.

    The real splitter packs whole punctuation-delimited clauses up to the
    budget, so uneven clause lengths are what make a greedy fill go lopsided.
    Here `;` stands in for the punctuation and a token is a word.
    """

    class _Tok:
        @staticmethod
        def encode(text: str, allowed_special: str | None = None) -> list[str]:
            return text.replace(";", " ").split()

    tokenizer = _Tok()
    text_process = None

    def split_text_by_tokens(self, text: str, cap: int, prefix: str) -> list[str]:
        budget = max(1, cap - len(prefix.split()))
        segments, current = [], []
        for clause in text.split(";"):
            size = len(clause.split())
            if current and sum(len(c.split()) for c in current) + size > budget:
                segments.append(";".join(current))
                current = [clause]
            else:
                current.append(clause)
        if current:
            segments.append(";".join(current))
        return segments


def capped_backend(tmp_path: Path, **defaults: Any) -> Any:
    backend = indextts_backend(tmp_path, **defaults)
    backend._tts = FakeEngine()
    backend._apply_pron = lambda t: t
    backend._preprocess = lambda t: t  # the engine's pipeline is tested separately
    return backend


def sizes(backend: Any, text: str, cap: int) -> list[int]:
    return [backend._token_len(s) for s in backend._split(text, cap)]


# Four equal clauses. A greedy fill to the cap packs three into the first
# segment and leaves one alone, the shape that splits a line 39/38/19.
LOPSIDED = "a a;b b;c c;d d"


def test_short_text_keeps_the_hard_cap(tmp_path: Path) -> None:
    """One segment means nothing to balance, which is nearly every request."""
    backend = capped_backend(tmp_path, target_text_tokens_per_segment=40)
    assert backend._segment_cap("a b c") == 120


def test_no_target_leaves_the_cap_alone(tmp_path: Path) -> None:
    backend = capped_backend(tmp_path, max_text_tokens_per_segment=8)
    assert backend._segment_cap(LOPSIDED) == 8


def test_the_cap_is_chosen_to_even_the_segments_out(tmp_path: Path) -> None:
    backend = capped_backend(tmp_path, target_text_tokens_per_segment=8)
    chosen = backend._segment_cap(LOPSIDED)
    at_target, balanced = sizes(backend, LOPSIDED, 8), sizes(backend, LOPSIDED, chosen)

    assert at_target == [7, 3] and balanced == [5, 5]
    assert chosen < 8, "the target cap itself was already the evenest"
    assert len(balanced) == len(at_target), "balancing must not change the segment count"
    assert max(balanced) - min(balanced) < max(at_target) - min(at_target)


def test_the_cap_never_exceeds_the_hard_bound(tmp_path: Path) -> None:
    backend = capped_backend(
        tmp_path, target_text_tokens_per_segment=200, max_text_tokens_per_segment=8
    )
    assert backend._segment_cap(LOPSIDED) <= 8
