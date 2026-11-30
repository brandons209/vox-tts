"""Fixtures: throwaway bundles and a backend that never touches a GPU.

Reference WAVs are generated at chosen durations so duration rules can be
tested without the real bundles.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml

from vox_serve.backends import SynthRequest, SynthResult
from vox_serve.catalog import Catalog
from vox_serve.manifest import ModelManifest
from vox_serve.settings import Settings

from .fakes import SAMPLE_RATE
from .fakes import tone as make_tone

SERVE_DIR = Path(__file__).resolve().parents[1]
CHILD_BACKEND_TARGET = "tests.fakes:ChildFake"


def child_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a worker child import `tests.fakes`, as an operator backend would.

    The child inherits our environment, so the `serve` directory has to be on
    `PYTHONPATH` for the whole process, not just for the test that asked.
    """
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(SERVE_DIR), os.environ.get("PYTHONPATH", "")])
    )


def worker_pids() -> list[int]:
    """Live worker children of this process, for the leak checks."""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
        except OSError:
            continue
        ppid = [line for line in status.splitlines() if line.startswith("PPid:")]
        if ppid and int(ppid[0].split()[1]) == os.getpid() and "vox_serve.worker" in cmdline:
            out.append(int(pid))
    return out


def write_wav(path: Path, seconds: float, freq: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False, dtype=np.float32)
    sf.write(path, (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), SAMPLE_RATE)
    return path


def build_bundle(
    root: Path,
    model_id: str = "test_model",
    *,
    voices: dict[str, float] | None = None,
    default_voice: str | None = None,
    backend: str = "indextts",
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a bundle directory. `voices` maps voice name -> primary duration."""
    voices = voices or {"alpha": 5.0, "beta": 4.0}
    bundle = root / model_id
    spec: dict[str, Any] = {}
    for name, duration in voices.items():
        write_wav(bundle / "refs" / name / "primary.wav", duration)
        spec[name] = {"primary": f"refs/{name}/primary.wav"}

    manifest: dict[str, Any] = {
        "id": model_id,
        "backend": backend,
        "display_name": f"Test {model_id}",
        "default_voice": default_voice or next(iter(voices)),
        "backend_config": {"gpt_weights": "g.pth", "s2mel_weights": "s.pth"},
        "defaults": {"lang": "EN", "duration_factor": 1.0},
        "voices": spec,
    }
    manifest.update(extra or {})
    (bundle / "model.yaml").write_text(yaml.safe_dump(manifest, allow_unicode=True))
    return bundle


class FakeBackend:
    """Records what it was asked for and returns a short tone.

    `stream` yields slices of exactly the tone `synthesize` returns. Tests lean
    on that: a streamed response is asserted byte-equal to a buffered one, which
    only means anything if both paths carry identical audio.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        *,
        seconds: float = 0.25,
        fragments: int = 3,
        **_: Any,
    ) -> None:
        self.manifest = manifest
        self.seconds = seconds
        self.fragments = fragments
        self.requests: list[SynthRequest] = []
        self.loaded = False
        self.max_concurrent = 0
        self.cancelled = 0
        self.retargets: list[str] = []
        self._concurrent = 0

    def load(self) -> None:
        self.loaded = True

    def retarget(self, manifest: ModelManifest) -> None:
        # Recorded rather than counted: the order tests which bundle a queued
        # request ran against, which is the whole invariant.
        self.retargets.append(manifest.id)
        self.manifest = manifest

    def tone(self) -> np.ndarray:
        return make_tone(self.seconds)

    def synthesize(self, request: SynthRequest) -> SynthResult:
        self._concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self._concurrent)
        try:
            self.requests.append(request)
            return SynthResult(SAMPLE_RATE, self.tone())
        finally:
            self._concurrent -= 1

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        self._concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self._concurrent)
        try:
            self.requests.append(request)
            for piece in np.array_split(self.tone(), self.fragments):
                yield SynthResult(SAMPLE_RATE, piece)
        finally:
            self._concurrent -= 1

    def cancel(self) -> None:
        self.cancelled += 1

    def close(self) -> None:
        pass


@pytest.fixture
def registry() -> Iterator[dict[str, Any]]:
    """Registry writes must not leak into the rest of the suite."""
    from vox_serve.backends.registry import BACKENDS

    snapshot = dict(BACKENDS)
    yield BACKENDS
    BACKENDS.clear()
    BACKENDS.update(snapshot)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return build_bundle(tmp_path / "models")


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    """Two bundles of one character sharing a voice name."""
    root = tmp_path / "models"
    build_bundle(root, "model_a", voices={"shared": 5.0, "only_a": 4.0})
    build_bundle(root, "model_b", voices={"shared": 6.0, "only_b": 4.5})
    return root


@pytest.fixture
def mixed_models_dir(tmp_path: Path) -> Path:
    """Two bundles the server can swap between, plus one on a different engine.

    The third names a backend the registry does not know: with one engine
    shipped, that is the only way to build a bundle `can_retarget_to` refuses.
    """
    root = tmp_path / "mixed"
    build_bundle(root, "model_a", voices={"only_a": 4.0})
    build_bundle(root, "model_b", voices={"only_b": 4.5})
    build_bundle(root, "other_engine", voices={"only_c": 4.0}, backend="other_engine")
    return root


@pytest.fixture
def mixed_settings(mixed_models_dir: Path) -> Settings:
    return Settings(
        models_dir=mixed_models_dir,
        default_model="model_a",
        api_keys="",
        default_format="wav",
        max_queue=4,
        warmup=False,
    )


@pytest.fixture
def mixed_catalog(mixed_settings: Settings) -> Catalog:
    return Catalog.scan(
        mixed_settings.models_dir,
        default_model=mixed_settings.default_model,
        aliases=mixed_settings.alias_map,
    )


@pytest.fixture
def settings(models_dir: Path) -> Settings:
    return Settings(
        models_dir=models_dir,
        default_model="model_a",
        default_voice="only_a",
        api_keys="",
        default_format="wav",
        max_queue=4,
        # Off by default here so tests that count synthesis calls see only
        # their own. The warmup tests turn it back on explicitly.
        warmup=False,
    )


@pytest.fixture
def catalog(settings: Settings) -> Catalog:
    return Catalog.scan(
        settings.models_dir,
        default_model=settings.default_model,
        default_voice=settings.default_voice,
        aliases=settings.alias_map,
    )


@pytest.fixture
def tone() -> np.ndarray:
    return make_tone()
