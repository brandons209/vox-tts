"""Checks that need no GPU and no running service.

The import guard is the load-bearing one: it is what keeps `vox-train`'s
dependency on `vox-serve` light and the test suite runnable on a machine with
no CUDA. Without it, someone adds a convenience import at the top of a backend
and nobody notices until a CPU-only install of vox-train pulls torch in.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from vox_serve.backends import known_backends
from vox_serve.backends.registry import BACKENDS, create_backend
from vox_serve.manifest import ManifestError, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = ("torch", "torchaudio", "fastapi", "indextts", "uvicorn")


@pytest.mark.parametrize(
    "module",
    [
        "vox_serve",
        "vox_serve.manifest",
        "vox_serve.catalog",
        "vox_serve.backends.registry",
        "vox_serve.gpus",
    ],
)
def test_importing_the_core_pulls_in_no_engine_and_no_web_server(module: str) -> None:
    code = (
        f"import {module}, sys;"
        f"leaked=[m for m in {FORBIDDEN!r} if m in sys.modules];"
        "print(','.join(leaked))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"{module} imported {out.stdout.strip()}"


def test_the_registry_lists_every_backend_module() -> None:
    assert known_backends() == frozenset(BACKENDS) == frozenset({"indextts", "openai"})


def test_creating_an_unknown_backend_is_a_clear_error(bundle: Path) -> None:
    manifest = load_manifest(bundle, check_audio=False)
    object.__setattr__(manifest, "backend", "nonexistent")
    with pytest.raises(ValueError, match="unknown backend 'nonexistent'"):
        create_backend(manifest)


# -- the bundles actually in this repo -------------------------------------


def real_bundles() -> list[Path]:
    return sorted(p.parent for p in (REPO_ROOT / "models").glob("*/model.yaml"))


def test_the_repo_ships_bundles() -> None:
    assert real_bundles(), "no models/*/model.yaml found"


@pytest.mark.parametrize("bundle_dir", real_bundles(), ids=lambda p: p.name)
def test_shipped_manifests_are_valid(bundle_dir: Path) -> None:
    """Catches a typo in a path or a renamed ref WAV, with no GPU."""
    manifest = load_manifest(bundle_dir, check_audio=True, known_backends=known_backends())

    assert manifest.id == bundle_dir.name
    assert manifest.voices
    assert manifest.default_voice in manifest.voices
    for voice in manifest.voices.values():
        assert all(p.is_file() for p in voice.all_refs)


# The two stages, by the key the backend looks them up under.
CHECKPOINT_KEYS = ("gpt_weights", "s2mel_weights")


@pytest.mark.parametrize("bundle_dir", real_bundles(), ids=lambda p: p.name)
def test_shipped_manifests_name_their_checkpoints(bundle_dir: Path) -> None:
    """Weights are gitignored, so check the names resolve, not that they exist.

    An IndexTTS bundle may leave a stage out and run it on base weights.
    """
    manifest = load_manifest(bundle_dir, check_audio=False)
    for key in CHECKPOINT_KEYS:
        if key not in manifest.backend_config:
            continue
        assert manifest.weight_path(key).parent == bundle_dir.resolve()


def test_shipped_bundles_can_all_retarget_to_each_other() -> None:
    """One server serves every shipped bundle by swapping checkpoints.

    A bundle on an engine nothing else ships is not servable alongside the
    others, and the failure is quiet: the server 400s it rather than swapping,
    which reads as a routing bug rather than a manifest one. Catch it here, when
    the bundle is added, instead of in deployment.
    """
    manifests = [load_manifest(bundle_dir, check_audio=False) for bundle_dir in real_bundles()]
    first = manifests[0]
    for other in manifests[1:]:
        assert first.can_retarget_to(other), f"{first.id} cannot retarget to {other.id}"
        assert other.can_retarget_to(first), f"{other.id} cannot retarget to {first.id}"


def test_the_pinkie_bundle_matches_what_the_gate_passed_on() -> None:
    """The pair two listening passes preferred over the previous checkpoint."""
    manifest = load_manifest(REPO_ROOT / "models" / "pinkie_idx_v2")

    assert manifest.backend == "indextts"
    assert manifest.default_voice == "pinkie"
    assert manifest.weight_path("gpt_weights").name == "gpt_e03_s1125.pth"
    assert manifest.weight_path("s2mel_weights").name == "s2mel_e28_s6524.pth"
    # Measured within 0.6% of corpus pace, so no correction is wanted.
    assert manifest.defaults["duration_factor"] == 1.0
    # The default voice sends no emotion reference; with none the engine forces
    # alpha to 1.0, so an alpha here would be a silent no-op.
    assert manifest.voice("pinkie").emo_ref is None
    assert manifest.voice("pinkie").params == {}


def test_every_pinkie_emotion_voice_uses_the_blend_that_won() -> None:
    """0.4 is what the emotion-blend sweep settled on."""
    manifest = load_manifest(REPO_ROOT / "models" / "pinkie_idx_v2")
    emotion_voices = [v for v in manifest.voices.values() if v.emo_ref is not None]

    assert len(emotion_voices) == 5, "one per style class the corpus labels"
    for voice in emotion_voices:
        assert voice.params["emo_alpha"] == 0.4, voice.name
        assert voice.emo_ref.is_file()


def test_every_indextts_bundle_keeps_the_settings_the_gates_settled() -> None:
    """The two tests above pin Pinkie; these are the same rules for every character.

    So a new character inherits the invariants instead of needing its own copy of
    them. `duration_factor` is the load-bearing one: correcting a character's
    pace toward its corpus average is rejected by blind listening, because a
    corpus baseline describes the source material, not the character.
    """
    for bundle_dir in real_bundles():
        manifest = load_manifest(bundle_dir)

        assert manifest.defaults["duration_factor"] == 1.0, manifest.id
        # With no emotion reference the engine forces alpha to 1.0, so an alpha
        # on the default voice would be a silent no-op.
        default = manifest.voice(manifest.default_voice)
        assert default.emo_ref is None, manifest.id
        assert default.params == {}, manifest.id

        for voice in manifest.voices.values():
            if voice.emo_ref is None:
                continue
            assert voice.params["emo_alpha"] == 0.4, f"{manifest.id}/{voice.name}"
            assert voice.emo_ref.is_file(), f"{manifest.id}/{voice.name}"


def test_a_bundle_with_no_manifest_is_reported_clearly(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="no model.yaml"):
        load_manifest(tmp_path)


def test_no_shipped_bundle_id_collides_with_an_engine_name() -> None:
    """`model` accepts an engine name, and a bundle id of the same spelling wins.

    That precedence is what stops engine names changing an existing deployment,
    but it also makes the engine unnameable. Ship no bundle called `indextts`
    and the question never arises.
    """
    ids = {p.name for p in real_bundles()}
    assert not ids & set(BACKENDS), f"bundle id shadows an engine name: {ids & set(BACKENDS)}"
