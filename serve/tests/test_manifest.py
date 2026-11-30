from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vox_serve.backends.registry import REFERENCE_FREE
from vox_serve.manifest import ManifestError, load_manifest

from .conftest import build_bundle, write_wav


def edit(bundle: Path, **changes: object) -> None:
    data = yaml.safe_load((bundle / "model.yaml").read_text())
    data.update(changes)
    (bundle / "model.yaml").write_text(yaml.safe_dump(data, allow_unicode=True))


def test_parses_and_resolves_paths_against_the_bundle(bundle: Path) -> None:
    manifest = load_manifest(bundle)

    assert manifest.id == "test_model"
    assert manifest.backend == "indextts"
    assert manifest.default_voice == "alpha"
    assert sorted(manifest.voices) == ["alpha", "beta"]

    voice = manifest.voice("alpha")
    assert voice.primary.is_absolute() and voice.primary.is_file()
    assert voice.primary == (bundle / "refs/alpha/primary.wav").resolve()
    assert voice.all_refs == (voice.primary,)


def test_weight_path_joins_the_bundle_dir(bundle: Path) -> None:
    manifest = load_manifest(bundle)
    assert manifest.weight_path("gpt_weights") == (bundle / "g.pth").resolve()
    with pytest.raises(ManifestError, match="no 'missing'"):
        manifest.weight_path("missing")


def test_unknown_voice_names_the_alternatives(bundle: Path) -> None:
    manifest = load_manifest(bundle)
    with pytest.raises(ManifestError, match=r"\['alpha', 'beta'\]"):
        manifest.voice("gamma")


def test_missing_file_is_an_error(bundle: Path) -> None:
    (bundle / "refs/alpha/primary.wav").unlink()
    with pytest.raises(ManifestError, match="missing files"):
        load_manifest(bundle)


def test_missing_manifest_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="no model.yaml"):
        load_manifest(tmp_path)


def test_check_audio_without_soundfile_raises_rather_than_skipping(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A silently skipped audio check is the bug this argument exists to avoid."""
    import builtins

    real_import = builtins.__import__

    def no_soundfile(name: str, *args: object, **kwargs: object) -> object:
        if name == "soundfile":
            raise ImportError("no soundfile")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_soundfile)
    with pytest.raises(ManifestError, match="needs soundfile"):
        load_manifest(bundle, check_audio=True)


def test_bad_default_voice_is_an_error(bundle: Path) -> None:
    edit(bundle, default_voice="nope")
    with pytest.raises(ManifestError, match="default_voice 'nope'"):
        load_manifest(bundle)


def test_default_voice_falls_back_to_the_first_listed(bundle: Path) -> None:
    data = yaml.safe_load((bundle / "model.yaml").read_text())
    del data["default_voice"]
    (bundle / "model.yaml").write_text(yaml.safe_dump(data, allow_unicode=True))
    assert load_manifest(bundle).default_voice == "alpha"


def test_unknown_backend_is_rejected_when_a_list_is_given(bundle: Path) -> None:
    with pytest.raises(ManifestError, match="unknown backend"):
        load_manifest(bundle, known_backends=frozenset({"other"}))
    assert load_manifest(bundle, known_backends=frozenset({"indextts"})).id == "test_model"


@pytest.mark.parametrize("key", ["id", "backend", "voices"])
def test_required_keys(bundle: Path, key: str) -> None:
    data = yaml.safe_load((bundle / "model.yaml").read_text())
    del data[key]
    (bundle / "model.yaml").write_text(yaml.safe_dump(data, allow_unicode=True))
    with pytest.raises(ManifestError, match=f"missing required key '{key}'"):
        load_manifest(bundle)


def test_malformed_yaml_is_an_error(bundle: Path) -> None:
    (bundle / "model.yaml").write_text("id: [unclosed\n")
    with pytest.raises(ManifestError):
        load_manifest(bundle)


def test_non_mapping_document_is_an_error(bundle: Path) -> None:
    (bundle / "model.yaml").write_text("- just\n- a list\n")
    with pytest.raises(ManifestError, match="mapping at the top level"):
        load_manifest(bundle)


def test_voices_must_be_a_mapping(bundle: Path) -> None:
    edit(bundle, voices=["alpha"])
    with pytest.raises(ManifestError, match="'voices' must be a mapping"):
        load_manifest(bundle)


def test_voice_must_be_a_mapping(bundle: Path) -> None:
    edit(bundle, voices={"alpha": "refs/alpha/primary.wav"})
    with pytest.raises(ManifestError, match="must be a mapping"):
        load_manifest(bundle)


def test_voice_needs_a_primary(bundle: Path) -> None:
    edit(bundle, voices={"alpha": {"params": {}}})
    with pytest.raises(ManifestError, match="no 'primary'"):
        load_manifest(bundle)


# -- reference-free backends: a voice is a name, not a clip ------------------


def upstream_bundle(tmp_path: Path, voices: dict[str, object] | None = None) -> Path:
    """A bundle whose voices name an upstream server's voices."""
    bundle = tmp_path / "kokoro"
    bundle.mkdir(parents=True, exist_ok=True)
    spec: dict[str, object] = (
        voices if voices is not None else {"heart": {"upstream_voice": "af_heart"}}
    )
    (bundle / "model.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "kokoro",
                "backend": "openai",
                "backend_config": {"url": "http://kokoro:8880/v1", "model": "kokoro"},
                "voices": spec,
            }
        )
    )
    return bundle


def test_a_reference_free_voice_needs_no_primary(tmp_path: Path) -> None:
    manifest = load_manifest(upstream_bundle(tmp_path), reference_free=REFERENCE_FREE)

    heart = manifest.voice("heart")
    assert heart.primary is None
    assert heart.all_refs == ()
    assert heart.params == {"upstream_voice": "af_heart"}


def test_a_reference_free_voice_needs_a_voice_name(tmp_path: Path) -> None:
    """With no reference audio, an upstream voice name is all there is to send."""
    bundle = upstream_bundle(tmp_path, voices={"bella": {"params": {}}})
    with pytest.raises(ManifestError, match="bella.*no 'upstream_voice'"):
        load_manifest(bundle, reference_free=REFERENCE_FREE)


def test_the_same_voice_without_a_primary_fails_for_indextts(tmp_path: Path) -> None:
    """The exemption is per backend, not a relaxation of the rule."""
    bundle = upstream_bundle(tmp_path)
    edit(bundle, backend="indextts")
    with pytest.raises(ManifestError, match="no 'primary'"):
        load_manifest(bundle, reference_free=REFERENCE_FREE)


def test_a_reference_free_bundle_still_checks_its_emotion_reference(tmp_path: Path) -> None:
    """Reference-free means no speaker prompt, not that paths go unchecked."""
    bundle = upstream_bundle(tmp_path)
    edit(bundle, voices={"heart": {"upstream_voice": "af_heart", "emo_ref": "refs/emo.wav"}})
    with pytest.raises(ManifestError, match="missing files"):
        load_manifest(bundle, reference_free=REFERENCE_FREE)


# -- IndexTTS voices: an emotion reference and per-voice parameters ----------


def emotion_bundle(tmp_path: Path, *, emo_ref: str | None = "refs/emo/happy.wav") -> Path:
    """A voice with an emotion reference and its blend weight."""
    bundle = tmp_path / "idx"
    (bundle / "refs/emo").mkdir(parents=True)
    write_wav(bundle / "refs/spk.wav", 5.0)
    write_wav(bundle / "refs/emo/happy.wav", 6.0)
    voice: dict[str, object] = {"primary": "refs/spk.wav", "params": {"emo_alpha": 0.4}}
    if emo_ref is not None:
        voice["emo_ref"] = emo_ref
    (bundle / "model.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "idx",
                "backend": "indextts",
                "voices": {"pinkie_happy": voice},
            }
        )
    )
    return bundle


def test_emotion_reference_resolves_against_the_bundle(tmp_path: Path) -> None:
    voice = load_manifest(emotion_bundle(tmp_path)).voice("pinkie_happy")
    assert voice.emo_ref == (tmp_path / "idx/refs/emo/happy.wav").resolve()
    assert voice.all_refs == (voice.primary, voice.emo_ref)


def test_per_voice_params_carry_the_blend_weight(tmp_path: Path) -> None:
    """alpha 0.4 is the setting listening picked; it belongs to the voice."""
    voice = load_manifest(emotion_bundle(tmp_path)).voice("pinkie_happy")
    assert voice.params == {"emo_alpha": 0.4}


def test_a_voice_without_an_emotion_reference_is_valid(tmp_path: Path) -> None:
    voice = load_manifest(emotion_bundle(tmp_path, emo_ref=None)).voice("pinkie_happy")
    assert voice.emo_ref is None
    assert voice.all_refs == (voice.primary,)


def test_a_missing_emotion_reference_is_an_error(tmp_path: Path) -> None:
    """Otherwise it fails at the first request instead of at startup."""
    bundle = emotion_bundle(tmp_path)
    (bundle / "refs/emo/happy.wav").unlink()
    with pytest.raises(ManifestError, match="missing files"):
        load_manifest(bundle)


def test_an_indextts_bundle_retargets_to_a_zero_shot_one(tmp_path: Path) -> None:
    """The backend restores base weights for a stage the target does not name."""
    tuned = build_bundle(
        tmp_path,
        "tuned",
        backend="indextts",
        extra={"backend_config": {"gpt_weights": "g.pth", "s2mel_weights": "s.pth"}},
    )
    zero_shot = build_bundle(
        tmp_path, "zero_shot", backend="indextts", extra={"backend_config": {}}
    )
    a, b = load_manifest(tuned), load_manifest(zero_shot)
    assert a.can_retarget_to(b) and b.can_retarget_to(a)


# -- paths that escape the bundle ------------------------------------------


@pytest.mark.parametrize("primary", ["../x.wav", "/etc/x.wav", "refs/../../x.wav"])
def test_a_voice_reference_that_leaves_the_bundle_is_refused(tmp_path: Path, primary: str) -> None:
    bundle = build_bundle(tmp_path / "models", "escape")
    edit(bundle, voices={"alpha": {"primary": primary}})
    with pytest.raises(ManifestError, match="voice 'alpha'"):
        load_manifest(bundle)


@pytest.mark.parametrize("weights", ["../../g.pth", "/etc/g.pth"])
def test_a_weight_path_that_leaves_the_bundle_is_refused(tmp_path: Path, weights: str) -> None:
    bundle = build_bundle(
        tmp_path / "models", "escape", extra={"backend_config": {"gpt_weights": weights}}
    )
    manifest = load_manifest(bundle)
    with pytest.raises(ManifestError, match="backend_config 'gpt_weights'"):
        manifest.weight_path("gpt_weights")


def test_an_emo_ref_that_leaves_the_bundle_is_refused(tmp_path: Path) -> None:
    bundle = build_bundle(tmp_path / "models", "escape")
    edit(bundle, voices={"alpha": {"primary": "refs/alpha/primary.wav", "emo_ref": "/etc/x.wav"}})
    with pytest.raises(ManifestError, match="voice 'alpha' 'emo_ref'"):
        load_manifest(bundle)


def test_a_path_inside_the_bundle_is_fine(tmp_path: Path) -> None:
    bundle = build_bundle(tmp_path / "models", "ok")
    manifest = load_manifest(bundle)
    assert manifest.voice("alpha").primary == (bundle / "refs/alpha/primary.wav").resolve()
    assert manifest.weight_path("gpt_weights") == (bundle / "g.pth").resolve()


def test_a_symlink_inside_the_bundle_is_allowed(tmp_path: Path) -> None:
    """The rule is about the text in the manifest, not about where a link lands."""
    bundle = build_bundle(tmp_path / "models", "linked")
    target = bundle / "refs/alpha/primary.wav"
    link = bundle / "refs/alpha/alias.wav"
    link.symlink_to(target.name)
    edit(bundle, voices={"alpha": {"primary": "refs/alpha/alias.wav"}})
    assert load_manifest(bundle).voice("alpha").primary.is_file()
