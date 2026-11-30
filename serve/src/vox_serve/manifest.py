"""Model bundle manifests.

A bundle is a directory holding checkpoints, reference audio and a `model.yaml`
describing them. Paths inside the manifest are relative to the bundle, so a
bundle can be mounted anywhere.

This module depends on PyYAML and nothing else: `vox_train` imports it, and
`load_manifest` runs long before any backend is constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ManifestError(ValueError):
    """A manifest is missing, malformed, or points at files that do not exist."""


# The per-voice key a reference-free backend conditions on: the upstream's own
# voice name, kept in `VoiceSpec.params`.
UPSTREAM_VOICE = "upstream_voice"


@dataclass(frozen=True)
class VoiceSpec:
    """One selectable voice: the reference audio that conditions the model."""

    name: str
    # `None` for a backend that conditions on a name rather than on audio; see
    # `load_manifest`'s `reference_free`.
    primary: Path | None = None
    # An emotion reference separate from the speaker prompt, blended by a
    # per-voice weight. Optional: the default voice of a bundle has neither.
    emo_ref: Path | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def all_refs(self) -> tuple[Path, ...]:
        refs = [self.primary] if self.primary else []
        if self.emo_ref:
            refs.append(self.emo_ref)
        return tuple(refs)


@dataclass(frozen=True)
class ModelManifest:
    """A parsed `model.yaml`, with every path resolved against the bundle."""

    id: str
    backend: str
    bundle_dir: Path
    voices: dict[str, VoiceSpec]
    default_voice: str
    display_name: str = ""
    backend_config: dict[str, Any] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)

    def voice(self, name: str) -> VoiceSpec:
        try:
            return self.voices[name]
        except KeyError:
            raise ManifestError(
                f"{self.id} has no voice {name!r}; available: {sorted(self.voices)}"
            ) from None

    def can_retarget_to(self, other: ModelManifest) -> bool:
        """Whether a server holding this bundle can serve `other` by swapping weights.

        Every bundle of one engine shares its base weights (the 11 GB IndexTTS
        checkpoint set) and differs only in the fine-tuned files named here.
        Pointing the loaded engine at another bundle's files costs a disk read,
        not a reload, so a server swaps between any two bundles of its engine.
        A stage a bundle does not name is not left pointing at the last bundle's
        weights: `_restore_base` in `backends/indextts.py` puts the base file
        back, which is what lets a zero-shot bundle retarget to a fine-tuned one.

        Backend name alone is therefore an equivalence relation, so the caller
        can compare against whichever bundle it currently holds without
        tracking how it got there.
        """
        return self.backend == other.backend

    def weight_path(self, key: str) -> Path:
        """Resolve a `backend_config` entry that names a file in the bundle."""
        try:
            value = self.backend_config[key]
        except KeyError:
            raise ManifestError(f"{self.id}: backend_config has no {key!r}") from None
        return _bundle_path(self.bundle_dir, value, f"{self.id}: backend_config {key!r}")


def load_manifest(
    bundle_dir: Path | str,
    *,
    check_audio: bool = True,
    known_backends: frozenset[str] | None = None,
    reference_free: frozenset[str] = frozenset(),
) -> ModelManifest:
    """Parse and validate `<bundle_dir>/model.yaml`.

    `check_audio` opens every reference clip, so a file that exists but will not
    decode fails at startup rather than on the first request. Pass False only
    when validating schema alone.

    `reference_free` lists backends that condition on a voice name rather than on
    reference audio. For those, a voice omits `primary` and names the upstream
    voice as `upstream_voice` instead; for every other backend `primary` stays
    required.
    """
    bundle_dir = Path(bundle_dir)
    path = bundle_dir / "model.yaml"
    if not path.is_file():
        raise ManifestError(f"no model.yaml in {bundle_dir}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ManifestError(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError(f"{path}: expected a mapping at the top level")

    for key in ("id", "backend", "voices"):
        if not raw.get(key):
            raise ManifestError(f"{path}: missing required key {key!r}")

    backend = str(raw["backend"])
    if known_backends is not None and backend not in known_backends:
        raise ManifestError(
            f"{path}: unknown backend {backend!r}; available: {sorted(known_backends)}"
        )

    raw_voices = raw["voices"]
    if not isinstance(raw_voices, dict):
        raise ManifestError(f"{path}: 'voices' must be a mapping of name -> spec")

    voices = {
        name: _parse_voice(path, bundle_dir, name, spec, reference_free=backend in reference_free)
        for name, spec in raw_voices.items()
    }

    default_voice = str(raw.get("default_voice") or next(iter(voices)))
    if default_voice not in voices:
        raise ManifestError(
            f"{path}: default_voice {default_voice!r} is not one of {sorted(voices)}"
        )

    manifest = ModelManifest(
        id=str(raw["id"]),
        backend=backend,
        bundle_dir=bundle_dir,
        voices=voices,
        default_voice=default_voice,
        display_name=str(raw.get("display_name") or raw["id"]),
        backend_config=dict(raw.get("backend_config") or {}),
        defaults=dict(raw.get("defaults") or {}),
    )

    if check_audio:
        _check_readable_refs(manifest)
    return manifest


def _bundle_path(bundle_dir: Path, value: Any, label: str) -> Path:
    """A manifest path, joined to the bundle, having refused to escape it.

    The check is lexical, on the text as written: a path naming a parent of the
    bundle reads files the bundle does not own. A symlink inside the bundle stays
    allowed, since comparing resolved paths would refuse that layout outright.
    """
    given = Path(str(value))
    if given.is_absolute():
        raise ManifestError(f"{label}: {value!r} is an absolute path; name one inside the bundle")
    if ".." in given.parts:
        raise ManifestError(f"{label}: {value!r} climbs out of the bundle")
    return (bundle_dir / given).resolve()


def _parse_voice(
    path: Path, bundle_dir: Path, name: str, spec: Any, *, reference_free: bool = False
) -> VoiceSpec:
    if not isinstance(spec, dict):
        raise ManifestError(f"{path}: voice {name!r} must be a mapping")

    params = dict(spec.get("params") or {})
    raw_primary = spec.get("primary")
    if reference_free:
        upstream = spec.get(UPSTREAM_VOICE) or params.get(UPSTREAM_VOICE)
        if not upstream:
            raise ManifestError(f"{path}: voice {name!r} has no {UPSTREAM_VOICE!r}")
        params[UPSTREAM_VOICE] = str(upstream)
    elif not raw_primary:
        raise ManifestError(f"{path}: voice {name!r} has no 'primary'")

    primary = (
        _bundle_path(bundle_dir, raw_primary, f"{path}: voice {name!r} 'primary'")
        if raw_primary
        else None
    )
    raw_emo = spec.get("emo_ref")
    emo_ref = (
        _bundle_path(bundle_dir, raw_emo, f"{path}: voice {name!r} 'emo_ref'") if raw_emo else None
    )

    voice = VoiceSpec(
        name=name,
        primary=primary,
        emo_ref=emo_ref,
        params=params,
    )

    missing = [p for p in voice.all_refs if not p.is_file()]
    if missing:
        listed = "\n  ".join(str(p) for p in missing)
        raise ManifestError(f"{path}: voice {name!r} references missing files:\n  {listed}")
    return voice


def _check_readable_refs(manifest: ModelManifest) -> None:
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ManifestError(
            "check_audio=True needs soundfile installed to read reference audio"
        ) from exc

    problems = []
    for voice in manifest.voices.values():
        for ref in voice.all_refs:
            try:
                sf.info(str(ref))
            except Exception as exc:  # soundfile raises a range of exceptions
                problems.append(f"{voice.name}: {ref.name}: {exc}")
    if problems:
        raise ManifestError(f"{manifest.id}:\n  " + "\n  ".join(problems))
