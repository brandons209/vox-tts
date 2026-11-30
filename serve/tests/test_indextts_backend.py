"""The bundle-facing bits of the IndexTTS backend, without torch or a GPU.

Constructing the backend touches nothing heavy, so the language tag rules are
checkable here even though no synthesis is.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vox_serve.backends.base import BackendError
from vox_serve.backends.indextts import IndexTTSBackend
from vox_serve.manifest import load_manifest

from .conftest import build_bundle


def backend(tmp_path: Path, defaults: object) -> IndexTTSBackend:
    bundle = build_bundle(tmp_path / "models", "m", voices={"alpha": 5.0})
    manifest = load_manifest(bundle, check_audio=False)
    object.__setattr__(manifest, "defaults", defaults)
    return IndexTTSBackend(manifest, idx_root=tmp_path / "engine")


def test_the_declared_language_wins(tmp_path: Path) -> None:
    assert backend(tmp_path, {"lang": "ja"})._lang() == "JA"


def test_a_missing_or_blank_language_falls_back_to_english(tmp_path: Path) -> None:
    assert backend(tmp_path, {})._lang() == "EN"
    assert backend(tmp_path, {"lang": "   "})._lang() == "EN"


def test_a_non_string_language_is_refused(tmp_path: Path) -> None:
    """A `lang: [en]` in a manifest would otherwise reach the engine as a list."""
    with pytest.raises(BackendError, match="must be a string"):
        backend(tmp_path, {"lang": ["en"]})._lang()
