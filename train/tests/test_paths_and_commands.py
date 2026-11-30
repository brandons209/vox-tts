"""Environment-driven path resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from vox_train import paths


def test_the_environment_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VOX_DATA_DIR", str(tmp_path))
    assert paths.data_dir() == tmp_path.resolve()


def test_the_default_sits_under_the_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The repo-root walk has to land somewhere sane, not a path that cannot exist.

    A wheel install has no source tree above site-packages to walk up to, so it
    must not raise.
    """
    monkeypatch.delenv("VOX_DATA_DIR", raising=False)
    assert paths.data_dir().is_absolute()
    assert paths.data_dir().name == "data"


def test_the_engine_root_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    """No default checkout location: a wrong guess fails later, less clearly."""
    for var in ("VOX_IDX_ROOT", "VOX_IDX_PYTHON", "VOX_IDX_CHECKPOINTS"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(SystemExit) as exc:
        paths.indextts_root()
    message = str(exc.value)
    assert "VOX_IDX_ROOT" in message
    assert "index-tts" in message


def test_the_engine_python_and_checkpoints_derive_from_the_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting one variable is enough on a standard checkout."""
    monkeypatch.setenv("VOX_IDX_ROOT", "/opt/index-tts")
    monkeypatch.delenv("VOX_IDX_PYTHON", raising=False)
    monkeypatch.delenv("VOX_IDX_CHECKPOINTS", raising=False)
    assert paths.indextts_python() == Path("/opt/index-tts/.venv/bin/python")
    assert paths.indextts_checkpoints() == Path("/opt/index-tts/checkpoints")
