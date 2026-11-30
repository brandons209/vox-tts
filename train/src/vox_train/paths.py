"""Environment-driven paths.

Every function reads an environment variable and falls back to a default
derived from it. CLI flags in the individual modules override these values, so
the env vars act as project-level defaults rather than hard requirements.

The engine checkout is the one thing that cannot be guessed: it is a third-party
clone plus 11 GB of downloaded weights, so it has no sensible location on a
stranger's machine and an unset variable is an error, not a default.
"""

from __future__ import annotations

import os
from pathlib import Path

# The engine checkout this pipeline is written against, and where to get it.
ENGINE_PIN = "4f8792f"
ENGINE_URL = "https://github.com/index-tts/index-tts"


def _find_repo_root() -> Path:
    """Walk up from this module to a directory laid out like this repository.

    A source checkout has `train/` and `models/` beside each other; a wheel
    install has neither anywhere near site-packages, so it falls through to the
    working directory, which is where a user's data/ and models/ live.
    """
    current = Path(__file__).resolve().parent.parent.parent  # train/
    for _ in range(20):
        if (current / "models").is_dir() and (current / "train").is_dir():
            return current
        parent = current.parent
        if parent == current:
            break
        current = parent
    return Path.cwd()


_REPO_ROOT: Path | None = None


def _repo_root() -> Path:
    global _REPO_ROOT
    if _REPO_ROOT is None:
        _REPO_ROOT = _find_repo_root()
    return _REPO_ROOT


def indextts_root() -> Path:
    """IndexTTS-2.5 checkout root, from VOX_IDX_ROOT.

    Raises rather than guessing a location, because every consumer of this
    value runs the engine's interpreter against it and a wrong guess fails
    later with a message that does not name the variable.
    """
    env = os.environ.get("VOX_IDX_ROOT")
    if env:
        return Path(env).resolve()
    raise SystemExit(
        "VOX_IDX_ROOT is not set. Point it at an IndexTTS-2.5 checkout, e.g.\n"
        f"  git clone {ENGINE_URL} ~/engines/index-tts && cd ~/engines/index-tts\n"
        f"  git checkout {ENGINE_PIN}\n"
        "and set VOX_IDX_PYTHON to that checkout's venv interpreter if it is not\n"
        "<VOX_IDX_ROOT>/.venv/bin/python."
    )


def indextts_python() -> Path:
    """Interpreter the IndexTTS trainers run under.

    They import torch and the engine package, neither of which `vox-train`
    depends on, so the launchers subprocess this rather than running in-process.
    """
    env = os.environ.get("VOX_IDX_PYTHON")
    if env:
        return Path(env).resolve()
    return indextts_root() / ".venv/bin/python"


def indextts_checkpoints() -> Path:
    """The base weights the engine loads, from VOX_IDX_CHECKPOINTS."""
    env = os.environ.get("VOX_IDX_CHECKPOINTS")
    if env:
        return Path(env).resolve()
    return indextts_root() / "checkpoints"


def data_dir() -> Path:
    """Root data directory (raw datasets, cleaned datasets, etc.)."""
    env = os.environ.get("VOX_DATA_DIR")
    if env:
        return Path(env).resolve()
    return _repo_root() / "data"
