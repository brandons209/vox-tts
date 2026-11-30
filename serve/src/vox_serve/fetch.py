"""`vox-serve fetch`: pull the IndexTTS base weights into the checkpoints dir.

The image carries no weights, so a fresh machine has to fill the mounted
checkpoints directory before the server can start. Doing it here rather than
at first load keeps an 11 GB download out of the healthcheck window, where it
would look like a hung container.

Heavy imports (`huggingface_hub`, `indextts`) are inside the functions:
importing this module must not need them.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from .settings import Settings

DEFAULT_REPO = "IndexTeam/IndexTTS-2.5"


def checkpoints_dir(settings: Settings, override: Path | str | None = None) -> Path:
    """Where the base weights go, matching what the backend resolves.

    `--checkpoints` wins, then `Settings.idx_checkpoints_dir`, the one rule the
    server hands its backends, so the two can never disagree.
    """
    if override:
        return Path(override)
    return settings.idx_checkpoints_dir


def disk_usage(directory: Path) -> tuple[int, int]:
    """Total bytes and file count under `directory`."""
    total, files = 0, 0
    for root, _, names in os.walk(directory):
        for name in names:
            path = Path(root) / name
            try:
                total += path.stat().st_size
            except OSError:
                continue
            files += 1
    return total, files


def human(bytes_: int) -> str:
    size = float(bytes_)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TiB"


def ensure_aux_models(directory: Path, idx_root: Path | str) -> bool:
    """Fetch the models the engine resolves into `<directory>/hf_cache`.

    w2v-bert-2.0, CAMPPlus and BigVGAN are separate repositories the engine
    downloads on demand. Asking the engine to do it is the point: it knows
    which repos and where, and it wants them under `hf_cache` next to the
    checkpoints, which is where `HF_HUB_CACHE` points once the CWD is the
    engine root.

    Returns False when the engine checkout is not importable, which is the
    normal case outside the image.
    """
    root = Path(idx_root).resolve()
    if not (root / "indextts").is_dir():
        return False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        mod = importlib.import_module("indextts.utils.model_download")
    except ImportError:
        return False

    # The engine sets HF_HUB_CACHE relative to the CWD, so the working
    # directory has to be the engine root while it runs.
    previous = Path.cwd()
    os.chdir(root)
    try:
        mod.ensure_models_available(str(directory))
    finally:
        os.chdir(previous)
    return True


def run(
    checkpoints: Path | str | None = None,
    repo: str = DEFAULT_REPO,
    revision: str | None = None,
    settings: Settings | None = None,
) -> int:
    """Download the base weights and the auxiliary models. Returns an exit code."""
    settings = settings or Settings()
    target = checkpoints_dir(settings, checkpoints)
    target.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return _failed("needs huggingface-hub; install vox-serve[indextts]")

    print(f"downloading {repo}" + (f" @ {revision}" if revision else "") + f" -> {target}")
    try:
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(target))
    except Exception as exc:  # noqa: BLE001 - reported, not re-raised
        return _failed(f"downloading {repo} failed: {exc}")

    try:
        fetched_aux = ensure_aux_models(target, settings.idx_root)
    except Exception as exc:  # noqa: BLE001 - reported, not re-raised
        return _failed(f"the engine could not fetch its auxiliary models: {exc}")
    if not fetched_aux:
        print(
            f"no IndexTTS checkout under {settings.idx_root}: the auxiliary models "
            "(w2v-bert-2.0, CAMPPlus, BigVGAN) will be fetched on first start instead"
        )

    total, files = disk_usage(target)
    print(f"{target}: {files} files, {human(total)}")
    return 0


def _failed(message: str) -> int:
    """One line on stderr, as the server's own startup errors are, and exit 1."""
    print("vox-serve fetch: " + " ".join(message.split()), file=sys.stderr)
    return 1
