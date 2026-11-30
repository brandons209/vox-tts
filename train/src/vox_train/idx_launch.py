"""Running the IndexTTS-side modules under the engine's own interpreter.

`vox-train` depends on numpy, soundfile and PyYAML, not on torch or the engine
checkout. The feature extractor, the two trainers and the renderer need all
three, so the CLIs here build an argv and an environment and hand them to the
engine's own interpreter rather than importing anything heavy in process. That
keeps `make test` runnable on a machine with no CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import vox_serve
import vox_train
from vox_serve.gpus import child_env, visible_device
from vox_train import paths


def package_links() -> Path:
    """A directory holding only `vox_train` and `vox_serve`, for the engine's
    PYTHONPATH.

    Installed normally, both packages sit in this venv's site-packages, and
    putting that on the engine interpreter's path hands it this venv's numpy too,
    built for another Python. Links to the two packages give the engine-side
    modules what they import and nothing else. The directory is keyed by the
    package locations, so two checkouts never share one.
    """
    targets = {
        "vox_train": Path(vox_train.__file__).resolve().parent,
        "vox_serve": Path(vox_serve.__file__).resolve().parent,
    }
    key = hashlib.sha1("\0".join(str(t) for t in targets.values()).encode()).hexdigest()[:12]
    links = Path(tempfile.gettempdir()) / f"vox-train-{os.getuid()}-{key}"
    links.mkdir(parents=True, exist_ok=True)
    for name, target in targets.items():
        link = links / name
        if link.is_symlink() and link.resolve() == target:
            continue
        # Replaced atomically: both stages of `all` can start here at once.
        staging = links / f".{name}.{os.getpid()}"
        staging.unlink(missing_ok=True)
        staging.symlink_to(target, target_is_directory=True)
        os.replace(staging, link)
    return links


# Options naming a file or directory. The engine side runs from the engine root
# (see `run`), so a path the caller gave relative to its own working directory
# has to be made absolute before it crosses over.
PATH_OPTIONS = frozenset(
    {
        "manifest",
        "wav_dir",
        "out_dir",
        "model_dir",
        "feats",
        "ref",
        "gpt_ckpt",
        "s2mel_ckpt",
        "emo_map",
        "emo_audio",
    }
)


def build_command(module: str, options: dict[str, object]) -> list[str]:
    """`python -m <module>` plus `--key value` for everything set.

    A True value becomes a bare flag; None and False are dropped, so callers can
    forward an argparse namespace without special-casing unset options.
    """
    cmd = [str(paths.indextts_python()), "-m", module]
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            cmd.append(flag)
        elif isinstance(value, (list, tuple)):
            cmd.append(flag)
            cmd.extend(str(v) for v in value)
        elif key in PATH_OPTIONS:
            cmd.extend([flag, os.path.abspath(str(value))])
        else:
            cmd.extend([flag, str(value)])
    return cmd


def visible_gpu(gpu_index: str) -> str:
    """The `CUDA_VISIBLE_DEVICES` entry a `--gpu N` asks for.

    Resolved by the same rule the server's worker pool uses. A refusal is a
    bad command line, so it exits rather than raising a traceback.
    """
    if not gpu_index:  # a stage that wants no GPU at all
        return ""
    try:
        return visible_device(gpu_index, f"--gpu {gpu_index}")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def build_env(gpu_index: str) -> dict[str, str]:
    """Environment for the engine-side modules."""
    env = os.environ.copy()
    roots = [str(package_links()), str(paths.indextts_root())]
    env["PYTHONPATH"] = ":".join([*roots, env.get("PYTHONPATH", "")]).rstrip(":")
    env.update(child_env(visible_gpu(gpu_index)))
    return env


def add_model_dir(ap: argparse.ArgumentParser) -> None:
    """The `--model-dir` flag the engine-side launchers all take."""
    ap.add_argument(
        "--model-dir",
        default=None,
        help="engine checkpoints dir (default: the engine root's checkpoints)",
    )


def model_dir(args: argparse.Namespace) -> str:
    """The engine checkpoints dir an `--model-dir` flag asked for, or the default."""
    return str(args.model_dir or paths.indextts_checkpoints())


def run(cmd: list[str], env: dict[str, str]) -> None:  # pragma: no cover - subprocess
    """Execute in the engine root.

    The working directory is load-bearing: `infer_v2_5` sets `HF_HUB_CACHE`
    relative to the CWD at import time, so importing it from elsewhere
    re-downloads w2v-bert.
    """
    print(f"\n[run] {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=str(paths.indextts_root()), env=env)
    if result.returncode != 0:
        raise SystemExit(f"[run] failed (exit {result.returncode})")
