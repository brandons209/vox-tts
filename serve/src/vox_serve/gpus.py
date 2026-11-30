"""One rule for turning a GPU number into what a child process is told to see.

A GPU number counts within the parent's `CUDA_VISIBLE_DEVICES` when that is set,
the way torch counts it, and within the driver's own list when it is not. The
server's worker pool and the training launchers both resolve through here so the
two cannot drift apart.

Stdlib only: `vox-train` imports this and its import path is guarded by
`tests/test_static.py`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# CUDA's default ordering is fastest-first, which need not match nvidia-smi on a
# machine with mixed cards, so pin PCI order. A parent that set the ordering
# itself counts its GPU list its own way, and overriding that would move the card
# a GPU number resolved to.
CUDA_DEVICE_ORDER = "PCI_BUS_ID"
# One `nvidiaN` node per GPU this process may open. In a container the toolkit
# creates nodes only for the cards it was given, while /proc/driver/nvidia/gpus
# still lists every card on the host.
DEVICE_DIR = Path("/dev")
_GPU_NODE = re.compile(r"nvidia\d+")


def driver_gpu_count() -> int | None:
    """GPUs this process can open, or None when there are no device nodes to
    count (no driver, or nodes not created yet)."""
    try:
        count = sum(1 for p in DEVICE_DIR.iterdir() if _GPU_NODE.fullmatch(p.name))
    except OSError:
        return None
    return count or None


def visible_device(index: str, what: str) -> str:
    """The `CUDA_VISIBLE_DEVICES` entry GPU number `index` names.

    `what` is how the caller named the request, so the refusal says who asked:
    "VOX_WORKERS worker 0" or "--gpu 2". A blank entry means no GPU, so a caller
    that asked for one cannot be given it.
    """
    if not index.isascii() or not index.isdigit():
        raise ValueError(f"{what} needs GPU {index!r}, which is not a non-negative integer")
    gpu = int(index)

    parent = os.environ.get("CUDA_VISIBLE_DEVICES")
    if parent is not None:
        entries = [entry.strip() for entry in parent.split(",")]
        if not any(entries):
            raise ValueError(
                f"{what} needs GPU {index}, but CUDA_VISIBLE_DEVICES is empty (no GPU visible)"
            )
        if gpu >= len(entries):
            raise ValueError(
                f"{what} needs GPU {index}, which is out of range: the parent's "
                f"CUDA_VISIBLE_DEVICES={parent!r} lists only {len(entries)}"
            )
        visible = entries[gpu]
        if not visible:
            raise ValueError(
                f"{what} needs GPU {index}, but entry {gpu} of the parent's "
                f"CUDA_VISIBLE_DEVICES={parent!r} is blank"
            )
        return visible

    count = driver_gpu_count()
    if count is not None and gpu >= count:
        raise ValueError(
            f"{what} needs GPU {index}, but the NVIDIA driver shows {count} GPU(s) here"
        )
    return index


def child_env(visible: str) -> dict[str, str]:
    """The CUDA variables for a child that is to see exactly `visible`."""
    env = {"CUDA_VISIBLE_DEVICES": visible}
    if "CUDA_DEVICE_ORDER" not in os.environ:
        env["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER
    return env
