"""Corpus rows for IndexTTS fine-tuning: loading, reference pairing, joining.

Everything here is pure: csv, random and arithmetic. The GPU half lives in
`vox_train.idx.*`, which cannot run without torch and the engine checkout, so
keeping this separate is what makes any of it testable.

Reference pairing is resolved here rather than at training time so a run is
reproducible from its manifest alone.
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# One corpus row. Heterogeneous by construction: `wav` is a Path (a list of them
# for a joined row), `duration_s` a float, the rest strings.
Row = dict[str, Any]

# The window a clip has to fall in to be worth conditioning on. The corpus is
# loudness-normalised, so duration is the only thing that discriminates a good
# emotion reference; longer clips give the emotion encoder more prosody to read.
MIN_S = 2.0
MAX_S = 8.0

_ID_NUMBER = re.compile(r"_(\d+)$")


def clip_number(clip_id: str) -> int:
    """The numeric suffix of `myvoice_00004`."""
    match = _ID_NUMBER.search(clip_id)
    if match is None:
        raise ValueError(f"clip id {clip_id!r} does not end in _<number>")
    return int(match.group(1))


def load_manifest(path: Path, wav_dir: Path) -> list[Row]:
    """Kept rows, with `out_path` remapped onto this machine's corpus copy.

    The manifest records absolute paths from the machine that built it, so only
    the basename survives the trip.
    """
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["kept"] == "1"]
    out = []
    for r in rows:
        wav = wav_dir / Path(r["out_path"]).name
        out.append(
            {
                "id": wav.stem,
                "wav": wav,
                "transcript": r["transcript"],
                "style": r["style"],
                "split": r["split"],
                "source": r["source"],
                "duration_s": float(r["duration_s"]),
            }
        )
    # Ids key the reference picks and every feature file, so a duplicate would
    # not raise: it would quietly train on one clip's audio under another's
    # transcript, and drop a row from the corpus without changing any count that
    # gets printed. Two sources holding the same basename is all it takes.
    seen = Counter(row["id"] for row in out)
    duplicates = sorted(clip_id for clip_id, n in seen.items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate clip ids in {path}: {duplicates[:5]}")
    return out


def pick_references(rows: list[Row], seed: int) -> dict[str, dict[str, Any]]:
    """Per clip: an emotion reference and a speaker reference, both seeded.

    The emotion reference is a different clip carrying the same style label,
    which is what makes the corpus's style column worth anything. The speaker
    reference is any other clip; with a single speaker the CAMPPlus vector is
    near-constant, and drawing it from elsewhere keeps the target's own
    embedding out of the conditioning.

    Reproducible from the manifest **in the order the manifest lists it**, which
    is what `load_manifest` preserves. It is not order-invariant: a row whose
    style has no other member skips its emotion draw, so reordering the rows or
    changing which ones fall back shifts every later draw. Re-seeding on the
    clip id instead would fix that, and would also change every pair the shipped
    checkpoints were trained on, so it is deliberately left alone.
    """
    rng = random.Random(seed)
    by_style: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if MIN_S <= r["duration_s"] <= MAX_S:
            by_style[r["style"]].append(r["id"])
    all_ids = [r["id"] for r in rows]

    picks = {}
    for r in rows:
        pool = [i for i in by_style.get(r["style"], []) if i != r["id"]]
        fallback = not pool
        emo_ref = r["id"] if fallback else rng.choice(pool)

        spk_pool = [i for i in all_ids if i != r["id"]]
        spk_ref = rng.choice(spk_pool) if spk_pool else r["id"]

        picks[r["id"]] = {
            "emo_ref_id": emo_ref,
            "emo_ref_fallback": fallback,
            "spk_ref_id": spk_ref,
        }
    return picks


def contiguous_runs(rows: list[Row]) -> list[list[Row]]:
    """Group rows into stretches of consecutive clips from one episode.

    Clip ids are assigned globally in order and run contiguously across the raw
    manifest, so an exact `+1` step between two kept clips also proves nothing
    was dropped between them. Requiring the same `source` rejects the one
    episode whose ids are not a single block.
    """
    ordered = sorted(rows, key=lambda r: clip_number(r["id"]))
    runs: list[list[Row]] = []
    current: list[Row] = []
    for row in ordered:
        joins = (
            current
            and clip_number(row["id"]) == clip_number(current[-1]["id"]) + 1
            and row["source"] == current[-1]["source"]
        )
        if joins:
            current.append(row)
            continue
        if current:
            runs.append(current)
        current = [row]
    if current:
        runs.append(current)
    return runs


def join_windows(rows: list[Row], widths: tuple[int, ...]) -> list[list[Row]]:
    """Non-overlapping windows of consecutive clips, one pass per width.

    Widths reuse the same audio at different granularities on purpose: the point
    is a length curriculum, not more data. A window spanning both splits is
    dropped, because assigning it to either one leaks.
    """
    windows = []
    for run in contiguous_runs(rows):
        for width in widths:
            if width < 2:
                raise ValueError(f"join width {width} is not a join")
            for start in range(0, len(run) - width + 1, width):
                window = run[start : start + width]
                if len({r["split"] for r in window}) == 1:
                    windows.append(window)
    return windows


def joined_row(window: list[Row], gap_s: float) -> Row:
    """Collapse a window of clips into one synthetic training row.

    The transcript is re-tokenised downstream rather than having its token ids
    concatenated: the `<|en|>` prefix belongs at the front once.
    """
    first = window[0]
    return {
        "id": f"join{len(window)}__{first['id']}",
        "wav": [r["wav"] for r in window],
        "transcript": " ".join(r["transcript"].strip() for r in window),
        "style": first["style"],
        "split": first["split"],
        "source": first["source"],
        "duration_s": sum(r["duration_s"] for r in window) + gap_s * (len(window) - 1),
    }
