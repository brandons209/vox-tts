"""Turn a speaker's JSONL clip manifest into the manifest.csv vox-idx-prep reads.

Reads a JSONL manifest (one JSON object per line, fields: id, file,
transcription, style, noise, source) of one speaker's voice clips, re-encodes
each to 24 kHz mono PCM-16 with loudness normalization, and writes a manifest.csv
using the same column names as vox_train.dataset_prep (MANIFEST_COLS) plus four
extra columns for style, noise, split, and source. `file` is resolved relative to
the manifest, so the pair travels as a directory.

The `speaker` column holds the speaker slug, taken from the required `--speaker`.

Pipeline:
  1. load mono, resample to 24 kHz, trim edge silence
  2. loudness normalize to -23 LUFS, true-peak ceiling -1 dBFS
  3. drop clips < 0.5 s after trimming
  4. drop clips whose style label appears <= 2 times across the full corpus
  5. write 24 kHz PCM-16 WAVs + manifest.csv

Step 4 is what makes a style column worth having: a label on one clip only gives
the emotion reference pairing nothing to pair with. A corpus carrying a single
style label skips it, because there the label is a placeholder, not a class.

Audio is written once. The `clean` corpus is a subset of `all`, so the two are
distinguished by manifest, not by duplicating the WAVs: `manifest_all.csv` lists
every clip, `manifest_clean.csv` only those with an empty `noise` field.
Both point into the same wavs/ tree.

Output goes under `--out-root`, defaulting to `data/prepared/<speaker>/`, so
preparing a second speaker cannot overwrite the first one's manifests.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from vox_train.dataset_prep import (
    MANIFEST_COLS,
    MIN_CLIP_S,
    ClipRecord,
    RunStats,
    _dbfs,
    _load_mono,
    _resample,
    _trim,
    is_relative_path,
    loudness_normalize,
)
from vox_train.paths import data_dir

# One manifest row read from a prepared manifest.csv, or one JSONL row from the
# intake. Values arrive as strings from csv/json and are cast at use.
Row = dict[str, Any]

TARGET_SR = 24_000
RARE_STYLE_THRESHOLD = 2
# docs/training.md, "How much audio": nothing under the minimum has been trained.
CLEAN_MIN_MINUTES = 30.0
CLEAN_RECOMMENDED_MINUTES = 45.0


@dataclass
class PreparedRecord:
    """Wrapper around ClipRecord with the four extra manifest columns."""

    clip: ClipRecord
    style: str = ""
    noise: str = ""
    split: str = ""
    source: str = ""


def load_manifest(path: Path) -> list[Row]:
    """Load the JSONL manifest, one JSON object per line.

    `id` and `file` are indexed directly everywhere below, so a row without one
    is reported here, where the line number still means something, rather than
    as a bare KeyError several rows later.
    """
    rows: list[Row] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for column in ("id", "file"):
                if column not in row:
                    raise ManifestRowError(path, lineno, column)
            rows.append(row)
    return rows


class ManifestRowError(ValueError):
    """A manifest row that cannot be processed, named by line and column."""

    def __init__(self, path: Path, lineno: int, column: str) -> None:
        super().__init__(f"{path} line {lineno} has no {column!r}")
        self.path = path
        self.lineno = lineno
        self.column = column


def compute_rare_styles(rows: list[Row], threshold: int) -> set[str]:
    """Return style labels whose total count across the corpus is <= threshold."""
    counts = Counter(row.get("style", "") for row in rows)
    return {s for s, c in counts.items() if c <= threshold}


def process_clip(
    row: Row,
    manifest_dir: Path,
    wav_dir: Path,
    rare_styles: set[str],
    val_ids: set[str],
    stats: RunStats,
    speaker: str,
) -> PreparedRecord:
    """Process a single voice clip: load, resample, trim, normalize, write."""
    clip_id = row["id"]
    src = manifest_dir / row["file"]
    style = row.get("style", "")
    noise = row.get("noise", "")
    source = row.get("source", "")
    transcript = row.get("transcription", "")
    split = "val" if clip_id in val_ids else "train"

    def drop(reason: str, duration: float = 0.0) -> PreparedRecord:
        rec = ClipRecord(
            speaker,
            str(src),
            "",
            duration,
            0.0,
            0.0,
            transcript=transcript,
            transcript_source="dataset",
            kept=False,
            drop_reason=reason,
        )
        stats.records.append(rec)
        return PreparedRecord(rec, style, noise, split, source)

    # Checked before any I/O, and before the rare-style test, so a row that
    # reaches outside the corpus never has its audio read at all.
    if not is_relative_path(row["file"]):
        return drop("outside_input_dir")

    # Check for rare style first (avoids I/O for clips we will drop)
    if style in rare_styles:
        return drop("rare_style")

    if not src.exists():
        return drop("missing_source")

    try:
        y, sr = _load_mono(src)
    except Exception as e:
        return drop(f"load_error: {e}")

    y = _resample(y, sr, TARGET_SR)
    y = _trim(y)

    dur = len(y) / TARGET_SR
    if dur < MIN_CLIP_S:
        return drop("too_short", dur)

    y = loudness_normalize(y, TARGET_SR)

    out_path = wav_dir / f"{clip_id}.wav"
    sf.write(str(out_path), y, TARGET_SR, subtype="PCM_16")

    rec = ClipRecord(
        speaker=speaker,
        src_path=str(src),
        out_path=str(out_path),
        duration_s=dur,
        rms_dbfs=_dbfs(y, "rms"),
        peak_dbfs=_dbfs(y, "peak"),
        transcript=transcript,
        transcript_source="dataset",
    )
    stats.records.append(rec)
    return PreparedRecord(rec, style, noise, split, source)


def write_manifest(records: list[PreparedRecord], path: Path) -> Path:
    """Write the manifest CSV with MANIFEST_COLS plus extra columns."""
    all_cols = MANIFEST_COLS + ["style", "noise", "split", "source"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(all_cols)
        for r in records:
            w.writerow(
                [
                    r.clip.speaker,
                    r.clip.src_path,
                    r.clip.out_path,
                    f"{r.clip.duration_s:.3f}",
                    f"{r.clip.rms_dbfs:.2f}",
                    f"{r.clip.peak_dbfs:.2f}",
                    r.clip.transcript,
                    r.clip.transcript_source,
                    int(r.clip.kept),
                    r.clip.drop_reason,
                    r.style,
                    r.noise,
                    r.split,
                    r.source,
                ]
            )
    return path


def minutes_warning(clean_min: float, all_min: float) -> str | None:
    """What to say when the clean tier is short, or None when it is not."""
    if clean_min >= CLEAN_RECOMMENDED_MINUTES:
        return None
    noisy_min = all_min - clean_min
    if clean_min < CLEAN_MIN_MINUTES:
        msg = (
            f"clean keeps {clean_min:.1f} min, under the {CLEAN_MIN_MINUTES:.0f}-minute "
            "minimum; training on less is untested"
        )
    else:
        msg = (
            f"clean keeps {clean_min:.1f} min, under the recommended "
            f"{CLEAN_RECOMMENDED_MINUTES:.0f}"
        )
    if noisy_min > 0:
        msg += f"; manifest_all.csv adds {noisy_min:.1f} min of noisy clips"
    return msg


def print_summary(variant: str, records: list[PreparedRecord]) -> None:
    """Print a per-variant summary."""
    kept = [r for r in records if r.clip.kept]
    dropped = [r for r in records if not r.clip.kept]
    total_min = sum(r.clip.duration_s for r in kept) / 60.0
    train = [r for r in kept if r.split == "train"]
    val = [r for r in kept if r.split == "val"]

    drop_reasons: dict[str, int] = {}
    for r in dropped:
        reason = r.clip.drop_reason or "unknown"
        drop_reasons[reason] = drop_reasons.get(reason, 0) + 1

    print(f"\n[{variant}] kept:    {len(kept):4d} clips  {total_min:6.2f} min")
    print(f"[{variant}] dropped: {len(dropped):4d}")
    for reason, count in sorted(drop_reasons.items()):
        print(f"[{variant}]   {reason}: {count}")
    print(f"[{variant}] train:   {len(train):4d}  val: {len(val):4d}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--manifest",
        required=True,
        help="JSONL manifest; clip paths in it are relative to its directory",
    )
    ap.add_argument(
        "--speaker",
        required=True,
        help="Speaker slug; it names the output default and the manifest's speaker column",
    )
    ap.add_argument(
        "--out-root",
        default=None,
        help="Output root directory (default: data/prepared/<speaker>)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N clips (0 = all, for smoke tests)",
    )
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    speaker = args.speaker
    # Per speaker: the two manifests are named by variant, not by speaker, so a
    # shared root would let the next speaker overwrite them.
    out_root = Path(args.out_root) if args.out_root else data_dir() / "prepared" / speaker
    manifest_dir = manifest_path.parent

    if not manifest_path.exists():
        print(f"ERROR: manifest {manifest_path} not found.", file=sys.stderr)
        return 2

    try:
        rows = load_manifest(manifest_path)
    except ManifestRowError as exc:
        print(f"ERROR: {exc}.", file=sys.stderr)
        return 2
    if not rows:
        print(f"ERROR: manifest {manifest_path} holds no clips.", file=sys.stderr)
        return 2

    # Compute rare styles over the whole set (before clean/all split, and before
    # --limit). A corpus with one style label carries that label as a
    # placeholder, not a class, so the filter is skipped: applying it drops every
    # clip in a corpus that is smaller than the threshold, which is the shape a
    # bring-your-own-audio single-style intake produces. Counting the limited
    # rows instead would call a class rare because a smoke test stopped early.
    styles = {row.get("style", "") for row in rows}
    rare_styles: set[str] = set()
    if len(styles) > 1:
        rare_styles = compute_rare_styles(rows, RARE_STYLE_THRESHOLD)
        print(f"[prep] rare styles (count <= {RARE_STYLE_THRESHOLD}): {len(rare_styles)} classes")
    else:
        print(f"[prep] single style {styles.pop()!r}: rare-style filter not applied")

    if args.limit > 0:
        rows = rows[: args.limit]

    # Validation split: seeded 5% per clip id
    rng = random.Random(1337)
    val_ids: set[str] = set()
    for row in rows:
        if rng.random() < 0.05:
            val_ids.add(row["id"])

    wav_dir = out_root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[prep] processing {len(rows)} clips -> {wav_dir}", flush=True)

    stats = RunStats()
    records: list[PreparedRecord] = []
    for i, row in enumerate(rows, 1):
        records.append(
            process_clip(row, manifest_dir, wav_dir, rare_styles, val_ids, stats, speaker)
        )
        if i % 250 == 0:
            print(f"  {i}/{len(rows)}", flush=True)

    minutes: dict[str, float] = {}
    for variant, subset in (
        ("all", records),
        ("clean", [r for r in records if r.noise == ""]),
    ):
        path = write_manifest(subset, out_root / f"manifest_{variant}.csv")
        print(f"\n[{variant}] manifest: {path}")
        minutes[variant] = sum(r.clip.duration_s for r in subset if r.clip.kept) / 60.0
        print_summary(variant, subset)
    warning = minutes_warning(minutes["clean"], minutes["all"])
    if warning:
        print(f"\n[warn] {warning}")

    # Header-only manifests are the shape a downstream run cannot diagnose: the
    # feature extractor reads zero rows and the trainer fails several steps later
    # with nothing pointing back here. Every clip dropping out is a real outcome
    # when a small corpus has no style appearing more than RARE_STYLE_THRESHOLD
    # times, or when the source wavs are missing.
    if not any(r.clip.kept for r in records):
        print(
            f"\nERROR: every clip for {speaker!r} was dropped; "
            f"{out_root} holds header-only manifests.",
            file=sys.stderr,
        )
        return 1

    print(f"\nNext: vox-idx-prep --manifest {out_root / 'manifest_clean.csv'} --out-dir <feats>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
