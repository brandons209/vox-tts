"""Shortlist candidate speaker- and emotion-reference clips for a voice bundle.

IndexTTS-2.5 takes an `emo_audio_prompt` separate from the speaker prompt, so the
corpus style labels give us a nearly free per-line emotion reference. This exports
a handful of candidates per style plus the top 3 clips of the speaker style for
the bundle's primary speaker reference; the picks go in `chosen/`.

Ranked by duration, not level. The corpus was loudness-normalised to -23 LUFS, so
every style sits at roughly -24 dBFS and RMS does not discriminate emotion at all:
a shouting label is in fact quieter than a neutral one. Longer clips just give
the emotion encoder more prosody to read.

The styles come from the manifest, most frequent first, so a corpus is shortlisted
on the labels it actually carries. A speaker does not necessarily have every
style; a style whose in-window pool has fewer than MIN_POOL members is skipped
entirely: a bundle must not advertise a voice backed by a bad reference.

Pools are counted in *distinct lines*, not clips. A corpus holds alternate takes
of the same line, so counting clips inflates the pool past MIN_POOL and defeats
that guard, and it makes an audition present the same line twice.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from vox_train.paths import data_dir

# One manifest row read from a prepared manifest.csv, or one JSONL row from the
# intake. Values arrive as strings from csv/json and are cast at use.
Row = dict[str, Any]

# The style the primary speaker reference is drawn from, and the label a corpus
# without a style column gets (see dataset_prep.DEFAULT_STYLE).
SPEAKER_STYLE = "Neutral"

MIN_S, MAX_S = 2.0, 8.0
# The primary reference is kept inside this window so bundles stay portable
# across engines.
SPEAKER_MIN_S, SPEAKER_MAX_S = 3.0, 10.0
SPEAKER_TOP_N = 3
MIN_POOL = 3
TARGET_DBFS = -24.0
SLUG_LEN = 34
# Above this, two transcripts are the same line. Alternate takes of one line are
# common in a corpus, and some differ only by a leading filler word.
NEAR_DUPLICATE_RATIO = 0.8


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:SLUG_LEN].rstrip("-")


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).split()


def dedupe_transcripts(rows: list[Row], ratio: float = NEAR_DUPLICATE_RATIO) -> list[Row]:
    """Drop rows whose transcript nearly repeats one already kept.

    Counting alternate takes of one line separately inflates the pool past
    MIN_POOL, which is the only guard against advertising a voice backed by a
    bad reference, and it makes an audition present the same line twice. A thin
    pool of five clips over three distinct lines becomes three, not five.

    Compared as word sequences, not characters. Character-level similarity is
    unusable on short lines: "text 0" and "text 1" share five of six characters
    and score 0.83, above any threshold that still catches a real repeat. The
    same pair scores 0.5 by word, while a take differing only by a leading "oh"
    scores 0.90.

    Order matters: callers pass rows longest-first, so the survivor of a group
    is the longest take.
    """
    kept: list[Row] = []
    seen: list[list[str]] = []
    for row in rows:
        text = words(row["transcript"])
        if any(difflib.SequenceMatcher(None, text, s).ratio() >= ratio for s in seen):
            continue
        kept.append(row)
        seen.append(text)
    return kept


def in_window(rows: list[Row], style: str, min_s: float, max_s: float) -> list[Row]:
    """In-window clips for one class, longest first, near-duplicates dropped."""
    pool = [r for r in rows if r["style"] == style and min_s <= float(r["duration_s"]) <= max_s]
    # Clip id as the final key so equal durations and RMS still order deterministically.
    pool.sort(
        key=lambda r: (
            -float(r["duration_s"]),
            abs(float(r["rms_dbfs"]) - TARGET_DBFS),
            Path(r["out_path"]).stem,
        )
    )
    return dedupe_transcripts(pool)


def audition_name(style: str, duration: float, clip_id: str, transcript: str) -> str:
    # The label is slugged like the transcript because both become part of a
    # filename: a corpus style of "happy/excited" would otherwise ask for a
    # directory that is never created.
    return f"{slug(style)}__{duration:04.1f}s__{clip_id}__{slug(transcript)}.wav"


def load_rows(manifest: Path) -> list[Row]:
    with manifest.open(newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["kept"] == "1"]


def default_styles(rows: list[Row]) -> list[str]:
    """Styles the corpus carries, most frequent first.

    Derived from the manifest rather than a fixed list so a corpus is shortlisted
    on the labels it actually has. The export loop skips any whose in-window
    distinct-line pool is under MIN_POOL, and printing that skip is the point:
    it is how you learn what the corpus does and does not support.
    """
    return [style for style, _ in Counter(r["style"] for r in rows).most_common()]


def speaker_style(rows: list[Row]) -> str:
    """Which style the primary speaker reference is drawn from.

    The named speaker style when the corpus has it; otherwise its most frequent
    style, so a corpus that labels its clips some other way still gets a speaker
    reference instead of failing on a label it never used.
    """
    if any(r["style"] == SPEAKER_STYLE for r in rows):
        return SPEAKER_STYLE
    return str(Counter(r["style"] for r in rows).most_common(1)[0][0])


def export_pool(
    rows: list[Row],
    style: str,
    min_s: float,
    max_s: float,
    dest: Path,
    kind: str,
    limit: int,
) -> tuple[list[Row], int]:
    """Copy the longest in-window clips for one class into `dest`, index them."""
    pool = in_window(rows, style, min_s, max_s)
    picked = pool[:limit]

    exported: list[Row] = []
    for row in picked:
        src = Path(row["out_path"])
        clip_id = src.stem
        name = audition_name(style, float(row["duration_s"]), clip_id, row["transcript"])
        if not src.is_file():
            print(f"  [skip] {clip_id}: {src} missing", file=sys.stderr)
            continue
        shutil.copy2(src, dest / name)
        exported.append(
            {
                "kind": kind,
                "audition_name": name,
                "id": clip_id,
                "style": style,
                "duration_s": row["duration_s"],
                "rms_dbfs": row["rms_dbfs"],
                "transcript": row["transcript"],
            }
        )
    return exported, len(pool)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        required=True,
        help="prepared manifest_clean.csv (speaker derived from its parent dir)",
    )
    ap.add_argument(
        "--speaker",
        default=None,
        help="Speaker slug (default: the manifest path's parent directory name)",
    )
    ap.add_argument(
        "--out-dir", default=None, help="Output root (default: data/out/<speaker>-refs)"
    )
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument(
        "--styles",
        nargs="+",
        default=None,
        help="styles to shortlist (default: the ones in the manifest, most frequent first)",
    )
    args = ap.parse_args()

    manifest = Path(args.manifest)
    if not manifest.is_file():
        print(f"ERROR: manifest {manifest} not found", file=sys.stderr)
        return 2

    speaker = args.speaker or manifest.parent.name
    out_dir = Path(args.out_dir) if args.out_dir else data_dir() / "out" / f"{speaker}-refs"
    rows = load_rows(manifest)
    if not rows:
        print(f"ERROR: {manifest} has no kept rows.", file=sys.stderr)
        return 2

    cand_dir = out_dir / "candidates"
    spk_dir = out_dir / "speaker_candidates"
    for d in (cand_dir, spk_dir):
        d.mkdir(parents=True, exist_ok=True)

    exported: list[Row] = []
    summary: list[tuple[str, int, int, bool]] = []

    # Primary speaker reference: top clips of the speaker style in the speaker window.
    spk_style = speaker_style(rows)
    spk_exported, spk_pool = export_pool(
        rows, spk_style, SPEAKER_MIN_S, SPEAKER_MAX_S, spk_dir, "speaker", SPEAKER_TOP_N
    )
    if spk_pool < SPEAKER_TOP_N:
        print(
            f"[warn] only {spk_pool} distinct {spk_style} lines in the "
            f"{SPEAKER_MIN_S}-{SPEAKER_MAX_S} s window; exporting what there is"
        )
    exported.extend(spk_exported)
    summary.append((f"speaker ({spk_style})", spk_pool, len(spk_exported), False))

    styles = args.styles if args.styles else default_styles(rows)
    print(f"[refs] styles: {styles}")

    # The speaker style is shortlisted as an emotion class too, rather than
    # skipped because the section above already touched it. The two windows
    # differ (3-10 s for the speaker prompt, 2-8 s for an emotion reference)
    # and the speaker section takes the *longest* clips, so they tend to sit
    # above 8 s and be unusable as an emotion reference. A bundle with a
    # neutral voice needs its own pick from the emotion window.
    for style in styles:
        pool = in_window(rows, style, MIN_S, MAX_S)
        if len(pool) < MIN_POOL:
            print(
                f"[skip] {style}: only {len(pool)} distinct lines in the "
                f"{MIN_S}-{MAX_S} s window (<{MIN_POOL}); exporting nothing"
            )
            summary.append((style, len(pool), 0, True))
            continue
        style_exported, _ = export_pool(rows, style, MIN_S, MAX_S, cand_dir, "emotion", args.top)
        exported.extend(style_exported)
        summary.append((style, len(pool), len(style_exported), False))

    csv_path = out_dir / "candidates.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "kind",
                "audition_name",
                "id",
                "style",
                "duration_s",
                "rms_dbfs",
                "transcript",
            ],
        )
        writer.writeheader()
        writer.writerows(exported)

    print(f"{'class':<16} {'distinct':>10} {'exported':>9}")
    for style, found, taken, skipped in summary:
        flag = "  <- skipped (thin pool)" if skipped else ""
        print(f"{style:<16} {found:>10} {taken:>9}{flag}")
    print(f"\n{len(exported)} clips -> {cand_dir} and {spk_dir}")
    print(f"index -> {csv_path}")
    print(f"pick one per style by ear, copy to {out_dir / 'chosen'}")

    # Reported after the exports rather than instead of them: the emotion
    # candidates are still worth having, and whoever runs this next wants to see
    # what the corpus does hold. But a thin emotion pool costs one voice, while
    # no speaker reference costs the bundle, since it is the one clip every
    # engine requires.
    if not spk_exported:
        print(
            f"\nERROR: no {spk_style} clip for {speaker!r} between {SPEAKER_MIN_S:g} "
            f"and {SPEAKER_MAX_S:g} s, so there is no speaker reference to build "
            f"a bundle from.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
