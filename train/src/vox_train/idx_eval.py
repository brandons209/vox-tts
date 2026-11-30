"""Render an IndexTTS checkpoint sweep, then prepare the clips for listening.

  vox-idx-eval render --out-dir <out dir> --gpt-ckpt ... --s2mel-ckpt ...
  vox-idx-eval gate   --in-dir <pulled clips> --out-dir <listening dir>

`render` runs under the engine venv on the machine with the GPU. `gate` runs
wherever the clips ended up and needs pyloudnorm and faster-whisper (the `asr`
extra).

Two objective numbers back the listening, because ears alone are not enough:

- **Pace**, in letters per second against the speaker's own corpus (`--manifest`).
  Letters, not characters: spaces and punctuation inflate the rate by ~27% and
  the two are not interchangeable. Per speaker, because scoring one character
  against another's baseline measures the casting rather than the model.
- **Word error rate**, because a pace metric cannot tell "talks faster" from
  "stopped early". An arm that looks fast and scores badly is truncating.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from vox_train import idx_launch

# One scored clip: clip name, sentence key, arm, and the metrics added as it is
# scored. Heterogeneous by construction, and the arms gain keys as they are
# scored, so it stays an open dict rather than a record.
Row = dict[str, Any]

MODULE = "vox_train.idx.render"

# Fallback pace, measured on corpus clips of 3 s or more of one English speaker.
# Only a fallback: every speaker talks at their own speed, so scoring one against
# another's baseline measures the casting, not the model. `--manifest` computes the
# right one; see `corpus_letters_per_s`.
DEFAULT_LETTERS_PER_S = 13.84
# Below this a clip is too short for its rate to mean anything.
BASELINE_MIN_S = 3.0

NAME_RE = re.compile(r"^(\d{2})_(.+?)__(.+)\.wav$")
LETTERS_RE = re.compile(r"[A-Za-z]")


# -- pure helpers -----------------------------------------------------------


def parse_name(name: str) -> tuple[str, str, str] | None:
    """`03_id_late__idx-e05-t1.wav` -> `("03", "id_late", "idx-e05-t1")`."""
    m = NAME_RE.match(name)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def letters(text: str) -> int:
    return len(LETTERS_RE.findall(text))


def normalise_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).split()


def wer(ref: list[str], hyp: list[str]) -> float:
    """Levenshtein over words, normalised by reference length."""
    if not ref:
        return 0.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


def corpus_letters_per_s(manifest_path: Path, min_s: float = BASELINE_MIN_S) -> float:
    """The speaker's own pace, from their prepared manifest.

    Read off `manifest_clean.csv` rather than hardcoded, because a baseline is
    only meaningful against the speaker it came from: a measured-soft speaker
    scored against a brisk one reads as slow, which is a fact about the casting
    and not about the model. Clips under `min_s` are excluded; their rates are
    noise.

    Aggregate letters over aggregate seconds, matching `aggregate_pace`.
    """
    total_letters = 0
    total_seconds = 0.0
    with manifest_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["kept"] != "1":
                continue
            duration = float(r["duration_s"])
            if duration < min_s:
                continue
            total_letters += letters(r["transcript"])
            total_seconds += duration
    if not total_seconds:
        raise SystemExit(f"{manifest_path}: no kept clips of {min_s:g}s or more")
    return total_letters / total_seconds


def aggregate_pace(rows: list[Row], baseline: float) -> dict[str, tuple[int, float, float]]:
    """Per arm: clip count, aggregate letters/s, and percent against the corpus.

    Total letters over total seconds, not the mean of per-clip rates: the
    aggregate does not re-weight by clip and is what "does this voice talk at
    the right speed" actually means.
    """
    by_arm: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        # Long-form lines are excluded: nothing in the corpus is remotely that
        # length, so they have no baseline to be measured against.
        if not row["key"].startswith("long_"):
            by_arm[row["arm"]].append(row)

    out = {}
    for arm, rs in by_arm.items():
        seconds = sum(r["duration_s"] for r in rs)
        rate = sum(r["letters"] for r in rs) / seconds if seconds else 0.0
        # A corpus transcribed in a non-Latin script has no letters to count, so
        # there is no baseline even though its clips have a speaking rate.
        gap = 100 * (rate / baseline - 1) if baseline else float("nan")
        out[arm] = (len(rs), rate, gap)
    return out


def aggregate_wer(rows: list[Row]) -> dict[str, tuple[int, float, float, float]]:
    """Per arm: clip count, mean WER, worst WER, percent of words kept."""
    by_arm: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)

    out = {}
    for arm, rs in by_arm.items():
        ref_words = sum(r["ref_words"] for r in rs)
        out[arm] = (
            len(rs),
            sum(r["wer"] for r in rs) / len(rs),
            max(r["wer"] for r in rs),
            100 * sum(r["hyp_words"] for r in rs) / max(ref_words, 1),
        )
    return out


# -- render -----------------------------------------------------------------


def render(args: argparse.Namespace) -> int:
    cmd = idx_launch.build_command(
        MODULE,
        {
            "ref": args.ref,
            "out_dir": args.out_dir,
            "tag": args.tag,
            "sentences": args.sentences,
            "keys": args.keys,
            "takes": args.takes,
            "seed": args.seed,
            "gpt_ckpt": args.gpt_ckpt,
            "s2mel_ckpt": args.s2mel_ckpt,
            "model_dir": idx_launch.model_dir(args),
            "duration_factor": args.duration_factor,
            "max_text_tokens_per_segment": args.max_text_tokens_per_segment,
            # 0 means "use the raw cap"; forwarding a bare 0 would read as a
            # deliberate target and `build_command` only drops None.
            "target_text_tokens_per_segment": args.target_text_tokens_per_segment or None,
            "interval_silence": args.interval_silence,
            "emo_map": args.emo_map,
            "emo_audio": args.emo_audio,
            "emo_alpha": args.emo_alpha,
            "variant": args.variant,
        },
    )
    idx_launch.run(cmd, idx_launch.build_env(args.gpu))
    return 0


# -- gate (wherever the clips are) ------------------------------------------


def gate(args: argparse.Namespace) -> int:  # pragma: no cover - needs audio deps
    import pyloudnorm as pyln
    import soundfile as sf

    from vox_train.dataset_prep import loudness_normalize
    from vox_train.idx.eval_sentences import merged

    texts: dict[str, str] = dict(merged(args.sentences))
    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = sorted(p for p in in_dir.glob("*.wav") if parse_name(p.name))
    if not clips:
        print(f"ERROR: no clips matching <NN>_<key>__<arm>.wav in {in_dir}", file=sys.stderr)
        return 2

    meters: dict[int, Any] = {}
    rows = []
    for path in clips:
        _, key, arm = parse_name(path.name)  # type: ignore[misc]
        data, rate = sf.read(str(path))
        if rate not in meters:
            meters[rate] = pyln.Meter(rate)
        try:
            loud: float | None = round(float(meters[rate].integrated_loudness(data)), 2)
        except ValueError:  # shorter than one 400 ms gating block
            loud = None
        sf.write(str(out_dir / path.name), loudness_normalize(data, rate), rate)
        duration = len(data) / rate
        rows.append(
            {
                "clip": path.name,
                "key": key,
                "arm": arm,
                "duration_s": round(duration, 3),
                "letters": letters(texts.get(key, "")),
                "in_lufs": loud,
            }
        )

    if args.spk_ref or args.emo_refs:
        _copy_reference_audio(out_dir, args)

    if not args.no_asr:
        rows = _score_intelligibility(rows, out_dir, texts, args.asr_model)

    if args.manifest:
        baseline = corpus_letters_per_s(Path(args.manifest))
        baseline_from = Path(args.manifest).name
    else:
        baseline = DEFAULT_LETTERS_PER_S
        baseline_from = (
            f"the {DEFAULT_LETTERS_PER_S} letters/s default, pass --manifest for this speaker"
        )

    (out_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    _report(rows, no_asr=args.no_asr, baseline=baseline, baseline_from=baseline_from)
    print(f"\n{len(clips)} clips -> {out_dir}")
    return 0


def _copy_reference_audio(
    out_dir: Path, args: argparse.Namespace
) -> None:  # pragma: no cover - file copies
    """Ground truth, so every block can be compared against the real voice."""
    refs = out_dir / "_reference"
    refs.mkdir(exist_ok=True)
    emo_dir = Path(args.emo_refs) if args.emo_refs else None
    if emo_dir and emo_dir.is_dir():
        for wav in sorted(emo_dir.glob("*.wav")):
            shutil.copy2(wav, refs / f"emo__{wav.name}")
    if args.spk_ref and Path(args.spk_ref).is_file():
        shutil.copy2(args.spk_ref, refs / f"speaker__{Path(args.spk_ref).name}")


def _score_intelligibility(
    rows: list[Row], out_dir: Path, texts: dict[str, str], model_name: str
) -> list[Row]:  # pragma: no cover - ASR
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    for row in rows:
        if row["key"] not in texts:
            continue
        segments, _ = model.transcribe(str(out_dir / row["clip"]), language="en", beam_size=5)
        hyp = " ".join(s.text for s in segments).strip()
        ref_w, hyp_w = normalise_words(texts[row["key"]]), normalise_words(hyp)
        row.update(
            wer=round(wer(ref_w, hyp_w), 4),
            ref_words=len(ref_w),
            hyp_words=len(hyp_w),
            hyp=hyp,
        )
    return rows


def _report(
    rows: list[Row], *, no_asr: bool, baseline: float, baseline_from: str
) -> None:  # pragma: no cover
    print(f"\n{'arm':<20} {'n':>3} {'letters/s':>10} {'vs corpus':>10}")
    for arm, (n, rate, pct) in sorted(aggregate_pace(rows, baseline).items()):
        print(f"{arm:<20} {n:>3} {rate:>10.2f} {pct:>9.1f}%")
    if baseline:
        print(
            f"\ncorpus baseline {baseline:.2f} letters/s "
            f"(clips >= {BASELINE_MIN_S:g} s, from {baseline_from})"
        )
    else:
        print(f"\nno pace baseline: {baseline_from} has no Latin letters to count")

    if no_asr:
        return
    scored = [r for r in rows if "wer" in r]
    if not scored:
        return
    print(f"\n{'arm':<20} {'n':>3} {'mean WER':>9} {'worst':>7} {'words kept':>11}")
    for arm, (n, mean, worst, kept) in sorted(aggregate_wer(scored).items()):
        print(f"{arm:<20} {n:>3} {mean:>9.3f} {worst:>7.2f} {kept:>10.1f}%")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("render", "gate"))
    # Several sets at once: a gate directory can hold clips from more than one,
    # and their keys are disjoint by construction.
    # Same list as vox_train.idx.render's, derived from one source so a new set
    # cannot be accepted here and rejected by the engine's own argparse.
    from vox_train.idx.eval_sentences import SENTENCE_SETS, VARIANTS

    ap.add_argument("--sentences", nargs="+", default=["v2"], choices=tuple(SENTENCE_SETS))
    ap.add_argument("--variant", default=None, choices=tuple(VARIANTS))

    ap.add_argument("--ref", default=None, help="render: speaker reference wav")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="indextts")
    ap.add_argument("--keys", nargs="+", default=None)
    ap.add_argument("--takes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--gpt-ckpt", default=None)
    ap.add_argument("--s2mel-ckpt", default=None)
    idx_launch.add_model_dir(ap)
    ap.add_argument("--duration-factor", type=float, default=1.0)
    ap.add_argument("--max-text-tokens-per-segment", type=int, default=120)
    # Bundle-equivalent segmentation: pick the segment count, then let the
    # server's own search find the cap that evens them out. Without this the
    # renderer cannot reproduce what a bundle actually serves.
    ap.add_argument("--target-text-tokens-per-segment", type=int, default=0)
    ap.add_argument("--interval-silence", type=int, default=200)
    ap.add_argument("--emo-map", default=None)
    ap.add_argument("--emo-audio", default=None, help="render: emotion reference for every line")
    # Unset leaves the renderer's own default, which a bare 1.0 here would mask.
    ap.add_argument("--emo-alpha", type=float, default=None)
    ap.add_argument("--gpu", default="0", help="render: GPU index; gate scores on CPU")

    ap.add_argument("--in-dir", default=None, help="gate: rendered clips")
    ap.add_argument("--emo-refs", default=None)
    ap.add_argument("--spk-ref", default=None)
    ap.add_argument("--asr-model", default="base.en")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument(
        "--manifest",
        default=None,
        help="gate: this speaker's manifest_clean.csv, for their own pace baseline",
    )
    args = ap.parse_args(argv)

    if args.action == "render":
        if not args.ref:
            raise SystemExit("render needs --ref")
        return render(args)
    if not args.in_dir:
        raise SystemExit("gate needs --in-dir")
    return gate(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
