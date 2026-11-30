"""Bring your own audio: turn a directory of clips plus metadata.csv into a corpus.

Input is a directory holding audio files in any format libsndfile reads (wav,
flac, ogg, ...) and a `metadata.csv` with the header columns `file,text`, an
optional `style` column (an emotion or delivery label) and an optional `noise`
column (any text marks the clip noisy). One speaker per corpus.

Each source file is one utterance with a known transcript, so the default path
is 1 file -> 1 clip and the transcript carries straight through. Only files
longer than MAX_WHOLE_S get split, and a split loses the alignment between the
transcript and the segments, so those segments fall back to ASR. ASR is optional
and auto-off when faster-whisper is not installed; `--no-split` turns splitting
off entirely and over-length files are then dropped rather than guessed at.

Pipeline:
  1. load, resample to 40 kHz mono, trim edge silence
  2. <= MAX_WHOLE_S  -> keep whole, transcript from metadata.csv   (source: metadata)
     >  MAX_WHOLE_S  -> silence-split, transcribe each segment     (source: asr)
  3. loudness normalize to -23 LUFS, true-peak ceiling -1 dBFS
  4. write flat 40 kHz PCM-16 WAVs

Usage:
    vox-prep --in <audio_dir> --out <clean_dir> [--lang en] [--no-split]

Outputs:
    <out>/wavs/           training clips, flat
    <out>/manifest.jsonl  one JSON object per kept clip, for vox-corpus-prep
    <out>/manifest.csv    one row per clip, kept or dropped, for inspection
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf

# A mono audio buffer. numpy's generic form is verbose repeated everywhere, and
# the dtype is float32 by construction in every helper below.
Audio = np.ndarray[Any, Any]

# One metadata.csv row, read with csv.DictReader.
Row = dict[str, str]

TARGET_SR = 40_000
MIN_CLIP_S = 0.5  # a one-word exclamation is short but valid training data
MAX_WHOLE_S = 14.0  # above this, split and fall back to ASR
TARGET_LUFS = -23.0
TRUE_PEAK_CEILING_DBFS = -1.0
SILENCE_TOP_DB = 35
MIN_TOTAL_MINUTES = 30.0  # the documented minimum; nothing under it has been trained

WHISPER_MODEL = "large-v3"
DEFAULT_LANG = "en"
# A corpus without a style column has one style, and naming it matters: the style
# column is what the emotion reference pairing reads, and an empty label makes
# every clip its own emotion class.
DEFAULT_STYLE = "Neutral"

METADATA_COLS = ("file", "text")
# Any non-empty `noise` marks a clip noisy, so these would silently move clips a
# user meant as clean out of the clean tier.
CLEAN_SPELLINGS = frozenset({"0", "n", "no", "none", "f", "false", "clean"})


def clip_slug(speaker: str) -> str:
    """Speaker name as an id prefix, carrying no underscore of its own."""
    return re.sub(r"[^A-Za-z0-9.-]+", "-", speaker).strip("-") or "clip"


@dataclass
class ClipIds:
    """Clip ids `<slug>_<NNNNN>`, handed out in metadata.csv row order.

    The suffix is what `vox_train.idx_rows.clip_number` reads, and its join pass
    takes a `+1` step as proof of consecutive speech. So the counter advances for
    every row and every segment a row yields, dropped ones included: the gap a
    dropped row leaves is what breaks the run where audio is missing.
    """

    slug: str
    n: int = 0

    def next(self) -> str:
        self.n += 1
        return f"{self.slug}_{self.n:05d}"


@dataclass
class ClipRecord:
    speaker: str
    src_path: str
    out_path: str
    duration_s: float
    rms_dbfs: float
    peak_dbfs: float
    transcript: str = ""
    transcript_source: str = ""  # "metadata" | "asr"
    kept: bool = True
    drop_reason: str = ""
    style: str = ""
    noise: str = ""


@dataclass
class RunStats:
    records: list[ClipRecord] = field(default_factory=list)

    @property
    def kept(self) -> list[ClipRecord]:
        return [r for r in self.records if r.kept]

    @property
    def total_minutes(self) -> float:
        return sum(r.duration_s for r in self.kept) / 60.0


# ----------------------------------------------------------------------------- #
# Audio helpers                                                                 #
# ----------------------------------------------------------------------------- #


def _load_mono(path: Path) -> tuple[Audio, int]:  # pragma: no cover - librosa wrapper
    import librosa

    y, sr = librosa.load(str(path), sr=None, mono=True)
    return cast(Audio, y.astype(np.float32)), int(sr)


def _resample(y: Audio, sr_in: int, sr_out: int) -> Audio:  # pragma: no cover - librosa wrapper
    if sr_in == sr_out:
        return y
    import librosa

    out = librosa.resample(y, orig_sr=sr_in, target_sr=sr_out)
    return cast(Audio, out.astype(np.float32))


def _trim(y: Audio) -> Audio:  # pragma: no cover - librosa wrapper
    import librosa

    out, _ = librosa.effects.trim(y, top_db=SILENCE_TOP_DB)
    return out


def _split_long(y: Audio, sr: int) -> list[Audio]:
    """Split an over-length line into the fewest segments under MAX_WHOLE_S.

    Emitting every silence interval separately shatters a 20 s line into ~9
    two-second fragments. Instead, greedily merge consecutive intervals (keeping
    the silence between them, so pacing survives) until the span would exceed
    the ceiling. A 20 s line becomes ~2 segments, not 9.
    """
    import librosa

    intervals = librosa.effects.split(y, top_db=SILENCE_TOP_DB)
    if len(intervals) == 0:
        return []

    spans: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if (end - cur_start) / sr <= MAX_WHOLE_S:
            cur_end = end
        else:
            spans.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    spans.append((cur_start, cur_end))

    segs: list[Audio] = []
    for start, end in spans:
        seg = y[start:end]
        dur = len(seg) / sr
        if dur < MIN_CLIP_S:
            continue
        # Continuous speech with no usable pause can still overrun the ceiling.
        if dur > MAX_WHOLE_S:
            chunk = int(MAX_WHOLE_S * sr)
            for i in range(0, len(seg), chunk):
                piece = seg[i : i + chunk]
                if len(piece) / sr >= MIN_CLIP_S:
                    segs.append(piece)
        else:
            segs.append(seg)
    return segs


def loudness_normalize(y: Audio, sr: int) -> Audio:  # pragma: no cover - pyloudnorm wrapper
    import pyloudnorm as pyln

    meter = pyln.Meter(sr)
    try:
        loudness = meter.integrated_loudness(y)
    except ValueError:
        peak = float(np.max(np.abs(y))) or 1.0
        return (y / peak) * (10 ** (TRUE_PEAK_CEILING_DBFS / 20))
    y_norm = pyln.normalize.loudness(y, loudness, TARGET_LUFS)
    peak = float(np.max(np.abs(y_norm)))
    ceiling = 10 ** (TRUE_PEAK_CEILING_DBFS / 20)
    if peak > ceiling:
        y_norm = y_norm * (ceiling / peak)
    return cast(Audio, y_norm.astype(np.float32))


def _dbfs(y: Audio, kind: str = "rms") -> float:
    v = float(np.sqrt(np.mean(y**2))) if kind == "rms" else float(np.max(np.abs(y)))
    return float(20 * np.log10(max(v, 1e-10)))


# ----------------------------------------------------------------------------- #
# ASR fallback for over-length lines                                            #
# ----------------------------------------------------------------------------- #


def _asr_available() -> bool:
    """Whether Faster-Whisper can be imported, i.e. the `asr` extra is installed."""
    import importlib.util

    return importlib.util.find_spec("faster_whisper") is not None


def _preload_cuda_libs() -> None:  # pragma: no cover - needs the CUDA runtime
    """dlopen the pip-installed cuBLAS/cuDNN so ctranslate2 can find them.

    ctranslate2 links against cuBLAS 12 and cuDNN 9. When torch in the same env
    is a CUDA 13 build, torch.cuda works but ctranslate2's dlopen fails. Setting
    LD_LIBRARY_PATH from inside Python is too late for the loader, but an
    explicit CDLL with RTLD_GLOBAL satisfies the later resolution.
    """
    import contextlib
    import ctypes
    import glob
    import site

    for site_dir in site.getsitepackages():
        for pattern in ("nvidia/cublas/lib/libcublas.so.12", "nvidia/cudnn/lib/libcudnn.so.9"):
            for path in glob.glob(str(Path(site_dir) / pattern)):
                with contextlib.suppress(OSError):
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


class Transcriber:
    """Lazily-loaded Faster-Whisper, cached to a JSON sidecar."""

    def __init__(self, cache_path: Path, lang: str = DEFAULT_LANG, device: str | None = None):
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.lang = lang
        self._model = None
        self.device = device
        self.probe_path: Path | None = None

    def _load(self) -> Any:  # pragma: no cover - loads Faster-Whisper
        """Build the model, falling back to CPU if the CUDA runtime is unusable.

        ctranslate2 can see a GPU whose cuBLAS it cannot load, and that failure
        only surfaces on the first transcribe call. So probe it here.
        """
        if self._model is not None:
            return self._model
        import ctranslate2
        from faster_whisper import WhisperModel

        if self.device is None:
            self.device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        if self.device == "cuda":
            _preload_cuda_libs()

        try:
            print(f"[asr] loading Faster-Whisper {WHISPER_MODEL} on {self.device}", flush=True)
            model = WhisperModel(
                WHISPER_MODEL,
                device=self.device,
                compute_type="float16" if self.device == "cuda" else "int8",
            )
            if self.device == "cuda":
                list(model.transcribe(str(self.probe_path), language=self.lang)[0])
        except Exception as e:
            if self.device != "cuda":
                raise
            print(f"[asr] CUDA backend unusable ({e}); falling back to CPU", flush=True)
            self.device = "cpu"
            model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        self._model = model
        return self._model

    def transcribe(self, wav_path: Path) -> str:
        key = wav_path.name
        if key in self.cache:
            return self.cache[key]
        self.probe_path = wav_path
        model = self._load()
        try:
            segments, _ = model.transcribe(
                str(wav_path), language=self.lang, beam_size=5, vad_filter=False
            )
            text = "".join(s.text for s in segments).strip()
        except Exception as e:
            print(f"  [warn] ASR failed on {key}: {e}", flush=True)
            return ""  # never cache a failure; it would poison re-runs
        if text:
            self.cache[key] = text
        return text

    def save(self) -> None:
        if self.cache:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )


# ----------------------------------------------------------------------------- #
# Per-file processing                                                           #
# ----------------------------------------------------------------------------- #


def _emit(
    clip: Audio,
    out_path: Path,
    speaker: str,
    src: Path,
    transcript: str,
    source: str,
    style: str,
    noise: str,
    stats: RunStats,
) -> None:
    clip = loudness_normalize(clip, TARGET_SR)
    dur = len(clip) / TARGET_SR
    if dur < MIN_CLIP_S:
        stats.records.append(
            ClipRecord(
                speaker,
                str(src),
                "",
                dur,
                0.0,
                0.0,
                kept=False,
                drop_reason="too_short",
                style=style,
                noise=noise,
            )
        )
        return
    sf.write(str(out_path), clip, TARGET_SR, subtype="PCM_16")
    stats.records.append(
        ClipRecord(
            speaker=speaker,
            src_path=str(src),
            out_path=str(out_path),
            duration_s=dur,
            rms_dbfs=_dbfs(clip, "rms"),
            peak_dbfs=_dbfs(clip, "peak"),
            transcript=transcript,
            transcript_source=source,
            style=style,
            noise=noise,
        )
    )


def is_relative_path(value: str) -> bool:
    """Whether a manifest path stays inside the directory it is joined to.

    `Path(base) / "/abs.wav"` is `/abs.wav`, so a row naming an absolute path or
    climbing to a parent reads audio the corpus does not own. The check is
    lexical, on the text as written, which is what the row claims.
    """
    given = Path(value)
    return not given.is_absolute() and ".." not in given.parts


def _drop(
    stats: RunStats,
    speaker: str,
    src: Path,
    reason: str,
    duration: float = 0.0,
    style: str = "",
    noise: str = "",
) -> None:
    stats.records.append(
        ClipRecord(
            speaker,
            str(src),
            "",
            duration,
            0.0,
            0.0,
            kept=False,
            drop_reason=reason,
            style=style,
            noise=noise,
        )
    )


def process_line(
    row: Row,
    in_dir: Path,
    wav_dir: Path,
    stats: RunStats,
    asr: Transcriber,
    speaker: str,
    split: bool,
    ids: ClipIds,
) -> None:
    """One metadata.csv row -> one clip, or several segments with ASR transcripts.

    `split` off means an over-length file cannot be given per-segment transcripts,
    so it is dropped rather than emitted with a transcript that does not match it.
    """
    src = in_dir / row["file"]
    style = row.get("style") or DEFAULT_STYLE
    noise = (row.get("noise") or "").strip()
    text = (row.get("text") or "").strip()

    def drop(reason: str, duration: float = 0.0) -> None:
        ids.next()  # a dropped row is a gap in the sequence, and the gap is the point
        _drop(stats, speaker, src, reason, duration, style, noise)

    if not is_relative_path(row["file"]):
        drop("outside_input_dir")
        return
    if not text:
        drop("empty_transcript")
        return
    if not src.exists():
        drop("missing_source")
        return
    try:
        y, sr = _load_mono(src)
    except Exception as e:
        drop(f"load_error: {e}")
        return

    y = _trim(_resample(y, sr, TARGET_SR))
    dur = len(y) / TARGET_SR
    if dur < MIN_CLIP_S:
        drop("no_voice_activity", dur)
        return

    if dur <= MAX_WHOLE_S:
        _emit(y, wav_dir / f"{ids.next()}.wav", speaker, src, text, "metadata", style, noise, stats)
        return

    if not split:
        drop("over_length", dur)
        return

    # Over-length: the metadata transcript covers the whole file, so it cannot be
    # attributed to individual segments. Split and re-transcribe.
    segs = _split_long(y, TARGET_SR)
    print(f"[split] {src.name}: {dur:.1f}s -> {len(segs)} segments (ASR fallback)", flush=True)
    for seg in segs:
        seg_path = wav_dir / f"{ids.next()}.wav"
        seg = loudness_normalize(seg, TARGET_SR)
        seg_dur = len(seg) / TARGET_SR
        if seg_dur < MIN_CLIP_S:
            _drop(stats, speaker, src, "too_short", seg_dur, style, noise)
            continue
        sf.write(str(seg_path), seg, TARGET_SR, subtype="PCM_16")
        text = asr.transcribe(seg_path)
        if not text:
            seg_path.unlink(missing_ok=True)
            _drop(stats, speaker, src, "asr_empty", seg_dur, style, noise)
            continue
        stats.records.append(
            ClipRecord(
                speaker=speaker,
                src_path=str(src),
                out_path=str(seg_path),
                duration_s=seg_dur,
                rms_dbfs=_dbfs(seg, "rms"),
                peak_dbfs=_dbfs(seg, "peak"),
                transcript=text,
                transcript_source="asr",
                style=style,
                noise=noise,
            )
        )


# ----------------------------------------------------------------------------- #
# Manifests + entrypoint                                                        #
# ----------------------------------------------------------------------------- #

MANIFEST_COLS = [
    "speaker",
    "src_path",
    "out_path",
    "duration_s",
    "rms_dbfs",
    "peak_dbfs",
    "transcript",
    "transcript_source",
    "kept",
    "drop_reason",
]

# The schema vox-corpus-prep consumes. `file` is relative to the manifest, so the
# pair travels as a directory.
JSONL_COLS = ("id", "file", "transcription", "style", "noise", "source")


def write_manifest(stats: RunStats, out_dir: Path) -> Path:
    path = out_dir / "manifest.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MANIFEST_COLS)
        for r in stats.records:
            w.writerow(
                [
                    r.speaker,
                    r.src_path,
                    r.out_path,
                    f"{r.duration_s:.3f}",
                    f"{r.rms_dbfs:.2f}",
                    f"{r.peak_dbfs:.2f}",
                    r.transcript,
                    r.transcript_source,
                    int(r.kept),
                    r.drop_reason,
                ]
            )
    return path


def write_jsonl(stats: RunStats, out_dir: Path) -> Path:
    """Kept clips as the JSONL vox-corpus-prep reads: one object per line.

    `noise` comes from metadata.csv; vox-corpus-prep leaves noisy clips out of
    the clean manifest.
    """
    path = out_dir / "manifest.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in stats.kept:
            f.write(
                json.dumps(
                    {
                        "id": Path(r.out_path).stem,
                        "file": str(Path("wavs") / Path(r.out_path).name),
                        "transcription": r.transcript,
                        "style": r.style,
                        "noise": r.noise,
                        "source": r.transcript_source,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


def read_metadata(path: Path) -> list[Row]:
    """metadata.csv, with its required columns checked before any audio is read."""
    # utf-8-sig: Excel writes metadata.csv with a BOM, which would otherwise
    # prefix the first header name and hide the `file` column.
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        raw = reader.fieldnames or []
        # Case-insensitive, so a `Style` column is read rather than silently
        # dropped along with every emotion label in it.
        names = [c.strip().lower() for c in raw]
        grouped: dict[str, list[str]] = {}
        for name, column in zip(names, raw, strict=True):
            grouped.setdefault(name, []).append(column)
        collide = [g for g in grouped.values() if len(g) > 1]
        if collide:
            raise SystemExit(
                f"ERROR: {path} header has columns that are the same column once "
                "case is ignored: " + ", ".join("/".join(g) for g in collide)
            )
        reader.fieldnames = names
        rows = list(reader)
    if not rows:
        raise SystemExit(f"ERROR: {path} has no data rows.")
    missing = [c for c in METADATA_COLS if c not in rows[0]]
    if missing:
        raise SystemExit(
            f"ERROR: {path} is missing column(s) {missing}; "
            "need a header line with at least: file,text"
        )
    clean_spelled = [
        f"row {n} ({row['file']}: {row['noise']!r})"
        for n, row in enumerate(rows, 1)
        if (row.get("noise") or "").strip().lower() in CLEAN_SPELLINGS
    ]
    if clean_spelled:
        raise SystemExit(
            f"ERROR: {path}: any text in `noise` marks a clip noisy, so leave it empty "
            "for a clean clip. Rows that look meant as clean: "
            + ", ".join(clean_spelled[:5])
            + (f" and {len(clean_spelled) - 5} more" if len(clean_spelled) > 5 else "")
        )
    return rows


def main() -> int:  # pragma: no cover - CLI orchestration over the whole corpus
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--in",
        dest="in_dir",
        required=True,
        help="directory of audio files plus metadata.csv",
    )
    ap.add_argument("--out", dest="out_dir", required=True, help="output folder")
    ap.add_argument(
        "--speaker",
        default=None,
        help="speaker name (default: the --in directory name)",
    )
    ap.add_argument(
        "--lang",
        default=DEFAULT_LANG,
        help=f"language of the audio, for the ASR fallback (default: {DEFAULT_LANG})",
    )
    ap.add_argument(
        "--no-split",
        action="store_true",
        help="never split; over-length files are dropped instead of re-transcribed",
    )
    ap.add_argument(
        "--skip", nargs="*", default=[], help="file names to exclude (non-speech, music, etc.)"
    )
    ap.add_argument(
        "--asr-device",
        default=None,
        choices=("cuda", "cpu"),
        help="force the Faster-Whisper device (default: auto with CPU fallback)",
    )
    args = ap.parse_args()

    in_dir = Path(args.in_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    wav_dir = out_dir / "wavs"

    csv_path = in_dir / "metadata.csv"
    if not in_dir.is_dir():
        print(f"ERROR: --in {in_dir} not found.", file=sys.stderr)
        return 2
    if not csv_path.is_file():
        print(f"ERROR: {csv_path} not found; need metadata.csv beside the audio.", file=sys.stderr)
        return 2
    wav_dir.mkdir(parents=True, exist_ok=True)

    speaker = args.speaker or in_dir.name
    rows = read_metadata(csv_path)
    skip = {os.path.normpath(name) for name in args.skip}
    rows = [r for r in rows if os.path.normpath(r["file"]) not in skip]
    if skip:
        print(f"[prep] excluding {len(skip)} file(s) via --skip", flush=True)
    seen: set[str] = set()
    unique: list[Row] = []
    for entry in rows:
        key = os.path.normpath(entry["file"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    if len(unique) != len(rows):
        print(
            f"[prep] ignoring {len(rows) - len(unique)} repeated row(s) for files already listed",
            flush=True,
        )
    rows = unique

    split = not args.no_split
    if split and not _asr_available():
        print(
            "[prep] faster-whisper is not installed, so over-length files cannot be "
            "re-transcribed; dropping them. Install the `asr` extra to split them.",
            flush=True,
        )
        split = False

    stats = RunStats()
    asr = Transcriber(out_dir / "_asr_cache.json", lang=args.lang, device=args.asr_device)
    ids = ClipIds(clip_slug(speaker))
    print(f"[prep] processing {len(rows)} files -> {wav_dir}", flush=True)
    for i, row in enumerate(rows, 1):
        process_line(row, in_dir, wav_dir, stats, asr, speaker, split, ids)
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    asr.save()

    manifest = write_manifest(stats, out_dir)
    jsonl = write_jsonl(stats, out_dir)
    kept = stats.kept
    by_source: dict[str, int] = {}
    by_style: dict[str, int] = {}
    for r in kept:
        by_source[r.transcript_source] = by_source.get(r.transcript_source, 0) + 1
        by_style[r.style] = by_style.get(r.style, 0) + 1

    print(f"\n[done] manifest: {manifest}")
    print(f"[done] jsonl:    {jsonl}")
    print(f"[done] kept:    {len(kept):4d} clips  {stats.total_minutes:6.2f} min")
    print(f"[done] dropped: {len(stats.records) - len(kept):4d}")
    print(f"[done] by transcript source: {by_source}")
    print(f"[done] by style: {dict(sorted(by_style.items()))}")
    noisy = [r for r in kept if r.noise]
    if noisy:
        noisy_min = sum(r.duration_s for r in noisy) / 60.0
        print(
            f"[done] noisy:   {len(noisy):4d} clips  {noisy_min:6.2f} min, "
            f"clean {stats.total_minutes - noisy_min:.2f} min"
        )

    if not kept:
        print(
            f"\nERROR: no clip survived; {manifest} holds header and dropped rows only.",
            file=sys.stderr,
        )
        return 1
    if stats.total_minutes < MIN_TOTAL_MINUTES:
        print(
            f"\n[warn] only {stats.total_minutes:.2f} min survived "
            f"(<{MIN_TOTAL_MINUTES:.0f} min); training on less is untested. "
            f"Manifest written anyway.",
            flush=True,
        )

    print(
        f"\nNext: vox-corpus-prep --manifest {jsonl} --speaker {speaker} --out-root <prepared_dir>"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
