"""Bring your own audio: vox-prep then vox-corpus-prep, end to end.

Builds a tiny synthetic corpus (generated WAVs plus metadata.csv) and runs the
two intake CLIs on it, asserting the output `vox-idx-prep` reads: a
`manifest_clean.csv` carrying the columns `idx_rows.load_manifest` indexes on,
pointing at WAVs that exist.

The audio libraries are stubbed with the same passthrough the unit tests use, so
what is under test is the contract between the stages and not librosa.
"""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from vox_train import corpus_prep as cp
from vox_train import dataset_prep as dp
from vox_train import idx_rows

SR = dp.TARGET_SR


@pytest.fixture
def silent_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace librosa and pyloudnorm so no audio library is actually needed.

    Installed into `sys.modules` because both are imported inside the helpers,
    and the loudness pass is a no-op: the clips are already at a sane level.
    """

    def split(y: np.ndarray, top_db: int) -> np.ndarray:
        # One speech interval spanning the clip, so nothing is ever split.
        return np.array([(0, len(y))], dtype=int)

    def trim(y: np.ndarray, top_db: int) -> tuple[np.ndarray, np.ndarray]:
        return y, np.array([0, len(y)])

    librosa = types.SimpleNamespace(
        load=lambda path, sr=None, mono=True: sf.read(str(path), dtype="float32"),
        resample=lambda y, orig_sr, target_sr: y,
        effects=types.SimpleNamespace(split=split, trim=trim),
    )
    monkeypatch.setitem(sys.modules, "librosa", librosa)

    pyln = types.SimpleNamespace(
        Meter=lambda sr: types.SimpleNamespace(integrated_loudness=lambda y: -23.0),
        normalize=types.SimpleNamespace(loudness=lambda y, loudness, target: y),
    )
    monkeypatch.setitem(sys.modules, "pyloudnorm", pyln)


def tone(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(SR * seconds), endpoint=False, dtype=np.float32)
    return (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def build_corpus(
    tmp_path: Path,
    *,
    with_style: bool,
    n: int = 6,
    seconds_each: float = 3.0,
    names: list[str] | None = None,
    blank_text: int | None = None,
) -> Path:
    """A directory of WAVs plus metadata.csv, the intake's documented input."""
    in_dir = tmp_path / "myaudio"
    in_dir.mkdir()
    header = "file,text,style" if with_style else "file,text"
    lines = [header]
    for i in range(n):
        name = names[i] if names else f"line{i}.wav"
        target = in_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), tone(seconds_each, 220.0 + 40 * i), SR, subtype="PCM_16")
        text = f"line number {i} says something distinct"
        if i == blank_text:
            text = " "
        lines.append(f"{name},{text},Happy" if with_style else f"{name},{text}")
    (in_dir / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return in_dir


def run_vox_prep(
    monkeypatch: pytest.MonkeyPatch, in_dir: Path, out_dir: Path, speaker: str = "spk"
) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vox-prep",
            "--in",
            str(in_dir),
            "--out",
            str(out_dir),
            "--speaker",
            speaker,
        ],
    )
    return dp.main()


def run_vox_corpus_prep(
    monkeypatch: pytest.MonkeyPatch, manifest: Path, out_root: Path, speaker: str = "spk"
) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vox-corpus-prep",
            "--manifest",
            str(manifest),
            "--speaker",
            speaker,
            "--out-root",
            str(out_root),
        ],
    )
    return cp.main()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_intake_produces_the_manifest_idx_prep_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """The whole chain: metadata.csv -> manifest.jsonl -> manifest_clean.csv -> rows."""
    in_dir = build_corpus(tmp_path, with_style=True)
    prepared = tmp_path / "prepared"

    assert run_vox_prep(monkeypatch, in_dir, tmp_path / "clean") == 0
    jsonl = tmp_path / "clean" / "manifest.jsonl"
    assert jsonl.is_file()
    assert run_vox_corpus_prep(monkeypatch, jsonl, prepared) == 0

    clean = prepared / "manifest_clean.csv"
    assert clean.is_file()
    rows = read_manifest(clean)
    assert len(rows) == 6
    assert {r["style"] for r in rows} == {"Happy"}
    assert {r["source"] for r in rows} == {"metadata"}
    assert all(r["kept"] == "1" for r in rows)

    # The consumer's own loader, against the WAVs the prep wrote.
    loaded = idx_rows.load_manifest(clean, prepared / "wavs")
    assert len(loaded) == 6
    assert all(row["wav"].is_file() for row in loaded)
    assert {row["style"] for row in loaded} == {"Happy"}

    # The join pass is the documented use of --join-widths, and it reads each id's
    # numeric suffix, so ids the intake emits have to carry one.
    windows = idx_rows.join_windows(loaded, (2,))
    assert windows, "row order has to survive into joinable windows"
    assert [len(w) for w in windows] == [2, 2, 2]


def test_intake_numbers_clips_so_two_same_named_sources_both_survive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """A corpus assembled from several directories repeats basenames.

    Naming output after the source stem puts both in one WAV, and the loser of
    that write is a clip that trains on the other's transcript.
    """
    in_dir = build_corpus(tmp_path, with_style=True, n=2, names=["a/x.wav", "b/x.wav"])
    out = tmp_path / "clean"
    assert run_vox_prep(monkeypatch, in_dir, out) == 0

    wavs = sorted(p.name for p in (out / "wavs").iterdir())
    assert wavs == ["spk_00001.wav", "spk_00002.wav"]
    rows = read_manifest(out / "manifest.csv")
    assert [Path(r["src_path"]).name for r in rows] == ["x.wav", "x.wav"]
    assert [Path(r["src_path"]).parent.name for r in rows] == ["a", "b"]


def test_intake_drops_a_blank_transcript_and_leaves_an_id_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """A row with no text has nothing to train on, and its number is a gap.

    The gap is what stops `--join-widths` gluing speech across the hole.
    """
    in_dir = build_corpus(tmp_path, with_style=True, n=4, blank_text=1)
    out = tmp_path / "clean"
    assert run_vox_prep(monkeypatch, in_dir, out) == 0

    dropped = [r for r in read_manifest(out / "manifest.csv") if r["kept"] == "0"]
    assert [r["drop_reason"] for r in dropped] == ["empty_transcript"]
    wavs = sorted(p.name for p in (out / "wavs").iterdir())
    assert wavs == ["spk_00001.wav", "spk_00003.wav", "spk_00004.wav"]


def test_intake_marks_asr_segments_as_asr_in_the_jsonl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """A split segment's transcript came from the transcriber, not metadata.csv.

    The join pass refuses to glue across a source boundary, so a segment recorded
    as metadata would join under a transcript that never covered it.
    """

    class FakeTranscriber:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.cache_path = tmp_path / "_asr_cache.json"

        def transcribe(self, wav_path: Path) -> str:
            return "transcribed segment"

        def save(self) -> None:
            pass

    monkeypatch.setattr(dp, "_asr_available", lambda: True)
    monkeypatch.setattr(dp, "Transcriber", FakeTranscriber)
    monkeypatch.setattr(dp, "_split_long", lambda y, sr: [y[: len(y) // 2], y[len(y) // 2 :]])
    in_dir = build_corpus(tmp_path, with_style=True, n=1, seconds_each=20.0)
    out = tmp_path / "clean"
    assert run_vox_prep(monkeypatch, in_dir, out) == 0

    rows: list[dict[str, Any]] = [
        json.loads(ln)
        for ln in out.joinpath("manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["source"] for r in rows] == ["asr", "asr"]
    assert [r["id"] for r in rows] == ["spk_00001", "spk_00002"]
    assert all(r["transcription"] == "transcribed segment" for r in rows)


def test_intake_without_a_style_column_yields_one_default_style(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """No style column: one class, named, so the emotion pairing has something.

    An empty label would make every clip its own class and leave every clip its
    own emotion reference.
    """
    in_dir = build_corpus(tmp_path, with_style=False)
    prepared = tmp_path / "prepared"

    assert run_vox_prep(monkeypatch, in_dir, tmp_path / "clean") == 0
    assert run_vox_corpus_prep(monkeypatch, tmp_path / "clean" / "manifest.jsonl", prepared) == 0

    rows = read_manifest(prepared / "manifest_clean.csv")
    assert len(rows) == 6
    assert {r["style"] for r in rows} == {dp.DEFAULT_STYLE}
    # Two clips, one style, so the rare-style filter would have dropped the lot.
    assert all(r["kept"] == "1" for r in rows)


def test_intake_carries_the_style_labels_through_to_the_jsonl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    in_dir = build_corpus(tmp_path, with_style=True)
    assert run_vox_prep(monkeypatch, in_dir, tmp_path / "clean") == 0

    rows: list[dict[str, Any]] = [
        json.loads(ln)
        for ln in (tmp_path / "clean" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 6
    assert {r["style"] for r in rows} == {"Happy"}
    assert all(r["file"].startswith("wavs/") for r in rows)
    assert all((tmp_path / "clean" / r["file"]).is_file() for r in rows)


def test_intake_drops_a_listed_file_and_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """--skip is how a user excludes a clip the metadata.csv calls speech."""
    in_dir = build_corpus(tmp_path, with_style=True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["vox-prep", "--in", str(in_dir), "--out", str(tmp_path / "clean"), "--skip", "line0.wav"],
    )
    assert dp.main() == 0

    rows = [
        json.loads(ln)
        for ln in (tmp_path / "clean" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 5
    # --skip drops the row before it is numbered, so no gap is left for speech
    # that was never in the corpus.
    assert [r["id"] for r in rows] == [f"myaudio_{i:05d}" for i in range(1, 6)]


def test_intake_keeps_one_clip_when_a_file_is_listed_twice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None, capsys
) -> None:
    """A repeated metadata.csv row is a bookkeeping slip, not a second clip.

    Both rows become clips, so the same audio trains twice under two ids and the
    duplicate's text wins the transcript it was never labelled with.
    """
    in_dir = build_corpus(tmp_path, with_style=True, n=3)
    csv_path = in_dir / "metadata.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    csv_path.write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")

    out = tmp_path / "clean"
    assert run_vox_prep(monkeypatch, in_dir, out) == 0

    rows = [
        json.loads(ln)
        for ln in out.joinpath("manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3
    assert [r["id"] for r in rows] == [f"spk_{i:05d}" for i in range(1, 4)]
    assert "1 repeated row" in capsys.readouterr().out


def test_intake_drops_a_row_naming_a_path_outside_the_input_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """`in_dir / "/abs.wav"` is `/abs.wav`, so the join escapes by default.

    vox-prep writes `wavs/<name>.wav` rows, so an escaping row is hand-written or
    mangled, and honouring it trains on audio the corpus directory does not own.
    """
    in_dir = build_corpus(
        tmp_path,
        with_style=True,
        n=3,
        names=["line0.wav", str(tmp_path / "absolute.wav"), "sub/../escaped.wav"],
    )
    out = tmp_path / "clean"
    assert run_vox_prep(monkeypatch, in_dir, out) == 0

    rows = read_manifest(out / "manifest.csv")
    assert [(r["kept"], r["drop_reason"]) for r in rows] == [
        ("1", ""),
        ("0", "outside_input_dir"),
        ("0", "outside_input_dir"),
    ]
    assert sorted(p.name for p in (out / "wavs").iterdir()) == ["spk_00001.wav"]


def test_intake_counts_one_clip_when_one_file_is_listed_twice_under_two_spellings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None, capsys
) -> None:
    """`a.wav` and `./a.wav` are one file, so they are one clip.

    Comparing the raw string makes them two rows, and the same audio trains twice
    under two ids.
    """
    in_dir = build_corpus(tmp_path, with_style=True, n=3, names=["a.wav", "./a.wav", "b.wav"])
    out = tmp_path / "clean"
    assert run_vox_prep(monkeypatch, in_dir, out) == 0

    rows = [
        json.loads(ln)
        for ln in out.joinpath("manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert "1 repeated row" in capsys.readouterr().out


def test_intake_skip_matches_a_path_written_another_way(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None
) -> None:
    """`--skip ./a.wav` excludes the row that says `a.wav`."""
    in_dir = build_corpus(tmp_path, with_style=True, n=2, names=["a.wav", "b.wav"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vox-prep",
            "--in",
            str(in_dir),
            "--out",
            str(tmp_path / "clean"),
            "--skip",
            "./a.wav",
        ],
    )
    assert dp.main() == 0

    rows = [
        json.loads(ln)
        for ln in (tmp_path / "clean" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1


def test_intake_reports_the_next_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, silent_audio: None, capsys
) -> None:
    """The hint has to name the tool that actually consumes the output."""
    in_dir = build_corpus(tmp_path, with_style=True)
    assert run_vox_prep(monkeypatch, in_dir, tmp_path / "clean") == 0

    printed = capsys.readouterr().out
    assert "vox-corpus-prep" in printed
    assert str(tmp_path / "clean" / "manifest.jsonl") in printed
