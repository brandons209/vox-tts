"""Dataset prep logic: the maths and the merging rule, not the audio libraries.

`_split_long` is exercised against a stubbed librosa so the merging behaviour,
the fix that held ASR to 15% of the corpus instead of 46%, is tested directly
rather than through whatever librosa's silence detector happens to return.
"""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from vox_train import dataset_prep as dp

SR = dp.TARGET_SR


def stub_librosa(monkeypatch: pytest.MonkeyPatch, intervals: list[tuple[int, int]]) -> None:
    """Install a fake librosa whose silence splitter returns fixed intervals."""
    effects = types.SimpleNamespace(split=lambda y, top_db: np.array(intervals, dtype=int))
    monkeypatch.setitem(sys.modules, "librosa", types.SimpleNamespace(effects=effects))


def seconds(n: float) -> int:
    return int(n * SR)


# -- level maths -----------------------------------------------------------


def test_dbfs_of_full_scale_is_zero() -> None:
    assert dp._dbfs(np.ones(100, dtype=np.float32), "peak") == pytest.approx(0.0)


def test_dbfs_of_half_amplitude_is_about_minus_six() -> None:
    assert dp._dbfs(np.full(100, 0.5, dtype=np.float32), "peak") == pytest.approx(-6.02, abs=0.01)


def test_rms_of_a_sine_is_about_three_db_below_its_peak() -> None:
    t = np.linspace(0, 1, SR, endpoint=False, dtype=np.float32)
    sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    assert dp._dbfs(sine, "rms") == pytest.approx(-3.01, abs=0.05)


def test_silence_is_floored_rather_than_negative_infinity() -> None:
    assert dp._dbfs(np.zeros(100, dtype=np.float32)) == pytest.approx(-200.0)


# -- splitting -------------------------------------------------------------


def test_short_lines_are_not_split(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_librosa(monkeypatch, [(0, seconds(5))])
    segments = dp._split_long(np.zeros(seconds(5), dtype=np.float32), SR)
    assert len(segments) == 1


def test_adjacent_intervals_merge_up_to_the_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nine speech bursts in a 20 s line become 2 segments, not 9."""
    intervals = [(seconds(i * 2.2), seconds(i * 2.2 + 2.0)) for i in range(9)]
    stub_librosa(monkeypatch, intervals)

    segments = dp._split_long(np.zeros(seconds(20), dtype=np.float32), SR)

    assert len(segments) == 2
    assert all(len(s) / SR <= dp.MAX_WHOLE_S for s in segments)


def test_merging_keeps_the_silence_between_bursts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pacing survives because a merged span runs start-to-end, gaps included."""
    stub_librosa(monkeypatch, [(0, seconds(2)), (seconds(4), seconds(6))])
    segments = dp._split_long(np.zeros(seconds(8), dtype=np.float32), SR)
    assert len(segments) == 1
    assert len(segments[0]) == seconds(6)


def test_continuous_speech_over_the_ceiling_is_hard_chunked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No usable pause, so the ceiling has to be enforced by cutting."""
    stub_librosa(monkeypatch, [(0, seconds(30))])
    segments = dp._split_long(np.zeros(seconds(30), dtype=np.float32), SR)
    assert len(segments) == 3  # 14 + 14 + 2
    assert all(len(s) / SR <= dp.MAX_WHOLE_S for s in segments)


def test_fragments_below_the_minimum_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_librosa(monkeypatch, [(0, seconds(0.2)), (seconds(5), seconds(7))])
    segments = dp._split_long(np.zeros(seconds(8), dtype=np.float32), SR)
    assert all(len(s) / SR >= dp.MIN_CLIP_S for s in segments)


def test_no_detected_speech_yields_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_librosa(monkeypatch, [])
    assert dp._split_long(np.zeros(seconds(5), dtype=np.float32), SR) == []


# -- run bookkeeping -------------------------------------------------------


def record(duration: float, kept: bool = True) -> dp.ClipRecord:
    return dp.ClipRecord("S059", "src.ogg", "out.wav", duration, -20.0, -1.0, kept=kept)


def test_stats_count_only_kept_clips() -> None:
    stats = dp.RunStats(records=[record(60.0), record(30.0), record(999.0, kept=False)])
    assert len(stats.kept) == 2
    assert stats.total_minutes == pytest.approx(1.5)


def test_empty_run_has_no_duration() -> None:
    assert dp.RunStats().total_minutes == 0.0


def test_manifest_has_a_row_per_clip_kept_or_not(tmp_path: Path) -> None:
    stats = dp.RunStats(
        records=[
            dp.ClipRecord("spk", "a.ogg", "a.wav", 3.0, -20.0, -1.0, "こんにちは", "metadata"),
            dp.ClipRecord("spk", "b.ogg", "", 0.1, 0.0, 0.0, kept=False, drop_reason="too_short"),
        ]
    )

    path = dp.write_manifest(stats, tmp_path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))

    assert len(rows) == 2
    assert rows[0]["transcript"] == "こんにちは"
    assert rows[0]["transcript_source"] == "metadata"
    assert rows[0]["kept"] == "1"
    assert rows[1]["kept"] == "0"
    assert rows[1]["drop_reason"] == "too_short"


# -- the JSONL handed to vox-corpus-prep -------------------------------------


def clip(out_path: str, transcript: str, style: str, kept: bool = True) -> dp.ClipRecord:
    return dp.ClipRecord(
        "spk",
        f"raw/{Path(out_path).name}",
        out_path,
        3.0,
        -20.0,
        -1.0,
        transcript=transcript,
        transcript_source="metadata",
        kept=kept,
        style=style,
    )


def test_jsonl_holds_the_columns_the_consumer_reads(tmp_path: Path) -> None:
    """`file` is relative to the manifest, so the pair travels as one directory."""
    stats = dp.RunStats(records=[clip("out/wavs/c1.wav", "first", "Happy")])

    path = dp.write_jsonl(stats, tmp_path)
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]

    assert len(rows) == 1
    row = rows[0]
    assert set(row) == set(dp.JSONL_COLS)
    assert row["id"] == "c1"
    assert row["file"] == "wavs/c1.wav"
    assert row["transcription"] == "first"
    assert row["style"] == "Happy"
    assert row["noise"] == ""
    assert row["source"] == "metadata"


def test_jsonl_carries_the_noise_label(tmp_path: Path) -> None:
    """vox-corpus-prep reads `noise` to keep a clip out of the clean manifest."""
    record = clip("out/wavs/c1.wav", "first", "Happy")
    record.noise = "music"

    path = dp.write_jsonl(dp.RunStats(records=[record]), tmp_path)

    assert json.loads(path.read_text(encoding="utf-8"))["noise"] == "music"


def test_jsonl_skips_dropped_clips(tmp_path: Path) -> None:
    stats = dp.RunStats(
        records=[
            clip("out/wavs/c1.wav", "kept", "Happy"),
            clip("", "dropped", "Happy", kept=False),
        ]
    )

    rows = [json.loads(ln) for ln in dp.write_jsonl(stats, tmp_path).read_text().splitlines()]

    assert [r["id"] for r in rows] == ["c1"]


def test_jsonl_writes_unicode_verbatim(tmp_path: Path) -> None:
    """An escaped corpus is unreadable to a human checking the intake."""
    stats = dp.RunStats(records=[clip("out/wavs/c1.wav", "こんにちは", "Neutral")])

    assert "こんにちは" in dp.write_jsonl(stats, tmp_path).read_text(encoding="utf-8")


# -- metadata.csv -----------------------------------------------------------


def test_read_metadata_accepts_the_minimal_header(tmp_path: Path) -> None:
    path = tmp_path / "metadata.csv"
    path.write_text("file,text\na.wav,hello\n", encoding="utf-8")

    rows = dp.read_metadata(path)

    assert rows == [{"file": "a.wav", "text": "hello"}]


def test_read_metadata_accepts_a_utf8_bom(tmp_path: Path) -> None:
    """Excel saves metadata.csv with a BOM, which would prefix the first header.

    With a plain utf-8 read the header is "file" and the file is rejected for
    missing a column it plainly has.
    """
    path = tmp_path / "metadata.csv"
    path.write_bytes("file,text\na.wav,hello\n".encode("utf-8-sig"))

    rows = dp.read_metadata(path)

    assert rows == [{"file": "a.wav", "text": "hello"}]


def test_read_metadata_accepts_noise_labels(tmp_path: Path) -> None:
    path = tmp_path / "metadata.csv"
    path.write_text("file,text,noise\na.wav,hello,\nb.wav,hi,Very Noisy\n", encoding="utf-8")

    rows = dp.read_metadata(path)

    assert [r["noise"] for r in rows] == ["", "Very Noisy"]


@pytest.mark.parametrize("value", ["no", "0", "False", " clean ", "NONE"])
def test_read_metadata_refuses_noise_spelled_as_clean(tmp_path: Path, value: str) -> None:
    """Any text marks a clip noisy, so a column of `no` would empty the clean tier
    without a word."""
    path = tmp_path / "metadata.csv"
    path.write_text(f"file,text,noise\na.wav,hello,\nb.wav,hi,{value}\n", encoding="utf-8")

    with pytest.raises(SystemExit, match=r"row 2 \(b\.wav"):
        dp.read_metadata(path)


def test_read_metadata_names_the_column_it_needs(tmp_path: Path) -> None:
    """A header typo is the likeliest intake failure, so name the missing column."""
    path = tmp_path / "metadata.csv"
    path.write_text("filename,speech\na.wav,hello\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="file"):
        dp.read_metadata(path)


def test_read_metadata_matches_header_names_case_insensitively(
    tmp_path: Path,
) -> None:
    """`File,Text,Style` is a normal thing to type.

    Matching the raw names instead would drop the style column without a word,
    and every clip would be labelled with the default style.
    """
    path = tmp_path / "metadata.csv"
    path.write_text("File,Text,Style\na.wav,hello,Excited\n", encoding="utf-8")

    rows = dp.read_metadata(path)

    assert rows == [{"file": "a.wav", "text": "hello", "style": "Excited"}]


def test_read_metadata_refuses_columns_that_collide_when_lowercased(
    tmp_path: Path,
) -> None:
    """`text` and `Text` cannot both be the transcript, so say so up front."""
    path = tmp_path / "metadata.csv"
    path.write_text("file,text,Text\na.wav,hello,goodbye\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="text"):
        dp.read_metadata(path)


def test_read_metadata_rejects_a_header_only_file(tmp_path: Path) -> None:
    path = tmp_path / "metadata.csv"
    path.write_text("file,text\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="no data rows"):
        dp.read_metadata(path)


def test_asr_is_reported_unavailable_when_faster_whisper_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The base install has no ASR, so the intake must know and say so."""
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert not dp._asr_available()


# -- transcript cache ------------------------------------------------------


class FakeModel:
    def __init__(self, text: str | None) -> None:
        self.text = text

    def transcribe(self, path: str, **kwargs: object) -> tuple[list[object], None]:
        if self.text is None:
            raise RuntimeError("CUDA backend unusable")
        return [types.SimpleNamespace(text=self.text)], None


def transcriber(tmp_path: Path, text: str | None) -> dp.Transcriber:
    t = dp.Transcriber(tmp_path / "cache.json")
    t._model = FakeModel(text)
    return t


def test_a_successful_transcription_is_cached(tmp_path: Path) -> None:
    t = transcriber(tmp_path, "こんにちは")
    assert t.transcribe(Path("clip.wav")) == "こんにちは"
    assert t.cache == {"clip.wav": "こんにちは"}


def test_a_failed_transcription_is_never_cached(tmp_path: Path) -> None:
    """Caching a failure poisons every re-run, silently and permanently."""
    t = transcriber(tmp_path, None)
    assert t.transcribe(Path("clip.wav")) == ""
    assert t.cache == {}


def test_an_empty_result_is_never_cached(tmp_path: Path) -> None:
    t = transcriber(tmp_path, "   ")
    assert t.transcribe(Path("clip.wav")) == ""
    assert t.cache == {}


def test_a_cached_entry_short_circuits_the_model(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"clip.wav": "cached"}), encoding="utf-8")
    t = dp.Transcriber(cache)  # no model attached: loading it would fail
    assert t.transcribe(Path("clip.wav")) == "cached"


def test_saving_an_empty_cache_writes_nothing(tmp_path: Path) -> None:
    t = dp.Transcriber(tmp_path / "cache.json")
    t.save()
    assert not (tmp_path / "cache.json").exists()


def test_the_cache_round_trips_unicode(tmp_path: Path) -> None:
    t = transcriber(tmp_path, "騎士としての心得")
    t.transcribe(Path("clip.wav"))
    t.save()

    reloaded = dp.Transcriber(tmp_path / "cache.json")
    assert reloaded.cache["clip.wav"] == "騎士としての心得"
