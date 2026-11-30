"""Per-file processing: which clips are kept, and where their transcript came from.

The audio libraries are stubbed; what is being tested is the routing. A file
under the ceiling keeps its metadata.csv transcript; a longer one is split and
its segments fall back to ASR, because the CSV transcript covers the whole file
and cannot be attributed to any one segment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vox_train import dataset_prep as dp

SR = dp.TARGET_SR


@pytest.fixture
def passthrough_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise resampling, trimming and loudness normalisation."""
    monkeypatch.setattr(dp, "_resample", lambda y, sr_in, sr_out: y)
    monkeypatch.setattr(dp, "_trim", lambda y: y)
    monkeypatch.setattr(dp, "loudness_normalize", lambda y, sr: y)


class FakeAsr:
    def __init__(self, text: str = "セグメント") -> None:
        self.text = text
        self.seen: list[str] = []

    def transcribe(self, path: Path) -> str:
        self.seen.append(path.name)
        return self.text


def tone(seconds: float) -> np.ndarray:
    t = np.linspace(0, seconds, int(SR * seconds), endpoint=False, dtype=np.float32)
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    duration: float,
    *,
    segments: list[float] | None = None,
    asr_text: str = "セグメント",
    split: bool = True,
    style: str | None = "Happy",
    text: str | None = None,
    noise: str | None = None,
    ids: dp.ClipIds | None = None,
) -> tuple[dp.RunStats, FakeAsr, Path]:
    in_dir, wav_dir = tmp_path / "raw", tmp_path / "wavs"
    in_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(exist_ok=True)
    (in_dir / "line.ogg").touch()

    monkeypatch.setattr(dp, "_load_mono", lambda p: (tone(duration), SR))
    if segments is not None:
        monkeypatch.setattr(dp, "_split_long", lambda y, sr: [tone(s) for s in segments])

    stats, asr = dp.RunStats(), FakeAsr(asr_text)
    row = metadata_row("line.ogg", style=style)
    if text is not None:
        row["text"] = text
    if noise is not None:
        row["noise"] = noise
    dp.process_line(row, in_dir, wav_dir, stats, asr, "spk", split, ids or dp.ClipIds("spk"))
    return stats, asr, wav_dir


def metadata_row(name: str, *, style: str | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"file": name, "text": "こんにちは"}
    if style is not None:
        row["style"] = style
    return row


def test_a_short_file_keeps_its_metadata_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, asr, wav_dir = run(monkeypatch, tmp_path, 5.0)

    assert len(stats.kept) == 1
    record = stats.kept[0]
    assert record.transcript == "こんにちは"
    assert record.transcript_source == "metadata"
    assert record.duration_s == pytest.approx(5.0)
    assert record.style == "Happy"
    assert (wav_dir / "spk_00001.wav").is_file()
    assert asr.seen == []  # no ASR for a file that fits


def test_a_row_without_a_style_column_gets_the_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """A corpus with no style column still has a style, so the manifest never has
    an empty one that would make every clip its own emotion class."""
    stats, _, _ = run(monkeypatch, tmp_path, 5.0, style=None)

    assert stats.kept[0].style == dp.DEFAULT_STYLE


def test_a_noise_label_carries_through_trimmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, _, _ = run(monkeypatch, tmp_path, 5.0, noise="  music ")

    assert stats.kept[0].noise == "music"


def test_a_row_without_a_noise_column_is_clean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, _, _ = run(monkeypatch, tmp_path, 5.0)

    assert stats.kept[0].noise == ""


def test_every_segment_of_a_noisy_file_stays_noisy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """The noise is in the source recording, so splitting it does not clean it."""
    stats, _, _ = run(monkeypatch, tmp_path, 20.0, segments=[8.0, 8.0], noise="crowd")

    assert [r.noise for r in stats.kept] == ["crowd", "crowd"]


def test_an_over_length_file_is_split_and_re_transcribed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, asr, wav_dir = run(monkeypatch, tmp_path, 20.0, segments=[8.0, 8.0])

    assert len(stats.kept) == 2
    assert [r.transcript_source for r in stats.kept] == ["asr", "asr"]
    assert [r.style for r in stats.kept] == ["Happy", "Happy"]
    assert [r.transcript for r in stats.kept] == ["セグメント", "セグメント"]
    assert asr.seen == ["spk_00001.wav", "spk_00002.wav"]
    assert (wav_dir / "spk_00001.wav").is_file()
    assert [r.out_path for r in stats.kept] == [
        str(wav_dir / "spk_00001.wav"),
        str(wav_dir / "spk_00002.wav"),
    ]
    assert not (wav_dir / "line.wav").exists()


def test_a_segment_with_no_transcription_is_dropped_and_its_file_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, _, wav_dir = run(monkeypatch, tmp_path, 20.0, segments=[8.0], asr_text="")

    assert stats.kept == []
    assert stats.records[0].drop_reason == "asr_empty"
    assert not any(wav_dir.iterdir())


def test_a_short_segment_is_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, _, _ = run(monkeypatch, tmp_path, 20.0, segments=[8.0, 0.1])

    assert len(stats.kept) == 1
    assert [r.drop_reason for r in stats.records if not r.kept] == ["too_short"]


def test_splitting_off_drops_the_over_length_file_instead_of_guessing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """Without ASR there is no per-segment transcript, so the file is unusable.

    Emitting a segment under the whole file's transcript would train the model to
    say a paragraph when handed one sentence.
    """
    stats, asr, wav_dir = run(monkeypatch, tmp_path, 20.0, segments=[8.0], split=False)

    assert stats.kept == []
    assert stats.records[0].drop_reason == "over_length"
    assert asr.seen == []
    assert not any(wav_dir.iterdir())


def test_a_missing_source_is_recorded_not_raised(tmp_path: Path) -> None:
    stats = dp.RunStats()
    dp.process_line(
        metadata_row("gone.ogg"),
        tmp_path,
        tmp_path,
        stats,
        FakeAsr(),
        "spk",
        True,
        dp.ClipIds("spk"),
    )

    assert stats.kept == []
    assert stats.records[0].drop_reason == "missing_source"


def test_an_unreadable_source_is_recorded_with_its_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "line.ogg").touch()

    def boom(path: Path) -> tuple[np.ndarray, int]:
        raise RuntimeError("not audio")

    monkeypatch.setattr(dp, "_load_mono", boom)
    stats = dp.RunStats()
    dp.process_line(
        metadata_row("line.ogg"),
        tmp_path,
        tmp_path,
        stats,
        FakeAsr(),
        "spk",
        True,
        dp.ClipIds("spk"),
    )

    assert stats.records[0].drop_reason == "load_error: not audio"


def test_a_row_with_no_transcript_is_dropped_before_the_audio_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """A blank line in metadata.csv is a row that carries nothing to train on.

    It consumes its id number, so the gap marks the place in the sequence where
    the speech is missing.
    """
    ids = dp.ClipIds("spk")
    stats, _, wav_dir = run(monkeypatch, tmp_path, 5.0, text="   ", ids=ids)

    assert stats.kept == []
    assert stats.records[0].drop_reason == "empty_transcript"
    assert not any(wav_dir.iterdir())
    assert ids.n == 1

    stats, _, _ = run(monkeypatch, tmp_path, 5.0, ids=ids)

    assert stats.kept[0].out_path.endswith("spk_00002.wav")


def test_the_slug_carries_no_underscore_so_the_suffix_is_unambiguous() -> None:
    """`idx_rows.clip_number` reads the id's numeric suffix, so a slug with an
    underscore in it makes that suffix ambiguous."""
    assert dp.clip_slug("Twilight Sparkle!") == "Twilight-Sparkle"
    assert dp.clip_slug("___") == "clip"
    assert dp.clip_slug("a/b") == "a-b"
    assert dp.ClipIds(dp.clip_slug("a b")).next() == "a-b_00001"


def test_a_file_that_trims_to_nothing_is_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    stats, _, _ = run(monkeypatch, tmp_path, 0.2)

    assert stats.kept == []
    assert stats.records[0].drop_reason == "no_voice_activity"


# -- emission --------------------------------------------------------------


def test_emit_writes_16_bit_and_records_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passthrough_audio: None
) -> None:
    import soundfile as sf

    stats = dp.RunStats()
    out = tmp_path / "clip.wav"
    dp._emit(tone(2.0), out, "spk", Path("src.ogg"), "text", "metadata", "Neutral", "", stats)

    info = sf.info(str(out))
    assert info.subtype == "PCM_16"
    assert info.samplerate == SR
    record = stats.kept[0]
    assert record.rms_dbfs < 0
    assert record.peak_dbfs < 0
    assert record.duration_s == pytest.approx(2.0)


def test_emit_drops_a_clip_below_the_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passthrough_audio: None
) -> None:
    stats = dp.RunStats()
    out = tmp_path / "clip.wav"
    dp._emit(tone(0.2), out, "spk", Path("src.ogg"), "text", "metadata", "Neutral", "", stats)

    assert stats.kept == []
    assert stats.records[0].drop_reason == "too_short"
    assert not out.exists()
