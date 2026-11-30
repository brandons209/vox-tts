"""Corpus row handling for the IndexTTS pipeline.

The join rule is the load-bearing part: it assumes clip ids are assigned in
episode order and run contiguously, so an exact `+1` step between two *kept*
clips also proves nothing was dropped between them. These tests pin the
consequences of that assumption rather than the assumption itself.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from vox_train import idx_rows

COLUMNS = [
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
    "style",
    "noise",
    "split",
    "source",
]


def write_manifest(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            full = dict.fromkeys(COLUMNS, "")
            full.update(row)
            writer.writerow(full)
    return path


def manifest_row(num: int, **over) -> dict:
    row = {
        "out_path": f"/somewhere/else/wavs/pinkie-pie_{num:05d}.wav",
        "duration_s": "2.0",
        "transcript": f"line {num}",
        "kept": "1",
        "style": "Neutral",
        "split": "train",
        "source": "fim:s1e1",
    }
    row.update(over)
    return row


def rows(*specs) -> list[dict]:
    """`(num, **over)` tuples -> loader-shaped rows, without touching disk."""
    out = []
    for num, over in specs:
        raw = manifest_row(num, **over)
        out.append(
            {
                "id": f"pinkie-pie_{num:05d}",
                "wav": Path(raw["out_path"]),
                "transcript": raw["transcript"],
                "style": raw["style"],
                "split": raw["split"],
                "source": raw["source"],
                "duration_s": float(raw["duration_s"]),
            }
        )
    return out


# -- clip_number ------------------------------------------------------------


def test_clip_number_reads_the_numeric_suffix():
    assert idx_rows.clip_number("pinkie-pie_00042") == 42


def test_clip_number_rejects_an_id_without_one():
    with pytest.raises(ValueError, match="does not end in"):
        idx_rows.clip_number("pinkie-pie")


# -- load_manifest ----------------------------------------------------------


def test_load_manifest_remaps_onto_the_local_corpus(tmp_path):
    """The manifest records absolutes from the build machine; only the basename survives."""
    path = write_manifest(tmp_path / "m.csv", [manifest_row(4)])
    loaded = idx_rows.load_manifest(path, Path("/box/wavs"))
    assert loaded[0]["wav"] == Path("/box/wavs/pinkie-pie_00004.wav")
    assert loaded[0]["id"] == "pinkie-pie_00004"


def test_load_manifest_drops_rejected_clips(tmp_path):
    path = write_manifest(
        tmp_path / "m.csv",
        [manifest_row(1), manifest_row(2, kept="0", drop_reason="too_short")],
    )
    loaded = idx_rows.load_manifest(path, Path("/box/wavs"))
    assert [r["id"] for r in loaded] == ["pinkie-pie_00001"]


def test_load_manifest_carries_the_columns_joining_needs(tmp_path):
    path = write_manifest(tmp_path / "m.csv", [manifest_row(1, source="fim:s2e14", split="val")])
    row = idx_rows.load_manifest(path, Path("/box/wavs"))[0]
    assert row["source"] == "fim:s2e14"
    assert row["split"] == "val"
    assert row["duration_s"] == 2.0


# -- pick_references --------------------------------------------------------


def test_pick_references_never_points_a_clip_at_itself():
    corpus = rows(*[(i, {}) for i in range(1, 12)])
    picks = idx_rows.pick_references(corpus, seed=1337)
    for row in corpus:
        assert picks[row["id"]]["emo_ref_id"] != row["id"]
        assert picks[row["id"]]["spk_ref_id"] != row["id"]


def test_pick_references_is_reproducible_from_the_seed():
    corpus = rows(*[(i, {}) for i in range(1, 12)])
    assert idx_rows.pick_references(corpus, 1337) == idx_rows.pick_references(corpus, 1337)
    assert idx_rows.pick_references(corpus, 1337) != idx_rows.pick_references(corpus, 7)


def test_pick_references_draws_the_emotion_reference_from_the_same_style():
    corpus = rows(
        (1, {"style": "Happy"}),
        (2, {"style": "Happy"}),
        (3, {"style": "Smug"}),
        (4, {"style": "Smug"}),
    )
    picks = idx_rows.pick_references(corpus, 1337)
    by_id = {r["id"]: r["style"] for r in corpus}
    for row in corpus:
        assert by_id[picks[row["id"]]["emo_ref_id"]] == row["style"]


def test_pick_references_falls_back_to_itself_with_no_same_style_partner():
    """Flagged rather than silently substituted, so the row count is auditable."""
    corpus = rows((1, {"style": "Happy"}), (2, {"style": "Smug"}))
    picks = idx_rows.pick_references(corpus, 1337)
    assert picks["pinkie-pie_00001"]["emo_ref_fallback"] is True
    assert picks["pinkie-pie_00001"]["emo_ref_id"] == "pinkie-pie_00001"


def test_pick_references_ignores_clips_outside_the_reference_window():
    """A 20 s clip is a bad emotion reference however well its style matches."""
    corpus = rows(
        (1, {"style": "Happy"}),
        (2, {"style": "Happy", "duration_s": "20.0"}),
    )
    picks = idx_rows.pick_references(corpus, 1337)
    assert picks["pinkie-pie_00002"]["emo_ref_id"] == "pinkie-pie_00001"
    assert picks["pinkie-pie_00001"]["emo_ref_fallback"] is True


# -- contiguous_runs --------------------------------------------------------


def test_contiguous_runs_breaks_on_a_missing_id():
    """A dropped clip breaks the id step, which is what makes the rule safe."""
    corpus = rows((1, {}), (2, {}), (4, {}), (5, {}))
    runs = idx_rows.contiguous_runs(corpus)
    assert [[idx_rows.clip_number(r["id"]) for r in run] for run in runs] == [[1, 2], [4, 5]]


def test_contiguous_runs_breaks_on_a_source_change():
    """One episode's ids are scattered; requiring the same source rejects it."""
    corpus = rows((1, {}), (2, {"source": "fim:s2e3"}), (3, {}))
    runs = idx_rows.contiguous_runs(corpus)
    assert [len(run) for run in runs] == [1, 1, 1]


def test_contiguous_runs_sorts_before_grouping():
    corpus = rows((3, {}), (1, {}), (2, {}))
    assert [len(run) for run in idx_rows.contiguous_runs(corpus)] == [3]


# -- join_windows / joined_row ----------------------------------------------


def test_join_windows_are_non_overlapping_per_width():
    corpus = rows(*[(i, {}) for i in range(1, 8)])
    windows = idx_rows.join_windows(corpus, (2,))
    starts = [idx_rows.clip_number(w[0]["id"]) for w in windows]
    assert starts == [1, 3, 5]


def test_join_windows_reuses_the_same_audio_across_widths():
    """Widths are a length curriculum, not extra data; overlap is the point."""
    corpus = rows(*[(i, {}) for i in range(1, 7)])
    widths = idx_rows.join_windows(corpus, (2, 3))
    assert sorted(len(w) for w in widths) == [2, 2, 2, 3, 3]


def test_join_windows_drops_a_window_spanning_both_splits():
    """Either assignment would leak the validation clip into training."""
    corpus = rows((1, {}), (2, {"split": "val"}), (3, {}), (4, {}))
    windows = idx_rows.join_windows(corpus, (2,))
    assert [idx_rows.clip_number(w[0]["id"]) for w in windows] == [3]


def test_join_windows_rejects_a_width_that_is_not_a_join():
    with pytest.raises(ValueError, match="not a join"):
        idx_rows.join_windows(rows((1, {})), (1,))


def test_joined_row_concatenates_transcripts_and_counts_the_gaps():
    window = rows((1, {"transcript": "hello "}), (2, {"transcript": " there"}))
    row = idx_rows.joined_row(window, gap_s=0.2)
    assert row["transcript"] == "hello there"
    # Two 2 s clips plus one 200 ms gap.
    assert row["duration_s"] == pytest.approx(4.2)
    assert row["id"] == "join2__pinkie-pie_00001"
    assert row["wav"] == [w["wav"] for w in window]
    assert row["split"] == "train"


def test_duplicate_clip_ids_are_rejected(tmp_path: Path) -> None:
    """Ids key the reference picks and every feature file, so a collision is
    silent data corruption: one clip's audio trained against another's
    transcript, and a row dropped without any printed count changing."""
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "out_path,transcript,style,split,source,duration_s,kept\n"
        "/a/clip_00001.wav,one,Happy,train,ep1,3.0,1\n"
        "/b/clip_00001.wav,two,Happy,train,ep2,3.0,1\n"
    )
    with pytest.raises(ValueError, match="duplicate clip ids"):
        idx_rows.load_manifest(manifest, tmp_path)


def test_a_manifest_with_unique_ids_still_loads(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "out_path,transcript,style,split,source,duration_s,kept\n"
        "/a/clip_00001.wav,one,Happy,train,ep1,3.0,1\n"
        "/a/clip_00002.wav,two,Happy,train,ep1,3.0,1\n"
        "/a/clip_00003.wav,three,Happy,train,ep1,3.0,0\n"
    )
    rows = idx_rows.load_manifest(manifest, tmp_path)
    assert [r["id"] for r in rows] == ["clip_00001", "clip_00002"]
