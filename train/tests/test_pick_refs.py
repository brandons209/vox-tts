"""Ref shortlist: speaker window, thin-pool skipping, slug derivation, index kinds.

`main` is driven end to end on tiny real WAVs written with soundfile under
tmp_path; `data_dir` is sandboxed so a forgotten flag can never touch the
real corpus.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from vox_train import pick_refs as pr

SR = 24_000


@pytest.fixture(autouse=True)
def sandboxed_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point `data_dir` at tmp_path for every test in this module.

    `main` falls back to `data_dir()` for the default output root, so a test
    that forgets `--out-dir` writes into the real data tree. Autouse makes it
    structurally impossible rather than a thing each test has to remember.
    """
    monkeypatch.setattr(pr, "data_dir", lambda: tmp_path / "data")


def tone(seconds: float) -> np.ndarray:
    t = np.linspace(0, seconds, int(SR * seconds), endpoint=False, dtype=np.float32)
    return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def row(i: int, style: str, duration_s: float, **overrides: Any) -> dict[str, Any]:
    r: dict[str, Any] = {
        "speaker": "spk",
        "src_path": f"data/corpus/spk/clips/c{i}.wav",
        "out_path": f"clips/c{i}.wav",
        "duration_s": f"{duration_s:.3f}",
        "rms_dbfs": "-24.00",
        "peak_dbfs": "-8.00",
        "transcript": f"text {i}",
        "transcript_source": "dataset",
        "kept": "1",
        "drop_reason": "",
        "style": style,
        "noise": "",
        "split": "train",
        "source": "test",
    }
    r.update(overrides)
    return r


def build_corpus(tmp_path: Path, rows: list[dict]) -> Path:
    """Write manifest_clean.csv plus one real WAV per row under prepared/spk/."""
    prep = tmp_path / "data" / "prepared" / "spk"
    clips = prep / "clips"
    clips.mkdir(parents=True)
    for r in rows:
        rel = r["out_path"]
        dest = prep / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), tone(float(r["duration_s"])), SR)
        r["out_path"] = str(dest)
    header = (
        "speaker,src_path,out_path,duration_s,rms_dbfs,peak_dbfs,transcript,"
        "transcript_source,kept,drop_reason,style,noise,split,source"
    )
    lines = [header]
    for r in rows:
        lines.append(",".join(f'"{v}"' if "," in str(v) else str(v) for v in r.values()))
    manifest = prep / "manifest_clean.csv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def run_main(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> tuple[int, str, str]:
    out, err = _Capture(), _Capture()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", err)
    monkeypatch.setattr("sys.argv", ["vox-pick-refs", *argv])
    rc = pr.main()
    return rc, out.text(), err.text()


class _Capture:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, s: str) -> int:
        self.lines.append(s)
        return len(s)

    def flush(self) -> None:
        pass

    def text(self) -> str:
        return "".join(self.lines)


def read_index(out_dir: Path) -> list[dict]:
    with open(out_dir / "candidates.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# -- speaker candidates --------------------------------------------------------


def test_speaker_candidates_neutral_only_in_window_longest_first_capped_at_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Five Neutral clips in the window; only the top 3 by duration are exported.
    rows = [
        row(0, "Neutral", 4.0),  # 4th longest, excluded by the cap
        row(1, "Neutral", 9.5),
        row(2, "Neutral", 6.0),
        row(3, "Neutral", 3.5),  # shortest in-window, excluded by the cap
        row(4, "Neutral", 8.0),
        row(5, "Neutral", 2.5),  # below the speaker window
        row(6, "Neutral", 12.0),  # above the speaker window
        row(7, "Happy", 5.0),  # not Neutral
    ]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    spk_dir = out_dir / "speaker_candidates"
    names = sorted(p.name for p in spk_dir.iterdir())
    assert names == [
        "neutral__06.0s__c2__text-2.wav",
        "neutral__08.0s__c4__text-4.wav",
        "neutral__09.5s__c1__text-1.wav",
    ]
    indexed = [r for r in read_index(out_dir) if r["kind"] == "speaker"]
    assert [r["id"] for r in indexed] == ["c1", "c4", "c2"]  # longest first


def test_speaker_window_bounds_are_inclusive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [row(i, "Neutral", d) for i, d in enumerate((3.0, 10.0, 2.9, 10.1))]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    spk = [r for r in read_index(out_dir) if r["kind"] == "speaker"]
    assert sorted(r["id"] for r in spk) == ["c0", "c1"]


def test_speaker_warning_when_fewer_than_three_in_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [row(0, "Neutral", 4.0), row(1, "Neutral", 8.0)]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, out, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    assert "[warn]" in out
    assert len(list((out_dir / "speaker_candidates").iterdir())) == 2


def test_no_speaker_reference_in_window_fails_after_exporting_what_it_can(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A thin emotion pool costs one voice; no speaker reference costs the bundle.

    The emotion candidates are still written, because they are worth having and
    because the printed table is how you find out what the corpus does hold.
    """
    rows = [
        row(0, "Neutral", 2.0),  # under the 3 s speaker floor
        row(1, "Neutral", 11.0),  # over the 10 s ceiling
        row(2, "Happy", 3.0),
        row(3, "Happy", 4.0),
        row(4, "Happy", 5.0),
    ]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, err = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 1
    assert "no Neutral clip" in err
    assert not list((out_dir / "speaker_candidates").iterdir())
    assert len(list((out_dir / "candidates").iterdir())) == 3
    assert any(r["style"] == "Happy" for r in read_index(out_dir))


# -- thin pools ----------------------------------------------------------------


def test_style_below_min_pool_is_skipped_and_exports_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        row(0, "Smug", 3.0),
        row(1, "Smug", 4.0),  # only 2 in-window Smug clips
        row(2, "Smug", 9.0),  # outside the emotion window
        row(3, "Happy", 3.0),
        row(4, "Happy", 4.0),
        row(5, "Happy", 5.0),
        row(6, "Neutral", 5.0),  # speaker reference, so the run has one
    ]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, out, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    assert "[skip] Smug" in out
    cand = list((out_dir / "candidates").iterdir())
    assert all("smug" not in p.name for p in cand)
    assert not any(r["style"] == "Smug" for r in read_index(out_dir))
    assert "skipped" in out


def test_style_with_enough_clips_exports_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [row(i, "Happy", 2.0 + i) for i in range(5)]
    rows.append(row(9, "Neutral", 5.0))  # speaker reference, so the run has one
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, out, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    cand = sorted(p.name for p in (out_dir / "candidates").iterdir())
    assert len(cand) == 5  # --top defaults to 5
    assert all(name.startswith("happy__") for name in cand)


# -- style labels in filenames ---------------------------------------------------


def test_a_style_label_cannot_put_the_audition_outside_the_output_dir() -> None:
    """The label goes into a filename, so a separator in it is a path.

    `happy/excited` asks for a `happy` directory that does not exist, and an
    absolute label moves the file wherever the corpus says.
    """
    for style in ("happy/excited", "/etc/x", "..", "a\\b"):
        name = pr.audition_name(style, 3.0, "c0", "text")
        assert "/" not in name and "\\" not in name, style
        assert name.endswith("__c0__text.wav"), style


def test_an_ordinary_style_label_is_unchanged_by_the_sanitizing() -> None:
    assert pr.audition_name("Happy", 3.0, "c0", "text") == "happy__03.0s__c0__text.wav"
    label = pr.audition_name("Happy,Excited", 3.0, "c0", "text")
    assert label == "happy-excited__03.0s__c0__text.wav"


def test_a_style_label_holding_a_separator_exports_inside_the_output_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End to end: the copy lands in `candidates/`, not in a subdirectory.

    A label naming a directory makes `copy2` fail on the missing parent, so the
    whole style exports nothing while the run reports success.
    """
    rows = [row(i, "Happy/Excited", 3.0 + i) for i in range(3)]
    rows.append(row(9, "Neutral", 5.0))  # speaker reference
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    cand = sorted(p.name for p in (out_dir / "candidates").iterdir())
    assert len(cand) == 3
    assert all(name.startswith("happy-excited__") for name in cand)
    emotion = [r for r in read_index(out_dir) if r["kind"] == "emotion"]
    assert len(emotion) == 3
    assert all(r["style"] == "Happy/Excited" for r in emotion)
    assert all("/" not in r["audition_name"] for r in read_index(out_dir))


# -- near-duplicate transcripts ------------------------------------------------


def test_alternate_takes_of_one_line_count_once_toward_the_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Five clips, two distinct lines, so the style is thin and gets skipped.

    Without this the pool guard is defeated by the corpus holding alternate
    takes: a 5-clip Smug pool can be 2 lines.
    """
    said = "if you had not come back to get me i would have been fine"
    rows = [
        row(0, "Smug", 3.0, transcript=said),
        row(1, "Smug", 3.5, transcript=f"oh {said}"),
        row(2, "Smug", 4.0, transcript=said),
        row(3, "Smug", 4.5, transcript="then show up and see for yourself"),
        row(4, "Smug", 5.0, transcript=f"{said} really"),
        row(5, "Neutral", 5.0),  # speaker reference, so the run has one
    ]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, out, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    assert "[skip] Smug: only 2 distinct lines" in out
    assert not any(r["style"] == "Smug" for r in read_index(out_dir))


def test_short_distinct_lines_are_not_collapsed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The regression guard on the comparison, which is by word, not character.

    Compared as characters, "text 0" and "text 1" share five of six and score
    0.83 (above any threshold that still catches a real repeat), so every
    short pool would collapse to one clip and every style would read as thin.
    """
    rows = [row(i, "Happy", 2.0 + i) for i in range(4)]
    rows.append(row(9, "Neutral", 5.0))  # speaker reference, so the run has one
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    assert len(list((out_dir / "candidates").iterdir())) == 4


def test_the_longest_take_of_a_repeated_line_is_the_survivor() -> None:
    said = "i found it a very long time ago on an afternoon when i was not looking"
    rows = [
        {"transcript": said, "id": "long"},
        {"transcript": f"oh {said}", "id": "short"},
    ]
    kept = pr.dedupe_transcripts(rows)
    assert [r["id"] for r in kept] == ["long"]


# -- styles come from the manifest ----------------------------------------------


def test_styles_default_to_the_ones_the_corpus_has_most_of(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fixed style list would shortlist labels this corpus never uses."""
    rows = [row(i, "Amused", 3.0 + i) for i in range(4)]
    rows += [row(10 + i, "Happy", 3.0 + i) for i in range(2)]
    rows.append(row(20, "Neutral", 5.0))  # speaker reference
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, out, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    assert "[refs] styles: ['Amused', 'Happy', 'Neutral']" in out
    emotion = {r["style"] for r in read_index(out_dir) if r["kind"] == "emotion"}
    assert emotion == {"Amused"}  # Happy's pool of 2 is under MIN_POOL


def test_styles_flag_overrides_the_derived_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [row(i, "Amused", 3.0 + i) for i in range(4)]
    rows.append(row(20, "Neutral", 5.0))
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, out, _ = run_main(
        monkeypatch,
        ["--manifest", str(manifest), "--out-dir", str(out_dir), "--styles", "Amused"],
    )

    assert rc == 0
    assert "[refs] styles: ['Amused']" in out


def test_default_styles_orders_by_frequency() -> None:
    rows = [row(i, "Happy", 3.0) for i in range(4)] + [row(10 + i, "Smug", 3.0) for i in range(6)]
    assert pr.default_styles(rows) == ["Smug", "Happy"]


def test_speaker_style_falls_back_to_the_most_common_style(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A corpus that never labels a clip Neutral still needs a speaker reference.

    Requiring the named style would fail the whole run over a vocabulary choice.
    """
    rows = [row(i, "Amused", 4.0 + i) for i in range(4)]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    speaker = [r for r in read_index(out_dir) if r["kind"] == "speaker"]
    assert speaker and all(r["style"] == "Amused" for r in speaker)


def test_speaker_style_prefers_the_named_style_when_present() -> None:
    rows = [row(i, "Amused", 4.0) for i in range(4)] + [row(10, "Neutral", 6.0)]
    assert pr.speaker_style(rows) == pr.SPEAKER_STYLE


def test_a_missing_manifest_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rc, _, err = run_main(monkeypatch, ["--manifest", str(tmp_path / "gone.csv")])

    assert rc == 2
    assert "not found" in err


def test_a_manifest_with_no_kept_rows_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every clip dropped at prep time leaves a header plus dropped rows.

    Deriving styles from that would crash on the empty Counter, and the speaker
    reference check would report a vocabulary problem rather than an empty corpus.
    """
    manifest = build_corpus(tmp_path, [row(0, "Neutral", 4.0, kept="0")])
    rc, _, err = run_main(monkeypatch, ["--manifest", str(manifest)])

    assert rc == 2
    assert "no kept rows" in err


# -- speaker slug --------------------------------------------------------------


def test_speaker_defaults_to_the_manifest_parent_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [row(i, "Neutral", 4.0) for i in range(4)]
    manifest = build_corpus(tmp_path, rows)
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest)])

    assert rc == 0
    assert (tmp_path / "data" / "out" / "spk-refs" / "candidates.csv").is_file()


def test_speaker_flag_overrides_the_derived_slug(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [row(i, "Neutral", 4.0) for i in range(4)]
    manifest = build_corpus(tmp_path, rows)
    rc, _, _ = run_main(
        monkeypatch,
        ["--manifest", str(manifest), "--speaker", "myvoice"],
    )

    assert rc == 0
    assert (tmp_path / "data" / "out" / "myvoice-refs" / "candidates.csv").is_file()


# -- index ---------------------------------------------------------------------


def test_candidates_csv_carries_kind_column_with_both_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        row(0, "Neutral", 4.0),
        row(1, "Neutral", 5.0),
        row(2, "Neutral", 6.0),
        row(3, "Amused", 3.0),
        row(4, "Amused", 4.0),
        row(5, "Amused", 5.0),
    ]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    indexed = read_index(out_dir)
    kinds = {r["kind"] for r in indexed}
    assert kinds == {"speaker", "emotion"}
    assert sum(1 for r in indexed if r["kind"] == "speaker") == 3
    # Neutral appears under both kinds, drawn from different windows: 3-10 s for
    # the speaker prompt, 2-8 s for an emotion reference. The speaker section
    # takes the longest Neutral clips, which tend to sit above 8 s and so cannot
    # double as the emotion reference a `_neutral` voice needs.
    assert sum(1 for r in indexed if r["kind"] == "emotion") == 6
    assert {r["style"] for r in indexed if r["kind"] == "emotion"} == {"Neutral", "Amused"}


def test_neutral_is_picked_for_both_the_speaker_prompt_and_the_emotion_ref(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The long Neutral clips the speaker prompt wants are outside the emo window.

    The speaker window is 3-10 s and takes the longest clips, so its picks land
    above the 2-8 s emotion window. Skipping the speaker style in the emotion
    pass would leave a bundle unable to offer a neutral voice.
    """
    rows = [row(i, "Neutral", d) for i, d in enumerate([9.5, 9.0, 8.5, 4.0, 5.0, 6.0])]
    manifest = build_corpus(tmp_path, rows)
    out_dir = tmp_path / "out"
    rc, _, _ = run_main(monkeypatch, ["--manifest", str(manifest), "--out-dir", str(out_dir)])

    assert rc == 0
    indexed = read_index(out_dir)
    speaker = [float(r["duration_s"]) for r in indexed if r["kind"] == "speaker"]
    emotion = [float(r["duration_s"]) for r in indexed if r["kind"] == "emotion"]

    assert speaker == [9.5, 9.0, 8.5]
    assert emotion and all(2.0 <= d <= 8.0 for d in emotion)
    # None of the speaker picks could have served, which is the whole point.
    assert not set(speaker) & set(emotion)
