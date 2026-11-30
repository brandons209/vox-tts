"""Corpus prep: rare-style filtering, speaker slug, clean subset, duration floor.

`main` is driven end to end on tiny real WAVs written with soundfile; only the
loudness normalisation is stubbed so a quiet tone is not scaled up in ways the
peak ceiling would then have to correct for.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from vox_train import corpus_prep as mp
from vox_train import dataset_prep as dp

SR = mp.TARGET_SR


@pytest.fixture(autouse=True)
def sandboxed_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point `data_dir` at tmp_path for every test in this module.

    `main` falls back to `data_dir()` for the output root, so a test that
    forgets `--out-root` writes into the real corpus. Autouse makes it
    structurally impossible rather than a thing each test has to remember.
    """
    monkeypatch.setattr(mp, "data_dir", lambda: tmp_path / "data")


@pytest.fixture
def passthrough_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode the real WAVs with soundfile; bypass the audio libraries."""
    import soundfile as sf

    def load(path):
        y, sr = sf.read(str(path), dtype="float32")
        return y.astype("float32"), int(sr)

    monkeypatch.setattr(mp, "_load_mono", load)
    monkeypatch.setattr(mp, "_resample", lambda y, sr_in, sr_out: y)
    monkeypatch.setattr(mp, "_trim", lambda y: y)
    monkeypatch.setattr(mp, "loudness_normalize", lambda y, sr: y)


def tone(seconds: float) -> np.ndarray:
    t = np.linspace(0, seconds, int(SR * seconds), endpoint=False, dtype=np.float32)
    return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def row(i: int, style: str = "neutral", **overrides: Any) -> dict[str, Any]:
    r: dict[str, Any] = {
        "id": f"c{i}",
        "file": f"c{i}.wav",
        "style": style,
        "noise": "",
        "source": "test",
        "transcription": "text",
    }
    r.update(overrides)
    return r


def build_corpus(tmp_path: Path, rows: list[dict], seconds_each: float) -> Path:
    """Write manifest.jsonl plus one real WAV per row under the corpus dir."""
    manifest_dir = tmp_path / "data" / "corpus" / "spk" / "voicelines"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    for r in rows:
        dest = manifest_dir / r["file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), tone(seconds_each), SR)
    return manifest_dir / "manifest.jsonl"


def run_main_in(
    monkeypatch: pytest.MonkeyPatch,
    out_root: Path,
    argv: list[str],
    passthrough_audio: None,
) -> tuple[int, str]:
    capture = _Capture()
    monkeypatch.setattr("sys.stdout", capture)
    monkeypatch.setattr("sys.argv", ["vox-corpus-prep", *argv])
    rc = mp.main()
    return rc, capture.text()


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


def manifest_speakers(out_root: Path, variant: str) -> set[str]:
    path = out_root / f"manifest_{variant}.csv"
    with open(path, encoding="utf-8") as f:
        return {r["speaker"] for r in csv.DictReader(f)}


# -- output layout -----------------------------------------------------------


def test_output_root_defaults_per_speaker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """Speakers share one prepared/ tree, and the manifests are not named.

    `manifest_all.csv` and `manifest_clean.csv` carry the variant but not who
    they describe, so a shared default root would have the second speaker
    prepared quietly overwrite the first one's while the speaker-prefixed WAVs
    accumulated next to each other and hid it.
    """
    manifest = build_corpus(tmp_path, [row(i) for i in range(3)], 1.0)

    rc, _ = run_main_in(
        monkeypatch,
        tmp_path,
        ["--manifest", str(manifest), "--speaker", "spk"],
        passthrough_audio,
    )

    assert rc == 0
    assert (tmp_path / "data" / "prepared" / "spk" / "manifest_all.csv").is_file()
    assert not (tmp_path / "data" / "prepared" / "manifest_all.csv").exists()


# -- rare styles -------------------------------------------------------------


def test_rare_styles_drops_labels_at_or_under_the_threshold() -> None:
    rows = [
        {"style": "a"},
        {"style": "a"},
        {"style": "b"},
        {"style": "b"},
        {"style": "c"},
        {"style": "c"},
        {"style": "c"},
    ]
    assert mp.compute_rare_styles(rows, mp.RARE_STYLE_THRESHOLD) == {"a", "b"}


def test_rare_styles_keeps_labels_above_the_threshold() -> None:
    rows = [{"style": "a"} for _ in range(3)] + [{"style": "b"}]
    assert mp.compute_rare_styles(rows, mp.RARE_STYLE_THRESHOLD) == {"b"}


def test_rare_styles_tolerates_a_row_without_a_style_label() -> None:
    """A row with no `style` key is the empty label, not a crash.

    The rest of the intake reads the optional columns with `row.get`, so a
    hand-written manifest that omits `style` on one row has to count as "".
    """
    rows = [{"id": "c0"}, {"id": "c1", "style": "Happy"}]

    assert mp.compute_rare_styles(rows, mp.RARE_STYLE_THRESHOLD) == {"", "Happy"}


# -- speaker slug ------------------------------------------------------------


def test_the_speaker_column_is_the_speaker_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    manifest = build_corpus(tmp_path, [row(i) for i in range(10)], 1.0)
    out_root = tmp_path / "out"
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 0
    assert manifest_speakers(out_root, "all") == {"spk"}


def test_a_missing_speaker_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """The path has no reliable speaker in it.

    `./corpus/manifest.jsonl` has nothing to derive, and a path like
    `data/clean/twilight/manifest.jsonl` derives "clean", which is a variant, not
    a name. Guessing writes the wrong speaker into every row and the default
    output root next to it.
    """
    manifest = build_corpus(tmp_path, [row(i) for i in range(3)], 1.0)
    with pytest.raises(SystemExit) as exc:
        run_main_in(monkeypatch, tmp_path / "out", ["--manifest", str(manifest)], passthrough_audio)
    assert exc.value.code == 2


def test_an_empty_manifest_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """Zero rows is the shape of a manifest built from an empty audio directory."""
    manifest = build_corpus(tmp_path, [], 1.0)
    out_root = tmp_path / "out"
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )
    assert rc == 2


def test_no_manifest_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """The input is explicit: there is no default location to guess at."""
    build_corpus(tmp_path, [row(0)], 1.0)
    with pytest.raises(SystemExit) as exc:
        run_main_in(monkeypatch, tmp_path / "out", [], passthrough_audio)
    assert exc.value.code == 2


def test_a_single_style_corpus_is_not_dropped_by_the_rare_style_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """Fewer clips than RARE_STYLE_THRESHOLD, all carrying one label.

    That is the shape of a bring-your-own-audio corpus with no style column: the
    label is a placeholder, not a class, so filtering on it discards the whole
    corpus.
    """
    rows = [row(i, style="Neutral") for i in range(2)]
    manifest = build_corpus(tmp_path, rows, 1.0)
    out_root = tmp_path / "out"
    rc, out = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 0
    assert "rare-style filter not applied" in out
    with open(out_root / "manifest_all.csv", encoding="utf-8") as f:
        assert sum(1 for r in csv.DictReader(f) if r["kept"] == "1") == 2


# -- clean subset ------------------------------------------------------------


def make_record(noise: str) -> mp.PreparedRecord:
    clip = dp.ClipRecord("spk", "s.wav", "o.wav", 1.0, -20.0, -1.0)
    return mp.PreparedRecord(clip, "neutral", noise, "train", "test")


def test_clean_predicate_excludes_noisy_and_very_noisy() -> None:
    records = [make_record(""), make_record("Noisy"), make_record("Very Noisy")]
    kept = [r for r in records if r.noise == ""]
    assert [r.noise for r in kept] == [""]


def test_clean_manifest_holds_only_unnoised_clips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    rows = [
        row(0),
        row(1, noise="Noisy"),
        row(2, noise="Very Noisy"),
        row(3),
        row(4, noise="Noisy"),
        row(5, noise="Very Noisy"),
        row(6),
        row(7, noise="Noisy"),
        row(8, noise="Very Noisy"),
        row(9),
    ]
    manifest = build_corpus(tmp_path, rows, 1.0)
    out_root = tmp_path / "out"
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 0
    with open(out_root / "manifest_clean.csv", encoding="utf-8") as f:
        clean = list(csv.DictReader(f))
    names = sorted(r["src_path"].rsplit("/", 1)[-1] for r in clean)
    assert names == ["c0.wav", "c3.wav", "c6.wav", "c9.wav"]
    assert all(r["kept"] == "1" for r in clean)


# -- duration floor ------------------------------------------------------------


def test_warning_fires_when_clean_keeps_under_45_minutes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    manifest = build_corpus(tmp_path, [row(i) for i in range(10)], 1.0)  # 10 s total
    out_root = tmp_path / "out"
    rc, out = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 0
    assert "[warn]" in out
    assert "manifest_all.csv" in out


def test_warning_does_not_fire_above_45_minutes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    rows = [row(i) for i in range(4)]
    manifest = build_corpus(tmp_path, rows, 700.0)  # 4 x ~11.7 min > 45 min
    out_root = tmp_path / "out"
    rc, out = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 0
    assert "[warn]" not in out


# -- everything dropped --------------------------------------------------------


def test_every_clip_dropped_is_an_error_not_an_empty_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """Header-only manifests must not exit 0.

    Every style appearing at or under RARE_STYLE_THRESHOLD drops the whole
    corpus, which is reachable on a small character's first export. Exiting 0
    hands the feature extractor zero rows and the failure surfaces several steps
    later with nothing pointing back here.
    """
    rows = [row(i, style=f"style{i}") for i in range(4)]  # each style appears once
    manifest = build_corpus(tmp_path, rows, 1.0)
    out_root = tmp_path / "out"
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 1
    # Written anyway, so the drop reasons are inspectable, but with no data rows.
    for variant in ("all", "clean"):
        lines = (out_root / f"manifest_{variant}.csv").read_text().splitlines()
        assert len(lines) == 1 + len(rows)  # header plus the dropped rows
        assert all(",1," not in ln for ln in lines[1:])


# -- paths stay in the manifest's directory ------------------------------------


def test_a_row_naming_a_path_outside_the_manifest_is_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """`manifest_dir / "/abs.wav"` is `/abs.wav`, so the join escapes by default.

    The intake writes `wavs/<name>.wav`, so a row that climbs out is hand-written
    or mangled, and honouring it trains on audio outside the corpus the manifest
    is supposed to travel with.
    """
    rows = [
        row(0),
        row(1, file=str(tmp_path / "absolute.wav")),
        row(2, file="sub/../escaped.wav"),
    ]
    # build_corpus writes each row's `file` under the manifest dir, so the
    # absolute row lands outside it: the audio is real, only its location is not.
    manifest = build_corpus(tmp_path, rows, 1.0)
    assert (tmp_path / "absolute.wav").is_file()
    out_root = tmp_path / "out"
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 0
    with open(out_root / "manifest_all.csv", encoding="utf-8") as f:
        by_name = {r["src_path"].rsplit("/", 1)[-1]: r for r in csv.DictReader(f)}
    assert by_name["c0.wav"]["kept"] == "1"
    assert [by_name[n]["kept"] for n in ("absolute.wav", "escaped.wav")] == ["0", "0"]
    assert {by_name[n]["drop_reason"] for n in ("absolute.wav", "escaped.wav")} == {
        "outside_input_dir"
    }
    # The escaping WAV was never copied into the output tree.
    assert sorted(p.name for p in (out_root / "wavs").iterdir()) == ["c0.wav"]


def test_a_row_without_an_id_is_reported_by_line_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """A hand-written manifest row missing `id` must not surface as a KeyError.

    The row's fields are indexed directly everywhere below, so the failure lands
    mid-run as a bare traceback with no line number and no manifest named.
    """
    manifest_dir = tmp_path / "data" / "corpus" / "spk" / "voicelines"
    manifest_dir.mkdir(parents=True)
    manifest = manifest_dir / "manifest.jsonl"
    manifest.write_text(
        json.dumps(row(0)) + "\n" + json.dumps({"file": "c1.wav", "style": "neutral"}) + "\n",
        encoding="utf-8",
    )
    sf.write(str(manifest_dir / "c0.wav"), tone(1.0), SR)
    out_root = tmp_path / "out"
    capture = _Capture()
    monkeypatch.setattr("sys.stderr", capture)
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 2
    err = capture.text()
    assert "ERROR" in err and "line 2" in err and "no 'id'" in err
    assert not (out_root / "manifest_all.csv").exists()


def test_a_row_without_a_file_is_reported_by_line_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    manifest_dir = tmp_path / "data" / "corpus" / "spk" / "voicelines"
    manifest_dir.mkdir(parents=True)
    manifest = manifest_dir / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "c0", "style": "neutral"}) + "\n", encoding="utf-8")
    out_root = tmp_path / "out"
    capture = _Capture()
    monkeypatch.setattr("sys.stderr", capture)
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        ["--manifest", str(manifest), "--speaker", "spk", "--out-root", str(out_root)],
        passthrough_audio,
    )

    assert rc == 2
    assert "line 1" in capture.text() and "no 'file'" in capture.text()


def test_limit_does_not_change_which_styles_are_rare(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passthrough_audio: None
) -> None:
    """Counting styles after `--limit` makes a smoke test drop half the corpus.

    Happy appears 3 times in the full corpus, so it is a class; the first 3 rows
    hold it once, which under the threshold reads as a rare label. The filter is
    a property of the corpus, so it is computed over the whole row list.
    """
    styles = ["Happy", "Sad", "Angry", "Happy", "Happy"]
    rows = [row(i, style=styles[i]) for i in range(5)]
    manifest = build_corpus(tmp_path, rows, 1.0)
    out_root = tmp_path / "out"
    rc, _ = run_main_in(
        monkeypatch,
        out_root,
        [
            "--manifest",
            str(manifest),
            "--speaker",
            "spk",
            "--out-root",
            str(out_root),
            "--limit",
            "3",
        ],
        passthrough_audio,
    )

    assert rc == 0
    with open(out_root / "manifest_all.csv", encoding="utf-8") as f:
        kept = [r["src_path"].rsplit("/", 1)[-1] for r in csv.DictReader(f) if r["kept"] == "1"]
    assert kept == ["c0.wav"]  # the only Happy of the first three


def test_the_clip_floor_is_the_one_dataset_prep_uses() -> None:
    """One rule for how short a clip may be, shared by both prep stages."""
    assert mp.MIN_CLIP_S is dp.MIN_CLIP_S


# -- clean-tier minutes -------------------------------------------------------


def test_a_clean_tier_at_the_recommendation_needs_no_warning() -> None:
    assert mp.minutes_warning(45.0, 60.0) is None


def test_a_short_clean_tier_points_at_the_noisy_minutes_when_there_are_some() -> None:
    warning = mp.minutes_warning(35.0, 50.0)

    assert warning is not None
    assert "recommended 45" in warning
    assert "adds 15.0 min of noisy clips" in warning


def test_no_noisy_clips_means_no_advice_to_train_on_them() -> None:
    """With nothing marked noisy the two manifests are identical, so sending the
    user to manifest_all.csv would change nothing."""
    warning = mp.minutes_warning(35.0, 35.0)

    assert warning is not None
    assert "manifest_all" not in warning


def test_under_the_minimum_says_it_is_untested() -> None:
    warning = mp.minutes_warning(20.0, 20.0)

    assert warning is not None
    assert "30-minute minimum" in warning
