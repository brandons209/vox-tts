"""The IndexTTS CLIs: argv, environment, and the metrics that back the gate.

Everything the launchers do is build a command and an environment for somebody
else's interpreter, so that is what these assert on.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pytest

from vox_serve import gpus as gpus_module
from vox_train import idx_eval, idx_finetune, idx_launch, idx_prep, paths
from vox_train.idx import eval_sentences, render


@pytest.fixture
def captured(monkeypatch):
    """Intercept the subprocess, keeping every (cmd, env) pair."""
    calls: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(idx_launch, "run", lambda cmd, env: calls.append((cmd, env)))
    return calls


@pytest.fixture(autouse=True)
def pinned_engine(monkeypatch):
    monkeypatch.setenv("VOX_IDX_ROOT", "/engines/indextts")
    monkeypatch.setenv("VOX_IDX_PYTHON", "/engines/indextts/.venv/bin/python")


@pytest.fixture(autouse=True)
def no_driver(monkeypatch):
    """The launchers must not depend on the GPUs of the machine running the tests."""
    monkeypatch.setattr(gpus_module, "driver_gpu_count", lambda: None)


def flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


# -- paths ------------------------------------------------------------------


def test_engine_paths_follow_their_env_vars(monkeypatch):
    monkeypatch.setenv("VOX_IDX_ROOT", "/opt/index-tts")
    monkeypatch.delenv("VOX_IDX_PYTHON", raising=False)
    monkeypatch.delenv("VOX_IDX_CHECKPOINTS", raising=False)
    assert paths.indextts_root() == Path("/opt/index-tts")
    assert paths.indextts_python() == Path("/opt/index-tts/.venv/bin/python")
    assert paths.indextts_checkpoints() == Path("/opt/index-tts/checkpoints")


def test_engine_paths_are_required_without_env(monkeypatch):
    """No default checkout location, so the launchers cannot silently aim nowhere."""
    for var in ("VOX_IDX_ROOT", "VOX_IDX_PYTHON", "VOX_IDX_CHECKPOINTS"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(SystemExit, match="VOX_IDX_ROOT"):
        paths.indextts_checkpoints()


def test_checkpoints_can_be_pointed_elsewhere(monkeypatch):
    monkeypatch.setenv("VOX_IDX_CHECKPOINTS", "/mnt/weights")
    assert paths.indextts_checkpoints() == Path("/mnt/weights")


# -- idx_launch -------------------------------------------------------------


def test_build_command_runs_the_engine_interpreter():
    cmd = idx_launch.build_command("vox_train.idx.extract", {"out_dir": "/feats"})
    assert cmd[:3] == ["/engines/indextts/.venv/bin/python", "-m", "vox_train.idx.extract"]
    assert cmd[3:] == ["--out-dir", "/feats"]


def test_build_command_turns_true_into_a_bare_flag():
    cmd = idx_launch.build_command("m", {"text_only": True})
    assert cmd[-1] == "--text-only"


def test_build_command_drops_unset_options():
    """Lets a caller forward a whole namespace without special-casing defaults."""
    cmd = idx_launch.build_command("m", {"wav_dir": None, "skip_existing": False, "seed": 0})
    assert "--wav-dir" not in cmd and "--skip-existing" not in cmd
    assert flag_value(cmd, "--seed") == "0"


def test_build_command_expands_a_list_into_repeated_values():
    cmd = idx_launch.build_command("m", {"join_widths": [2, 3, 4]})
    assert cmd[-4:] == ["--join-widths", "2", "3", "4"]


def test_build_env_puts_only_the_two_packages_and_the_engine_on_pythonpath():
    """Not this venv's site-packages: the engine's interpreter would import this
    venv's numpy from it, built for whichever Python this venv runs."""
    env = idx_launch.build_env("1")
    entries = env["PYTHONPATH"].split(":")
    assert entries[-1] == "/engines/indextts"
    links = Path(entries[0])
    assert sorted(p.name for p in links.iterdir()) == ["vox_serve", "vox_train"]
    # What the renderer and extractor import, reachable through the links.
    assert (links / "vox_serve" / "backends" / "segment.py").is_file()
    assert (links / "vox_train" / "idx" / "render.py").is_file()


def test_the_package_links_are_reused_and_repaired(tmp_path, monkeypatch):
    monkeypatch.setattr(idx_launch.tempfile, "gettempdir", lambda: str(tmp_path))
    first = idx_launch.package_links()
    (first / "vox_train").unlink()
    (first / "vox_train").symlink_to(tmp_path)  # stale: points somewhere else
    again = idx_launch.package_links()
    assert again == first
    assert (again / "vox_train" / "idx_launch.py").is_file()


def test_build_env_pins_pci_ordering(monkeypatch):
    """CUDA's default ordering is fastest-first, so cuda:0 need not be the card
    nvidia-smi calls 0 on a machine with mixed cards."""
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    env = idx_launch.build_env("2")
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["CUDA_VISIBLE_DEVICES"] == "2"


def test_build_env_keeps_a_parent_that_pinned_its_own_ordering(monkeypatch):
    """The parent's ordering is how it counts its GPU list, so overriding it
    would move the card `--gpu N` resolved to."""
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "LD_ORDER")
    assert idx_launch.build_env("1")["CUDA_DEVICE_ORDER"] == "LD_ORDER"


# -- vox-idx-prep -----------------------------------------------------------


def test_prep_forwards_the_corpus_and_claims_a_card(captured):
    idx_prep.main(["--manifest", "m.csv", "--out-dir", "/feats", "--gpu", "0"])
    cmd, env = captured[0]
    assert cmd[2] == "vox_train.idx.extract"
    assert flag_value(cmd, "--manifest") == str(Path.cwd() / "m.csv")
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_relative_paths_are_made_absolute_before_the_engine_root_cwd(
    captured, tmp_path, monkeypatch
):
    """The engine side runs from the engine root, where `prepared/x.csv` names
    nothing; the caller meant its own working directory."""
    monkeypatch.chdir(tmp_path)
    idx_finetune.main(
        ["all", "--feats", "feats", "--out-dir", "runs", "--exp-name", "v", "--gpu", "0"]
    )
    for cmd, _ in captured:
        assert flag_value(cmd, "--feats") == str(tmp_path / "feats")
        assert flag_value(cmd, "--out-dir") == str(tmp_path / "runs")
        assert flag_value(cmd, "--exp-name").startswith("v_")  # not a path


def test_prep_defaults_model_dir_to_the_engine_checkpoints(captured):
    idx_prep.main(["--manifest", "m.csv", "--out-dir", "/feats"])
    cmd, _ = captured[0]
    assert flag_value(cmd, "--model-dir") == "/engines/indextts/checkpoints"


def test_prep_text_only_claims_no_gpu(captured):
    """Rewriting text_ids touches no model; holding a card would just block one."""
    idx_prep.main(["--manifest", "m.csv", "--out-dir", "/feats", "--text-only"])
    cmd, env = captured[0]
    assert "--text-only" in cmd
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_prep_forwards_join_widths(captured):
    idx_prep.main(["--manifest", "m.csv", "--out-dir", "/feats", "--join-widths", "2,4"])
    cmd, _ = captured[0]
    assert cmd[cmd.index("--join-widths") : cmd.index("--join-widths") + 3] == [
        "--join-widths",
        "2",
        "4",
    ]


def test_prep_omits_join_widths_when_empty(captured):
    idx_prep.main(["--manifest", "m.csv", "--out-dir", "/feats"])
    assert "--join-widths" not in captured[0][0]


def test_parse_widths_reads_a_comma_list():
    assert idx_prep.parse_widths("2,3, 4") == (2, 3, 4)
    assert idx_prep.parse_widths("") == ()


def test_parse_widths_rejects_a_width_of_one():
    with pytest.raises(SystemExit, match=">= 2"):
        idx_prep.parse_widths("1,2")


# -- vox-idx-finetune -------------------------------------------------------


def test_finetune_all_runs_both_stages_in_order(captured):
    idx_finetune.main(["all", "--feats", "/feats", "--out-dir", "/out", "--exp-name", "exp"])
    assert [cmd[2] for cmd, _ in captured] == [idx_finetune.GPT_MODULE, idx_finetune.S2MEL_MODULE]


def test_finetune_defaults_both_stages_to_the_first_gpu(captured):
    """One card runs the whole pipeline; the GPT stage is the one that needs 24 GB.

    Asserted as a literal rather than against a constant, which would pass
    whatever that constant was changed to.
    """
    idx_finetune.main(["all", "--feats", "/feats", "--out-dir", "/out", "--exp-name", "exp"])
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env in captured] == ["0", "0"]


def test_finetune_gpu_flag_applies_to_both_stages(captured):
    idx_finetune.main(
        ["all", "--feats", "/feats", "--out-dir", "/out", "--gpu", "2", "--exp-name", "exp"]
    )
    assert {env["CUDA_VISIBLE_DEVICES"] for _, env in captured} == {"2"}


def test_finetune_single_stage_runs_only_that_stage(captured):
    idx_finetune.main(["s2mel", "--feats", "/feats", "--out-dir", "/out", "--exp-name", "exp"])
    assert len(captured) == 1
    assert captured[0][0][2] == idx_finetune.S2MEL_MODULE


def test_finetune_keeps_the_two_stages_in_separate_checkpoint_names(captured):
    """One --out-dir holds both, so the exp name is what tells them apart."""
    idx_finetune.main(["all", "--feats", "/feats", "--out-dir", "/out", "--exp-name", "voice"])
    names = [flag_value(cmd, "--exp-name") for cmd, _ in captured]
    assert names == ["voice_gpt", "voice_s2mel"]


def test_finetune_stage_options_use_that_stage_hyperparameters(captured):
    idx_finetune.main(
        [
            "all",
            "--feats",
            "/feats",
            "--out-dir",
            "/out",
            "--gpt-lr",
            "5e-6",
            "--s2mel-lr",
            "1e-4",
            "--exp-name",
            "exp",
        ]
    )
    assert flag_value(captured[0][0], "--lr") == "5e-06"
    assert flag_value(captured[1][0], "--lr") == "0.0001"


def test_finetune_gates_on_steps_not_epochs(captured):
    """The optimum is a step count, and steps/epoch scales with the corpus.

    A 585-step optimum is epoch 5 of a 117-step epoch but lands inside epoch 2 of
    a corpus three times the size, so an epoch-only cadence steps over it.
    """
    idx_finetune.main(["all", "--feats", "/feats", "--out-dir", "/out", "--exp-name", "exp"])
    gpt, s2mel = (cmd for cmd, _ in captured)

    assert flag_value(gpt, "--max-steps") == str(idx_finetune.GPT_MAX_STEPS)
    assert flag_value(gpt, "--val-every-steps") == str(idx_finetune.GPT_VAL_EVERY)
    assert flag_value(s2mel, "--max-steps") == str(idx_finetune.S2MEL_MAX_STEPS)
    assert flag_value(s2mel, "--val-every-steps") == str(idx_finetune.S2MEL_VAL_EVERY)


def test_finetune_step_budget_is_overridable_per_stage(captured):
    idx_finetune.main(
        [
            "all",
            "--feats",
            "/feats",
            "--out-dir",
            "/out",
            "--gpt-max-steps",
            "900",
            "--s2mel-val-every",
            "250",
            "--exp-name",
            "exp",
        ]
    )
    assert flag_value(captured[0][0], "--max-steps") == "900"
    assert flag_value(captured[1][0], "--val-every-steps") == "250"


def test_finetune_dry_run_reaches_the_trainer(captured):
    idx_finetune.main(
        ["gpt", "--feats", "/feats", "--out-dir", "/out", "--dry-run", "--exp-name", "exp"]
    )
    assert "--dry-run" in captured[0][0]


# -- vox-idx-eval: render ---------------------------------------------------


def test_eval_render_forwards_both_checkpoints_and_the_segment_cap(captured):
    idx_eval.main(
        [
            "render",
            "--ref",
            "/refs/spk.wav",
            "--out-dir",
            "/out",
            "--gpt-ckpt",
            "/ck/gpt.pth",
            "--s2mel-ckpt",
            "/ck/s2mel.pth",
            "--max-text-tokens-per-segment",
            "40",
        ]
    )
    cmd, _ = captured[0]
    assert cmd[2] == idx_eval.MODULE
    assert flag_value(cmd, "--gpt-ckpt") == "/ck/gpt.pth"
    assert flag_value(cmd, "--s2mel-ckpt") == "/ck/s2mel.pth"
    assert flag_value(cmd, "--max-text-tokens-per-segment") == "40"


def test_eval_render_forwards_the_emotion_reference_and_variant(captured):
    idx_eval.main(
        [
            "render",
            "--ref",
            "/refs/spk.wav",
            "--out-dir",
            "/out",
            "--sentences",
            "nw",
            "--variant",
            "respelled",
            "--emo-audio",
            "/refs/emo/amused.wav",
            "--emo-alpha",
            "0.4",
        ]
    )
    cmd, _ = captured[0]
    assert flag_value(cmd, "--variant") == "respelled"
    assert flag_value(cmd, "--emo-audio") == "/refs/emo/amused.wav"
    assert flag_value(cmd, "--emo-alpha") == "0.4"


def test_eval_render_leaves_emo_alpha_to_the_renderer(captured):
    idx_eval.main(["render", "--ref", "/refs/spk.wav", "--out-dir", "/out"])
    cmd, _ = captured[0]
    assert "--emo-alpha" not in cmd and "--variant" not in cmd


def test_eval_render_forwards_several_sentence_sets(captured):
    """One gate directory can hold V2 and V3, so the renderer takes both."""
    idx_eval.main(
        ["render", "--ref", "/refs/spk.wav", "--out-dir", "/out", "--sentences", "v2", "v3"]
    )
    cmd, _ = captured[0]
    at = cmd.index("--sentences")
    assert cmd[at + 1 : at + 3] == ["v2", "v3"]


def test_eval_render_forwards_the_balanced_segment_target(captured):
    idx_eval.main(
        [
            "render",
            "--ref",
            "/refs/spk.wav",
            "--out-dir",
            "/out",
            "--target-text-tokens-per-segment",
            "40",
        ]
    )
    cmd, _ = captured[0]
    assert flag_value(cmd, "--target-text-tokens-per-segment") == "40"


def test_eval_render_omits_the_segment_target_by_default(captured):
    """0 means "use the raw cap", and a bare 0 would look like a real setting."""
    idx_eval.main(["render", "--ref", "/refs/spk.wav", "--out-dir", "/out"])
    cmd, _ = captured[0]
    assert "--target-text-tokens-per-segment" not in cmd


def test_eval_render_needs_a_speaker_reference(captured):
    with pytest.raises(SystemExit, match="--ref"):
        idx_eval.main(["render", "--out-dir", "/out"])


def test_eval_gate_needs_clips_to_score(captured):
    with pytest.raises(SystemExit, match="--in-dir"):
        idx_eval.main(["gate", "--out-dir", "/out"])


# -- vox-idx-eval: metrics --------------------------------------------------


def test_parse_name_splits_a_clip_filename():
    assert idx_eval.parse_name("03_id_late__idx-e05-t1.wav") == ("03", "id_late", "idx-e05-t1")


def test_parse_name_ignores_anything_else():
    assert idx_eval.parse_name("_reference/corpus.wav") is None


def test_letters_ignores_spaces_and_punctuation():
    """Letters, not characters: counting both inflates the rate by ~27%."""
    assert idx_eval.letters("Hi, there!") == 7


def test_wer_is_zero_on_a_perfect_transcript():
    words = idx_eval.normalise_words("Hello there, listeners!")
    assert idx_eval.wer(words, words) == 0.0


def test_wer_counts_a_substitution_against_reference_length():
    ref = idx_eval.normalise_words("one two three four")
    hyp = idx_eval.normalise_words("one two THREE_WRONG four")
    assert idx_eval.wer(ref, hyp) == pytest.approx(0.25)


def test_wer_of_an_empty_reference_is_defined():
    assert idx_eval.wer([], ["anything"]) == 0.0


def test_aggregate_pace_totals_rather_than_averaging_per_clip():
    """A 1 s clip and a 9 s clip should not weigh the same."""
    rows = [
        {"arm": "a", "key": "id_hi", "duration_s": 1.0, "letters": 10},
        {"arm": "a", "key": "id_yo", "duration_s": 9.0, "letters": 90},
    ]
    count, rate, _ = idx_eval.aggregate_pace(rows, 10.0)["a"]
    assert (count, rate) == (2, pytest.approx(10.0))


def test_aggregate_pace_reports_the_gap_to_the_corpus():
    at_corpus_pace = idx_eval.DEFAULT_LETTERS_PER_S
    rows = [{"arm": "a", "key": "id_hi", "duration_s": 1.0, "letters": at_corpus_pace}]
    assert idx_eval.aggregate_pace(rows, at_corpus_pace)["a"][2] == pytest.approx(0.0)


def test_aggregate_pace_measures_against_the_baseline_it_is_given():
    """Each speaker is scored against their own corpus, not a fixed number.

    A measured-soft speaker scored against a brisk baseline reads as slow, which
    is a fact about who was cast, not about the model.
    """
    rows = [{"arm": "a", "key": "id_hi", "duration_s": 1.0, "letters": 10}]
    assert idx_eval.aggregate_pace(rows, 10.0)["a"][2] == pytest.approx(0.0)
    assert idx_eval.aggregate_pace(rows, 20.0)["a"][2] == pytest.approx(-50.0)


def test_aggregate_pace_has_no_gap_without_a_baseline():
    """A corpus in another script counts zero letters; that is not a crash."""
    rows = [{"arm": "a", "key": "nw_laugh", "letters": 10, "duration_s": 1.0}]
    count, rate, gap = idx_eval.aggregate_pace(rows, 0.0)["a"]
    assert (count, rate) == (1, 10.0)
    assert math.isnan(gap)


def test_corpus_letters_per_s_reads_a_speakers_own_pace(tmp_path: Path):
    """Aggregate letters over aggregate seconds, skipping clips under 3 s.

    The short clips are excluded rather than down-weighted: their rates are
    noise, and including them shifts the baseline every model is judged against.
    """
    manifest = tmp_path / "manifest_clean.csv"
    manifest.write_text(
        "speaker,duration_s,transcript,kept\n"
        # 20 letters over 4 s and 40 over 8 s, so the aggregate is 5.0.
        "spk,4.0,aaaaaaaaaaaaaaaaaaaa,1\n"
        "spk,8.0,bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb,1\n"
        # Too short to mean anything, and fast enough to skew it if counted.
        "spk,1.0,ccccccccccccccccccccccccc,1\n"
        # Dropped at prep time, so it is not part of what the model heard.
        "spk,5.0,dddddddddddddddddddddddddddddddddddddddd,0\n",
        encoding="utf-8",
    )
    assert idx_eval.corpus_letters_per_s(manifest) == pytest.approx(5.0)


def test_corpus_letters_per_s_rejects_a_manifest_with_nothing_long_enough(tmp_path: Path):
    manifest = tmp_path / "manifest_clean.csv"
    manifest.write_text("speaker,duration_s,transcript,kept\nspk,1.0,aaaa,1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no kept clips"):
        idx_eval.corpus_letters_per_s(manifest)


def test_aggregate_pace_excludes_long_form_lines():
    """Nothing in the corpus is that length, so there is no baseline for them."""
    rows = [
        {"arm": "a", "key": "id_hi", "duration_s": 1.0, "letters": 10},
        {"arm": "a", "key": "long_welcome", "duration_s": 20.0, "letters": 400},
    ]
    assert idx_eval.aggregate_pace(rows, 10.0)["a"][0] == 1


def test_aggregate_wer_reports_mean_worst_and_words_kept():
    rows = [
        {"arm": "a", "wer": 0.1, "ref_words": 10, "hyp_words": 10},
        {"arm": "a", "wer": 0.3, "ref_words": 10, "hyp_words": 5},
    ]
    count, mean, worst, kept = idx_eval.aggregate_wer(rows)["a"]
    assert (count, mean, worst) == (2, pytest.approx(0.2), pytest.approx(0.3))
    assert kept == pytest.approx(75.0)


# -- sentence sets ----------------------------------------------------------


def test_every_sentence_key_is_unique_across_the_sets():
    """Filenames carry the key, so a collision would overwrite a clip."""
    keys = [k for s in eval_sentences.SENTENCE_SETS.values() for k, _ in s]
    assert len(keys) == len(set(keys))


def test_the_index_numbers_each_set_from_one():
    for sentences in eval_sentences.SENTENCE_SETS.values():
        assert eval_sentences.INDEX[sentences[0][0]] == 1
        assert eval_sentences.INDEX[sentences[-1][0]] == len(sentences)


def test_v3_weights_itself_toward_long_form():
    """It exists to judge long-form endings, so it carries four of them."""
    long_form = [k for k, _ in eval_sentences.EVAL_SENTENCES_V3 if k.startswith("long_")]
    assert len(long_form) == 4
    assert len(eval_sentences.EVAL_SENTENCES_V3) == 12


def test_merged_concatenates_in_the_order_asked_for():
    both = eval_sentences.merged(["v2", "v3"])
    assert both == eval_sentences.EVAL_SENTENCES_V2 + eval_sentences.EVAL_SENTENCES_V3


def test_merged_covers_every_key_a_mixed_gate_would_see():
    """`gate` scores an unknown key at zero letters and skips its ASR silently."""
    texts = dict(eval_sentences.merged(["v1", "v2", "v3"]))
    assert len(texts) == 36


def test_every_variant_rewrites_a_line_that_exists() -> None:
    """A stray key would render nothing for that line, and say nothing."""
    nw = dict(eval_sentences.EVAL_SENTENCES_NW)
    for texts in eval_sentences.VARIANTS.values():
        assert set(texts) <= set(nw)


def test_with_variant_keeps_the_set_order_and_skips_unwritten_lines() -> None:
    lines = eval_sentences.with_variant(eval_sentences.EVAL_SENTENCES_NW, "respelled")
    keys = [k for k, _ in lines]
    order = [k for k, _ in eval_sentences.EVAL_SENTENCES_NW if k in keys]
    assert keys == order
    assert "nw_stutter" not in keys
    assert dict(lines)["nw_laugh"] == eval_sentences.VARIANTS["respelled"]["nw_laugh"]


def test_no_line_carries_a_tag_placeholder() -> None:
    """Every engine this harness renders with has no tag syntax.

    A `{laugh}` placeholder would be read aloud.
    """
    lines = [t for _, t in eval_sentences.merged(list(eval_sentences.SENTENCE_SETS))]
    lines += [t for texts in eval_sentences.VARIANTS.values() for t in texts]
    assert not any(re.search(r"\{\w+\}", t) for t in lines)


def test_every_rendered_filename_parses_back() -> None:
    """`render` writes the names and `gate` reads them, and nothing else checks.

    A format change, a key collision or a set growing past 99 sentences all
    break the `:02d` contract the same way: `parse_name` returns None, `gate`
    reports no clips and exits, and a whole sweep goes unscored without a
    single wrong-looking file on disk.
    """
    for key, _ in eval_sentences.merged(list(eval_sentences.SENTENCE_SETS)):
        name = eval_sentences.output_name("idx-v2-join-t1", key)
        assert idx_eval.parse_name(name) == (
            f"{eval_sentences.INDEX[key]:02d}",
            key,
            "idx-v2-join-t1",
        )


# -- emotion conditioning ---------------------------------------------------


def emo_args(**overrides: object) -> argparse.Namespace:
    base = {"emo_alpha": 1.0, "emo_audio": None, "use_emo_text": False, "allow_oversum": False}
    base.update(overrides)
    return argparse.Namespace(**base)


def test_an_emotion_vector_and_a_reference_together_are_rejected() -> None:
    """The engine nulls `emo_audio_prompt` whenever a vector is set, so a config
    asking for both would generate a clip that misreports what it tested."""
    emo_map = {"k": {"emo_vector": [0.1] * 8, "emo_audio": "ref.wav"}}
    with pytest.raises(SystemExit, match="both emo_audio and emo_vector"):
        render.resolve_emo("k", emo_map, None, emo_args())


def test_an_emotion_vector_summing_above_one_is_rejected() -> None:
    """The blend weights the residual by (1 - sum), so a sum above 1 inverts it."""
    emo_map = {"k": {"emo_vector": [0.2] * 8}}  # sums to 1.6
    with pytest.raises(SystemExit, match="inverts the residual"):
        render.resolve_emo("k", emo_map, None, emo_args())


def test_an_oversummed_vector_can_be_forced() -> None:
    emo_map = {"k": {"emo_vector": [0.2] * 8}}
    kwargs, record = render.resolve_emo("k", emo_map, None, emo_args(allow_oversum=True))
    assert kwargs["emo_vector"] == [0.2] * 8
    assert record["emo_vector_sum"] == pytest.approx(1.6)


def test_a_vector_of_the_wrong_length_is_rejected() -> None:
    with pytest.raises(SystemExit, match="8 floats"):
        render.resolve_emo("k", {"k": {"emo_vector": [0.1, 0.2]}}, None, emo_args())


def test_per_key_emotion_settings_override_the_default_block() -> None:
    emo_map = {"_default": {"emo_alpha": 0.4}, "k": {"emo_audio": "happy.wav"}}
    kwargs, record = render.resolve_emo("k", emo_map, Path("/maps"), emo_args())
    assert kwargs["emo_alpha"] == 0.4
    assert kwargs["emo_audio_prompt"] == "/maps/happy.wav"
    assert record["type"] == "audio"


def test_a_key_with_no_emotion_config_records_that_it_had_none() -> None:
    kwargs, record = render.resolve_emo("k", {}, None, emo_args())
    assert kwargs == {}
    assert record["type"] == "none"


# -- the final state of a truncated run ----------------------------------------


def test_a_run_that_stops_off_cadence_still_scores_its_final_state() -> None:
    """The GPT budget is not a multiple of its validation cadence.

    4,000 steps at a 150-step cadence last fires at 3,900, so the remaining 100
    steps would be trained and then discarded, with no checkpoint holding them.
    """
    from vox_train.idx.train_gpt import needs_final_validation

    assert idx_finetune.GPT_MAX_STEPS % idx_finetune.GPT_VAL_EVERY != 0
    assert needs_final_validation(step=2200, last_validated=2100, val_every_steps=150)


def test_a_run_that_stops_on_cadence_is_not_validated_twice() -> None:
    """s2mel's 8000 and 500 do divide, so its last cadence fire is the final state."""
    from vox_train.idx.train_gpt import needs_final_validation

    assert idx_finetune.S2MEL_MAX_STEPS % idx_finetune.S2MEL_VAL_EVERY == 0
    assert not needs_final_validation(step=8000, last_validated=8000, val_every_steps=500)


def test_per_epoch_runs_are_left_alone() -> None:
    """With --val-every-steps 0 the epoch loop already saves on `done`."""
    from vox_train.idx.train_gpt import needs_final_validation

    assert not needs_final_validation(step=3790, last_validated=0, val_every_steps=0)


def test_a_small_corpus_raises_the_epoch_ceiling_to_reach_the_step_budget() -> None:
    from vox_train.idx.train_gpt import epochs_for_step_budget

    # A small corpus: 100 GPT steps/epoch, 93 s2mel steps/epoch.
    assert epochs_for_step_budget(100, 20, 2200) == 22
    assert epochs_for_step_budget(93, 40, 8000) == 87


def test_a_large_corpus_keeps_the_ceiling_it_was_given() -> None:
    from vox_train.idx.train_gpt import epochs_for_step_budget

    # A large corpus reaches 2,200 steps inside 5 of its 465-step epochs.
    assert epochs_for_step_budget(465, 20, 2200) == 20


def test_no_step_budget_leaves_the_epoch_count_alone() -> None:
    from vox_train.idx.train_gpt import epochs_for_step_budget

    assert epochs_for_step_budget(100, 20, 0) == 20


def test_both_argparsers_offer_the_same_sentence_sets(capsys, monkeypatch):
    """The launcher and the engine-side renderer validate --sentences separately.

    A set added to only one is accepted by `vox-idx-eval` and then rejected by
    `render.py` after the engine has been told to start, which surfaces as a
    failed render rather than a bad argument.
    """
    import sys

    for module, argv in (
        (render, ["render.py", "--sentences", "nope"]),
        (idx_eval, ["vox-idx-eval", "render", "--sentences", "nope"]),
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            module.main()
        assert exc.value.code == 2
        # argparse quotes the choices before Python 3.12 and not after.
        offered = capsys.readouterr().err.split("choose from", 1)[1].replace("'", "")
        offered_names = {part.strip(" )\n") for part in offered.split(",")}
        for name in eval_sentences.SENTENCE_SETS:
            assert name in offered_names, f"{module.__name__} does not offer {name}"


def test_build_env_counts_the_gpu_inside_the_parent_visible_list(monkeypatch):
    """`--gpu 1` means the second card the parent can see, as serve's pool counts it."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    assert idx_launch.build_env("1")["CUDA_VISIBLE_DEVICES"] == "1"
    assert idx_launch.build_env("0")["CUDA_VISIBLE_DEVICES"] == "3"


def test_build_env_refuses_a_gpu_the_parent_cannot_see(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(SystemExit, match="out of range"):
        idx_launch.build_env("2")


def test_build_env_refuses_a_gpu_when_no_gpu_is_visible(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(SystemExit, match="no GPU visible"):
        idx_launch.build_env("0")


def test_build_env_refuses_a_gpu_on_a_blank_entry(monkeypatch):
    """`CUDA_VISIBLE_DEVICES=0,` has a blank second entry, and handing that over
    as the whole list would leave the stage on no GPU at all."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,")
    with pytest.raises(SystemExit, match="CUDA_VISIBLE_DEVICES"):
        idx_launch.build_env("1")


def test_build_env_keeps_no_gpu_for_a_text_only_stage(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    assert idx_launch.build_env("")["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize("gpu", ["-1", "abc"])
def test_build_env_refuses_a_gpu_that_is_not_a_card_number(monkeypatch, gpu):
    """`--gpu -1` would count back from the end of the parent's list and hand the
    stage a card nobody asked for, so it exits with a message, not a traceback."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(SystemExit, match=f"--gpu {gpu}"):
        idx_launch.build_env(gpu)


def test_the_driver_count_limits_a_gpu_number_too(monkeypatch):
    """With no parent list to count within, the driver is the only thing to ask."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpus_module, "driver_gpu_count", lambda: 1)
    assert idx_launch.visible_gpu("0") == "0"
    with pytest.raises(SystemExit, match="driver shows 1 GPU"):
        idx_launch.visible_gpu("1")
