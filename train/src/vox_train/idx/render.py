"""Render a fixed sentence set through IndexTTS-2.5, for A/B listening.

`infer()` writes the file itself, so it is read back for the true sample rate
and duration.

Generation is non-deterministic: the engine hardcodes do_sample=True and seeds
nothing, so identical inputs give different audio. Every utterance is therefore
seeded here, and `--takes` draws several samples per sentence so one unlucky
draw cannot decide an arm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from vox_train.idx.eval_sentences import SENTENCE_SETS, VARIANTS

SEED = 1337

# The engine's own generation defaults, recorded rather than overridden. do_sample
# is listed as True because the call site hardcodes it and ignores the kwarg.
ENGINE_SAMPLING = {
    "do_sample": True,
    "top_p": 0.8,
    "top_k": 30,
    "temperature": 0.8,
    "num_beams": 3,
    "repetition_penalty": 10.0,
    "max_mel_tokens": 1500,
}

EMO_KEYS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]


def segment_cap(tts: Any, text: str, args: argparse.Namespace, lang: str = "en") -> int:
    """The cap this text is rendered at.

    With `--target-text-tokens-per-segment` this runs the *server's* search over
    the *server's* text pipeline, so a rendered arm segments exactly the way the
    bundle would. Reimplementing either here is how the harness and the server
    drift apart. Without the flag the raw `--max-text-tokens-per-segment` is
    used and none of this runs.
    """
    if not args.target_text_tokens_per_segment:
        return int(args.max_text_tokens_per_segment)

    from indextts.infer_v2_5 import apply_pronunciation_annotations

    from vox_serve.backends.segment import balanced_cap, preprocess

    prefix = f"<|{lang}|> "

    def split(processed: str, cap: int) -> list[str]:
        return list(tts.split_text_by_tokens(processed, cap, prefix))

    def token_len(segment: str) -> int:
        return len(tts.tokenizer.encode(prefix + segment, allowed_special="all"))

    hard = int(args.max_text_tokens_per_segment)
    processed = preprocess(
        text,
        text_process=tts.text_process,
        apply_pron=apply_pronunciation_annotations,
        lang=lang,
        segment_ja=tts.ja_text_process.process_ja_text,
    )
    return balanced_cap(
        processed,
        split=split,
        token_len=token_len,
        target=min(int(args.target_text_tokens_per_segment), hard),
        hard=hard,
    )


def load_finetuned(
    tts: Any, gpt_ckpt: str | None, s2mel_ckpt: str | None, *, tag: str = "indextts"
) -> None:
    """Swap fine-tuned weights into a constructed engine, loudly.

    A training checkpoint cannot be loaded strict: `IndexTTS2.__init__` has
    already run `post_init_gpt2_config`, which adds an `inference_model.*` view
    over the same tensors plus a regenerated `gpt.wte`, and the checkpoint
    predates both. The engine's own loader is non-strict and would leave the
    base model in place without saying so, so this loads non-strict and then
    polices the result: nothing unexpected, nothing missing beyond that known
    set. A genuinely mismatched file fails here rather than silently rendering
    the base model for a whole sweep.
    """
    import torch

    from vox_serve.backends.base import BackendError
    from vox_serve.backends.indextts import check_finetuned_state, check_inference_shares_gpt

    if gpt_ckpt:
        ckpt = Path(gpt_ckpt).expanduser()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        missing, unexpected = tts.gpt.load_state_dict(state, strict=False)
        # The server's checks, reported the way this harness reports failures.
        try:
            check_finetuned_state(ckpt.name, missing, unexpected)
            check_inference_shares_gpt(tts.gpt)
        except BackendError as e:
            raise SystemExit(f"ERROR: {e}") from e
        tts.gpt = tts.gpt.to(tts.device)
        tts.gpt = tts.gpt.eval().bfloat16() if tts.use_bf16 else tts.gpt.eval()
        print(f"[{tag}] loaded fine-tuned GPT from {ckpt.name}", flush=True)

    if s2mel_ckpt:
        ckpt = Path(s2mel_ckpt).expanduser()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        missing, unexpected = tts.s2mel.load_state_dict(state, strict=False)
        # s2mel has no post-init keys, so the shared check is exactly "nothing
        # missing, nothing unexpected".
        try:
            check_finetuned_state(ckpt.name, missing, unexpected)
        except BackendError as e:
            raise SystemExit(f"ERROR: {e}") from e
        tts.s2mel = tts.s2mel.to(tts.device).eval()
        print(f"[{tag}] loaded fine-tuned s2mel from {ckpt.name}", flush=True)


def load_emo_map(path: str | None) -> tuple[dict[str, Any], Path | None]:
    if path is None:
        return {}, None
    map_path = Path(path).expanduser().resolve()
    return json.loads(map_path.read_text()), map_path.parent


def resolve_emo(
    key: str, emo_map: dict[str, Any], map_dir: Path | None, args: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Emotion kwargs for one sentence, plus the audit record for the report.

    The three levers are mutually exclusive in the engine: setting emo_vector or
    use_emo_text nulls emo_audio_prompt silently, so a config asking for both is
    rejected here rather than generating a clip that misreports what it tested.
    """
    cfg = dict(emo_map.get("_default", {}))
    cfg.update(emo_map.get(key, {}))

    vector = cfg.get("emo_vector")
    audio = cfg.get("emo_audio")
    if vector is not None and audio is not None:
        raise SystemExit(f"ERROR: {key!r} sets both emo_audio and emo_vector")

    alpha = float(cfg.get("emo_alpha", args.emo_alpha))
    kwargs: dict[str, object] = {}
    record: dict[str, object] = {"emo_alpha": alpha}

    if vector is not None:
        if not isinstance(vector, list) or len(vector) != 8:
            raise SystemExit(f"ERROR: {key!r} emo_vector must be 8 floats, got {vector!r}")
        vector = [float(v) for v in vector]
        total = sum(vector)
        if total > 1.0 + 1e-9 and not args.allow_oversum:
            raise SystemExit(
                f"ERROR: {key!r} emo_vector sums to {total:.4f} > 1.0. The engine "
                f"blends with a (1 - sum) coefficient, so this inverts the residual. "
                f"Pass --allow-oversum to do it deliberately."
            )
        kwargs["emo_vector"] = vector
        kwargs["emo_alpha"] = alpha
        record.update(type="vector", emo_vector=vector, emo_vector_sum=total)
        return kwargs, record

    if audio is None and args.emo_audio is not None:
        audio = args.emo_audio
    if audio is not None:
        ref = Path(audio).expanduser()
        if not ref.is_absolute() and map_dir is not None:
            ref = map_dir / ref
        kwargs["emo_audio_prompt"] = str(ref)
        kwargs["emo_alpha"] = alpha
        record.update(type="audio", emo_audio=str(ref))
        return kwargs, record

    if args.use_emo_text:
        kwargs["use_emo_text"] = True
        kwargs["emo_alpha"] = alpha
        record.update(type="text")
        return kwargs, record

    # Neither lever: the engine falls back to the speaker prompt as its own
    # emotion reference and forces alpha to 1.0.
    record.update(type="none", emo_alpha=1.0)
    return kwargs, record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--sentences",
        nargs="+",
        default=["v1"],
        # Derived, not spelled out: this list and vox_train.idx_eval's are the
        # same list in two processes, and a set added to only one of them fails
        # at the engine's argparse after the launcher has already accepted it.
        choices=tuple(SENTENCE_SETS),
        help="v2 and v3 are the unheard sets for gating a fine-tune; v4 is the "
        "quiet register, v5 the ornate one",
    )
    ap.add_argument(
        "--keys", nargs="+", default=None, help="sentence keys to render; overrides --limit"
    )
    # Tags are not offered: this engine has no syntax for them.
    ap.add_argument(
        "--variant",
        default=None,
        choices=tuple(VARIANTS),
        help="render only the lines this variant rewrites, with its text; pair with a new --tag",
    )
    # Swaps in fine-tuned GPT weights. Loaded strict, because the engine's own
    # loader is strict=False and would silently render the base model.
    ap.add_argument(
        "--gpt-ckpt", default=None, help="fine-tuned UnifiedVoice state dict to load over gpt.pth"
    )
    ap.add_argument(
        "--s2mel-ckpt", default=None, help="fine-tuned s2mel state dict; this is the timbre stage"
    )
    ap.add_argument("--tag", default="indextts")
    ap.add_argument("--model-dir", required=True, help="engine checkpoints dir")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--takes", type=int, default=1, help="samples per sentence; take n uses seed+n-1"
    )
    # Scales the s2mel length-regulator target, so below 1.0 speaks faster. It
    # compresses pauses along with speech, which is what to listen for.
    ap.add_argument("--duration-factor", type=float, default=1.0)
    # Long text is split at punctuation into segments of at most this many text
    # tokens, each generated independently against the same cached speaker
    # conditioning. The corpus tops out at 41 tokens, so the engine's default of
    # 120 lets a long line run well past anything the model was trained on.
    ap.add_argument("--max-text-tokens-per-segment", type=int, default=120)
    # Reproduces what a bundle serves. The splitter is greedy, so a fixed cap
    # bounds the shape without controlling it; setting a target segment size
    # runs the server's own search for the cap that evens the segments out.
    # Shares `vox_serve.backends.segment` with the backend so the two cannot
    # drift. 0 disables it and the raw cap above is used unchanged.
    ap.add_argument("--target-text-tokens-per-segment", type=int, default=0)
    # Silence inserted between those segments, in milliseconds.
    ap.add_argument("--interval-silence", type=int, default=200)
    ap.add_argument("--emo-map", default=None, help="JSON of per-key emotion conditioning")
    ap.add_argument("--allow-oversum", action="store_true", help="permit emo_vector sums above 1.0")
    ap.add_argument(
        "--emo-audio", default=None, help="Emotion reference audio for emo_audio_prompt"
    )
    ap.add_argument(
        "--emo-alpha",
        type=float,
        default=1.0,
        help="emo_alpha fallback when the map does not set one",
    )
    # Derives a per-sentence emotion from the text itself, which is the lever for
    # tone that follows context instead of staying flat across every line.
    # use_emo_text requires the QwenEmotion model, so it implies --use-qwen-emo.
    ap.add_argument("--use-emo-text", action="store_true")
    # IndexTTS auto-enables low-VRAM mode below 10 GB, which splits any text over
    # 40 chars into ~40-char segments generated independently, the cause of
    # timbre lurching between sentences. Peak measured 6.9 GB on a 7.7 GB card,
    # so the threshold is coarse; this forces it off to generate whole text.
    ap.add_argument("--no-low-vram", action="store_true")
    args = ap.parse_args()

    import soundfile as sf
    import torch

    # infer_v2_5, not infer_v2: the 2.5 checkpoints ship a tiktoken vocab and no
    # bpe.model, so the 2.x loader dies on a missing vocab_file.
    from indextts.infer_v2_5 import IndexTTS2

    from vox_serve.backends.nonverbal import speakable
    from vox_train.idx.eval_sentences import merged, output_name, with_variant

    sentence_set = merged(args.sentences)
    if args.variant:
        sentence_set = with_variant(sentence_set, args.variant)
    by_key = dict(sentence_set)
    if args.keys:
        if args.limit:
            print("[warn] --keys given, ignoring --limit", flush=True)
        unknown = [k for k in args.keys if k not in by_key]
        if unknown:
            print(f"ERROR: unknown sentence keys {unknown}", file=sys.stderr)
            return 2
        sentences = [(k, by_key[k]) for k in args.keys]
    else:
        sentences = sentence_set[: args.limit] if args.limit else sentence_set
    # What the server does to the text before the engine sees it.
    sentences = [(k, speakable(t)) for k, t in sentences]

    emo_map, map_dir = load_emo_map(args.emo_map)
    selected = {k for k, _ in sentences}
    stray = [k for k in emo_map if k != "_default" and k not in selected]
    if stray:
        print(f"[warn] emo map entries ignored (key not rendered): {sorted(stray)}", flush=True)

    resolved = {k: resolve_emo(k, emo_map, map_dir, args) for k, _ in sentences}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = str(Path(args.model_dir).expanduser())

    t0 = time.time()
    tts = IndexTTS2(
        cfg_path=f"{model_dir}/config.yaml",
        model_dir=model_dir,
        use_bf16=True,
        use_qwen_emo=args.use_emo_text,
    )
    if args.no_low_vram:
        tts.low_vram = False

    load_finetuned(tts, args.gpt_ckpt, args.s2mel_ckpt, tag=args.tag)

    load_s = time.time() - t0
    print(f"[{args.tag}] loaded in {load_s:.1f}s, low_vram={tts.low_vram}", flush=True)

    caps = {k: segment_cap(tts, t, args) for k, t in sentences}
    if args.target_text_tokens_per_segment:
        chosen = {k: c for k, c in caps.items() if c != args.max_text_tokens_per_segment}
        print(f"[{args.tag}] balanced caps: {chosen or 'none (all single-segment)'}", flush=True)

    timings = []
    rate = 24000  # placeholder; set from first clip
    for key, text in sentences:
        emo_kwargs, emo_record = resolved[key]
        for take in range(1, args.takes + 1):
            seed = args.seed + take - 1
            # Only suffix when there is more than one take, so a single-take run
            # keeps the filenames every earlier arm already uses.
            tag = f"{args.tag}-t{take}" if args.takes > 1 else args.tag
            path = out_dir / output_name(tag, key)

            started = time.time()
            torch.manual_seed(seed)
            tts.infer(
                spk_audio_prompt=args.ref,
                text=text,
                output_path=str(path),
                lang="EN",
                verbose=False,
                duration_factor=args.duration_factor,
                max_text_tokens_per_segment=caps[key],
                interval_silence=args.interval_silence,
                **emo_kwargs,
            )
            took = time.time() - started

            audio_data, sr = sf.read(str(path))
            rate = int(sr)
            dur = len(audio_data) / rate
            timings.append(
                {
                    "key": key,
                    "take": take,
                    "seed": seed,
                    "clip": path.name,
                    "synth_s": took,
                    "audio_s": dur,
                    "rtf": took / max(dur, 1e-6),
                    **emo_record,
                }
            )
            print(
                f"  {path.name}  {dur:5.1f}s audio in {took:5.1f}s [{emo_record['type']}]",
                flush=True,
            )

    peak_mb = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
    report = {
        "sample_rate": rate,
        "load_s": load_s,
        "peak_vram_mb": peak_mb,
        "clips": len(timings),
        "tag": args.tag,
        "ref": str(Path(args.ref).expanduser()),
        "seed": args.seed,
        "takes": args.takes,
        "duration_factor": args.duration_factor,
        "max_text_tokens_per_segment": args.max_text_tokens_per_segment,
        "target_text_tokens_per_segment": args.target_text_tokens_per_segment or None,
        # The cap each line was actually rendered at. A segmentation verdict can
        # turn on the split being even, so which cap produced a clip is part of
        # what the listening decided.
        "segment_caps": caps,
        "interval_silence": args.interval_silence,
        "low_vram": tts.low_vram,
        "sentence_set": args.sentences,
        "gpt_ckpt": str(Path(args.gpt_ckpt).expanduser()) if args.gpt_ckpt else None,
        "s2mel_ckpt": str(Path(args.s2mel_ckpt).expanduser()) if args.s2mel_ckpt else None,
        "keys": [k for k, _ in sentences],
        "emo_map_path": str(Path(args.emo_map).expanduser()) if args.emo_map else None,
        "emo_resolved": {k: rec for k, (_, rec) in resolved.items()},
        "engine_sampling": ENGINE_SAMPLING,
        "emo_keys": EMO_KEYS,
        "timings": timings,
        "model_dir": model_dir,
    }
    (out_dir / f"{args.tag}.json").write_text(json.dumps(report, indent=2))
    print(f"[{args.tag}] peak VRAM {peak_mb:.0f} MB across {len(timings)} clips", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
