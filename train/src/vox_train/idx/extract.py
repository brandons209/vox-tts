"""Feature extraction for IndexTTS-2.5 fine-tuning.

One pass over the corpus manifest, writing every tensor both training stages
need. The recipe is read off the inference path in `infer_v2_5.py` rather than
guessed: features that do not match what inference builds would train the
model on something it is never given.

Everything is keyed by clip id, so a paired training row costs no extra disk:

  text_ids/  int32 [L]        tiktoken ids, with the <|en|> prefix
  codes/     int64 [T]        semantic codec tokens, the GPT's target
  spk/       f32   [192]      CAMPPlus style vector
  emovec/    f32   [1280]     gpt.get_emovec(), one end of the emotion lerp
  w2v/       f32   [T, 1024]  standardised w2v-bert hidden_states[17]
  mel/       f32   [80, Tm]   22.05 kHz mel, the s2mel target

Pairing is resolved in `vox_train.idx_rows` rather than at training time, so a
run is reproducible from its manifest alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vox_train.idx_rows import join_windows, joined_row, load_manifest, pick_references

W2V_LAYER = 17
CAMPPLUS_DIM = 192
FEAT_DIRS = ("text_ids", "codes", "spk", "emovec", "w2v", "mel")


class Extractor:
    """Every model the feature recipe touches, loaded once.

    `text_only` builds just the tokenizer and the text pipeline, which need no
    GPU: enough to rewrite `text_ids/` without recomputing the five feature dirs
    that a transcript change cannot affect.
    """

    def __init__(self, model_dir: Path, device: str, text_only: bool = False) -> None:
        import torch
        import torchaudio

        # infer_v2_5 owns the pronunciation-annotation step, and importing it
        # sets HF_HUB_CACHE relative to the CWD, which is why the launcher runs
        # this module from the engine root.
        from indextts.infer_v2_5 import apply_pronunciation_annotations
        from indextts.utils.front import TextNormalizer
        from indextts.utils.tokenizer import get_tokenizer
        from omegaconf import OmegaConf

        self.torch = torch
        self.torchaudio = torchaudio
        self.device = device
        self.cfg = OmegaConf.load(model_dir / "config.yaml")

        self.tokenizer = get_tokenizer(multilingual=True, model_dir=str(model_dir))
        self.apply_pron = apply_pronunciation_annotations
        self.text_process = TextNormalizer(enable_glossary=True)
        self.text_process.load()
        glossary = model_dir / "glossary.yaml"
        if glossary.is_file():
            self.text_process.load_glossary_from_yaml(str(glossary))

        # Inference segments Japanese with this; ratio 0 matches inference and
        # keeps extraction deterministic.
        from indextts.utils.ja_g2p import JapaneseG2PProcessor

        self.ja_segment = JapaneseG2PProcessor(g2p_ratio=0).process_ja_text

        if text_only:
            return

        from indextts.codec.models import EnhancedCodec
        from indextts.gpt.model_v2 import UnifiedVoice
        from indextts.s2mel.modules.audio import mel_spectrogram
        from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
        from indextts.utils.checkpoint import load_checkpoint
        from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel

        w2v_dir = model_dir / "hf_cache" / "w2v-bert-2.0"
        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
            w2v_dir, local_files_only=True
        )
        self.semantic_model = (
            Wav2Vec2BertModel.from_pretrained(w2v_dir, local_files_only=True).to(device).eval()
        )
        stats = torch.load(model_dir / self.cfg.w2v_stat, weights_only=True)
        self.semantic_mean = stats["mean"].to(device)
        self.semantic_std = torch.sqrt(stats["var"]).to(device)

        self.semantic_codec = EnhancedCodec(**self.cfg.semantic_codec, cfg=self.cfg.semantic_codec)
        self.semantic_codec.load_checkpoint(str(model_dir / "codec.pth"))
        self.semantic_codec = self.semantic_codec.to(device).eval()

        campplus = CAMPPlus(feat_dim=80, embedding_size=CAMPPLUS_DIM)
        campplus.load_state_dict(
            torch.load(
                model_dir / "hf_cache" / "campplus_cn_common.bin",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.campplus = campplus.to(device).eval()

        # Only the emotion encoder is used here, but the checkpoint is one blob.
        # bf16 keeps it at 1.6 GB so it fits beside w2v-bert on the 8 GB card.
        gpt = UnifiedVoice(**self.cfg.gpt, spk_cond_mode="campplus")
        load_checkpoint(gpt, str(model_dir / self.cfg.gpt_checkpoint))
        self.gpt = gpt.to(device).eval().bfloat16()

        spect = self.cfg.s2mel["preprocess_params"]["spect_params"]
        fmax = spect.get("fmax", "None")
        self.mel_fn: Callable[[Any], Any] = lambda x: mel_spectrogram(
            x,
            n_fft=spect["n_fft"],
            win_size=spect["win_length"],
            hop_size=spect["hop_length"],
            num_mels=spect["n_mels"],
            sampling_rate=self.cfg.s2mel["preprocess_params"]["sr"],
            fmin=spect.get("fmin", 0),
            fmax=None if fmax == "None" else 8000,
            center=False,
        )
        self.mel_sr = int(self.cfg.s2mel["preprocess_params"]["sr"])

    def text_ids(self, transcript: str, lang: str) -> list[int]:
        """Token ids for one transcript, through inference's own text pipeline.

        `infer_generator` cleans, normalises, lowercases, segments Japanese, and
        re-tags before it encodes. Encoding the raw transcript instead trains the
        model on tokens inference can never emit: sentence-initial `I` is 286 raw
        and 741 lowercased, and 135 of 1,962 corpus rows differ.
        """
        from vox_serve.backends.segment import preprocess

        # The server's own copy of that pipeline, so a language it does not
        # normalise (ja) is not normalised here either.
        text = preprocess(
            transcript,
            text_process=self.text_process,
            apply_pron=self.apply_pron,
            lang=lang,
            segment_ja=self.ja_segment,
        )
        if transcript.strip() and not text.strip():
            # normalize() returns "" when its sub-normalizers failed to load,
            # which would otherwise write a row that is nothing but the prefix.
            raise SystemExit(f"ERROR: text normalizer produced nothing for {transcript!r}")
        return list(self.tokenizer.encode(f"<|{lang}|> " + text, allowed_special="all"))

    def w2v(self, audio_16k: Any) -> Any:
        """Standardised hidden_states[17], the semantic feature everything reads."""
        inputs = self.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
        out = self.semantic_model(
            input_features=inputs["input_features"].to(self.device),
            attention_mask=inputs["attention_mask"].to(self.device),
            output_hidden_states=True,
        )
        return (out.hidden_states[W2V_LAYER] - self.semantic_mean) / self.semantic_std

    def style(self, audio_16k: Any) -> Any:
        feat = self.torchaudio.compliance.kaldi.fbank(
            audio_16k.to(self.device), num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat = feat - feat.mean(dim=0, keepdim=True)
        return self.campplus(feat.unsqueeze(0))

    def emovec(self, w2v_feat: Any) -> Any:
        """Emotion vector for one clip.

        Passes the true frame count. Inference passes `spk_cond_emb.shape[-1]`,
        which on a (B, T, 1024) tensor is 1024 rather than T: harmless for an
        unpadded batch of one, wrong the moment a batch is padded.
        """
        lens = self.torch.tensor([w2v_feat.shape[1]], device=self.device)
        return self.gpt.get_emovec(w2v_feat.bfloat16(), lens).float()

    def clip(self, wav_path: Path | list[Path], gap_s: float = 0.0) -> dict[str, Any]:
        """Features for one clip, or for several joined end to end.

        Joining happens in the waveform, not in the features: w2v-bert and the
        semantic codec are both convolutional, so concatenating their outputs
        would leave a seam where a real utterance has none.
        """
        torch = self.torch
        paths = [wav_path] if isinstance(wav_path, Path) else list(wav_path)
        parts: list[Any] = []
        rate = None
        for part_path in paths:
            audio, sr = self.torchaudio.load(str(part_path))
            if rate is None:
                rate = sr
            elif sr != rate:
                raise SystemExit(f"ERROR: {part_path} is {sr} Hz, expected {rate}")
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            if parts and gap_s:
                parts.append(torch.zeros(1, int(sr * gap_s)))
            parts.append(audio)
        audio, sr = torch.cat(parts, dim=1), rate
        audio_16k = self.torchaudio.functional.resample(audio, sr, 16000)
        audio_mel = self.torchaudio.functional.resample(audio, sr, self.mel_sr)

        with torch.no_grad():
            feat = self.w2v(audio_16k)
            codes, _ = self.semantic_codec.quantize(feat)
            style = self.style(audio_16k)
            emovec = self.emovec(feat)
            mel = self.mel_fn(audio_mel.to(self.device).float())

        return {
            "codes": codes.squeeze(0).cpu().numpy(),
            "spk": style.squeeze(0).float().cpu().numpy(),
            "emovec": emovec.squeeze(0).cpu().numpy(),
            "w2v": feat.squeeze(0).float().cpu().numpy(),
            "mel": mel.squeeze(0).float().cpu().numpy(),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav-dir", default=None, help="defaults to <manifest dir>/wavs")
    ap.add_argument("--model-dir", required=True, help="engine checkpoints dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    # Rewrites text_ids/ against an existing feature tree and nothing else.
    # Needs no GPU: a transcript or tokenizer change cannot touch audio.
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument(
        "--join-widths",
        type=int,
        nargs="*",
        default=(),
        help="also emit rows joining N consecutive clips, per N",
    )
    ap.add_argument(
        "--gap-s",
        type=float,
        default=0.2,
        help="silence between joined clips; matches the engine's interval_silence",
    )
    args = ap.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve()
    wav_dir = (
        Path(args.wav_dir).expanduser().resolve() if args.wav_dir else manifest.parent / "wavs"
    )

    import numpy as np
    import torch

    torch.manual_seed(args.seed)
    rows = load_manifest(manifest, wav_dir)
    if args.limit:
        rows = rows[: args.limit]
    missing = [r["id"] for r in rows if not r["wav"].is_file()]
    if missing:
        print(f"ERROR: {len(missing)} wavs not found under {wav_dir}, e.g. {missing[:3]}")
        return 2

    # References are drawn from real single clips only, and a joined row inherits
    # the picks of the clip it starts with. Letting joins into the pool would let
    # a 20 s row become somebody's 2-8 s emotion reference.
    picks = pick_references(rows, args.seed)
    if args.join_widths:
        windows = join_windows(rows, tuple(args.join_widths))
        joins = [joined_row(w, args.gap_s) for w in windows]
        for row, window in zip(joins, windows, strict=True):
            picks[row["id"]] = picks[window[0]["id"]]
        rows = rows + joins
        print(f"[join] widths {tuple(args.join_widths)} -> {len(joins)} extra rows")

    for name in FEAT_DIRS:
        (out_dir / name).mkdir(parents=True, exist_ok=True)

    device = "cpu" if args.text_only else ("cuda" if torch.cuda.is_available() else "cpu")
    ex = Extractor(model_dir, device, text_only=args.text_only)
    lang = args.lang.lower()

    done = 0
    code_lens, text_lens = [], []
    for i, row in enumerate(rows, 1):
        cid = row["id"]
        ids = np.asarray(ex.text_ids(row["transcript"], lang), dtype=np.int32)
        text_lens.append(len(ids))

        targets = {name: out_dir / name / f"{cid}.npy" for name in FEAT_DIRS}
        # Always rewritten. It costs nothing, and it is the one array a change
        # to the transcript or to the text pipeline can invalidate; under
        # --skip-existing it would otherwise be computed and thrown away.
        np.save(targets["text_ids"], ids)

        reuse = args.text_only or (
            args.skip_existing and all(p.is_file() for p in targets.values())
        )
        if reuse:
            if not targets["codes"].is_file():
                print(f"ERROR: --text-only needs existing features; {targets['codes']} missing")
                return 2
            code_lens.append(int(np.load(targets["codes"]).shape[0]))
            continue

        feats = ex.clip(row["wav"], args.gap_s)
        for name in ("codes", "spk", "emovec", "w2v", "mel"):
            np.save(targets[name], feats[name])
        code_lens.append(int(feats["codes"].shape[0]))
        done += 1
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}", flush=True)

    # Row manifests. Lengths live here so the trainer can bucket without
    # touching the arrays.
    counts: Counter[str] = Counter()
    for split, name in (("train", "rows_train.jsonl"), ("val", "rows_val.jsonl")):
        with (out_dir / name).open("w") as fh:
            for row, tlen, clen in zip(rows, text_lens, code_lens, strict=True):
                if row["split"] != split:
                    continue
                mel_len = int(np.load(out_dir / "mel" / f"{row['id']}.npy").shape[1])
                fh.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "text_len": tlen,
                            "code_len": clen,
                            "mel_len": mel_len,
                            "style": row["style"],
                            "duration_s": row["duration_s"],
                            **picks[row["id"]],
                        }
                    )
                    + "\n"
                )
                counts[split] += 1

    fallbacks = sum(1 for p in picks.values() if p["emo_ref_fallback"])
    by_style = Counter(r["style"] for r in rows)
    print(f"\n{len(rows)} clips ({done} extracted, {len(rows) - done} reused)")
    print(f"train {counts['train']}  val {counts['val']}")
    print(f"text ids: mean {sum(text_lens) / len(text_lens):.1f}  max {max(text_lens)}")
    print(f"codes:    mean {sum(code_lens) / len(code_lens):.1f}  max {max(code_lens)}")
    print(f"emotion-reference fallbacks (no same-style partner): {fallbacks}")
    print(f"styles: {len(by_style)}  -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
