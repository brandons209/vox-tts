"""Fine-tune the IndexTTS-2.5 GPT (text -> semantic token) stage.

There is no upstream training code for 2.5, but the model already carries
everything needed: `get_logits(..., return_latent=False)` returns both heads'
logits pre-permuted for cross-entropy. So the loss below is the shipped
`UnifiedVoice.forward()` with that flag flipped, plus one correction --
`forward()` never adds `lang_embedding`, while `prepare_gpt_inputs()` does at
inference, so a verbatim copy would train against a text representation the
model is never given.

The emotion path is excluded from the optimizer. `emovec` is precomputed during
extraction, so those modules take no gradient anyway, and leaving them alone keeps
the alpha response that the listening tests actually selected for.

Reads the feature tree written by `vox-idx-prep`. Launched by
`vox-idx-finetune`, which supplies the engine venv and working directory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

TEXT_LOSS_WEIGHT = 0.2
MEL_LOSS_WEIGHT = 0.8
IGNORE = -100


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def needs_final_validation(step: int, last_validated: int, val_every_steps: int) -> bool:
    """Whether the state a run stopped on still has to be scored and saved.

    `--max-steps` rarely lands on a `--val-every-steps` boundary, and the step
    cadence only fires on multiples, so without this the last steps are trained
    and then discarded: at 2200 and 150 the newest checkpoint is
    written at 2100 and the final 100 steps go nowhere. Shared with
    `train_s2mel` so the two cannot drift on it.
    """
    return bool(val_every_steps) and step != last_validated


def epochs_for_step_budget(steps_per_epoch: int, epochs: int, max_steps: int) -> int:
    """Epochs to run so `--max-steps` is what stops the run, not the ceiling.

    The epoch ceiling is a backstop. On a small corpus it binds first and
    truncates the step budget: 100 steps/epoch ends a 4,000-step GPT run at
    epoch 40, well inside the ceiling it is meant to sit under.
    """
    if not max_steps:
        return epochs
    return max(epochs, -(-max_steps // steps_per_epoch))


class FeatureRows:
    """Rows plus the .npy tree they point into.

    A row names three clips: itself, a speaker reference and an emotion
    reference. Every array is stored once per clip, so pairing costs no disk and
    the references can be re-drawn by regenerating the manifest alone.
    """

    def __init__(self, feats: Path, rows: list[dict[str, Any]]) -> None:
        self.feats = feats
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        import numpy as np

        r = self.rows[i]

        def load(kind: str, cid: str) -> Any:
            return np.load(self.feats / kind / f"{cid}.npy")

        return {
            "text_ids": load("text_ids", r["id"]).astype("int64"),
            "codes": load("codes", r["id"]).astype("int64"),
            "spk": load("spk", r["spk_ref_id"]).astype("float32"),
            "emo": load("emovec", r["emo_ref_id"]).astype("float32"),
            "base": load("emovec", r["spk_ref_id"]).astype("float32"),
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    import torch

    b = len(batch)
    tmax = max(len(x["text_ids"]) for x in batch)
    mmax = max(len(x["codes"]) for x in batch)
    text = np.zeros((b, tmax), dtype="int64")
    codes = np.zeros((b, mmax), dtype="int64")
    for i, x in enumerate(batch):
        text[i, : len(x["text_ids"])] = x["text_ids"]
        codes[i, : len(x["codes"])] = x["codes"]
    return {
        "text": torch.from_numpy(text),
        "codes": torch.from_numpy(codes),
        "text_lens": torch.tensor([len(x["text_ids"]) for x in batch]),
        "code_lens": torch.tensor([len(x["codes"]) for x in batch]),
        "spk": torch.from_numpy(np.stack([x["spk"] for x in batch])),
        "emo": torch.from_numpy(np.stack([x["emo"] for x in batch])),
        "base": torch.from_numpy(np.stack([x["base"] for x in batch])),
    }


class LengthBuckets:
    """Batches of similarly-sized rows, in a fresh order every epoch.

    Rows are sorted by code length and cut into batches, so padding inside any
    one batch is small. The batch *order* is reshuffled per epoch, so the model
    does not see every short row before every long one.
    """

    def __init__(self, rows: list[dict[str, Any]], batch_size: int, seed: int) -> None:
        order = sorted(range(len(rows)), key=lambda i: rows[i]["code_len"])
        self.batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[list[int]]:
        batches = list(self.batches)
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return len(self.batches)


def mask_targets(targets: Any, lengths: Any, ignore: int = IGNORE) -> Any:
    """Supervise the real tokens plus exactly one stop, ignore the rest.

    Padding was already overwritten with stop tokens upstream, so without this
    a short row in a padded batch trains mostly on repeated stop tokens.
    """
    import torch

    positions = torch.arange(targets.shape[1], device=targets.device).unsqueeze(0)
    keep = positions <= lengths.unsqueeze(1).to(targets.device)
    return targets.masked_fill(~keep, ignore)


def compute_losses(
    gpt: Any, batch: dict[str, Any], device: Any, lang_id: int, rng: Any
) -> tuple[Any, Any, float]:
    # The two losses come back as tensors: the caller needs `.backward()` on the
    # first, so they cannot be narrowed to float here.
    """`UnifiedVoice.forward()` with return_latent=False, plus lang_embedding."""
    import torch
    import torch.nn.functional as F

    text = batch["text"].to(device)
    codes = batch["codes"].to(device)
    text_lens = batch["text_lens"].to(device)
    code_lens = batch["code_lens"].to(device)
    spk = batch["spk"].to(device)
    emo = batch["emo"].to(device)
    base = batch["base"].to(device)

    # Inference feeds base + alpha*(emo - base); alpha=0.4 is what listening
    # picked, so training only at 1.0 would never visit the operating point.
    alpha = torch.rand(spk.shape[0], 1, device=device, generator=rng)
    emo_vec = base + alpha * (emo - base)

    cond = gpt.spk_emb_proj(spk)
    if cond.ndim != 3:
        cond = cond.unsqueeze(1)
    zeros = torch.zeros(cond.size(0), 2, cond.size(2), device=device, dtype=cond.dtype)
    conds = torch.cat((cond + emo_vec.unsqueeze(1), zeros), dim=1)

    text = gpt.set_text_padding(text, text_lens)
    text = F.pad(text, (0, 1), value=gpt.stop_text_token)
    codes = gpt.set_mel_padding(codes, code_lens)
    codes = F.pad(codes, (0, 1), value=gpt.stop_mel_token)

    text_in, text_tgt = gpt.build_aligned_inputs_and_targets(
        text, gpt.start_text_token, gpt.stop_text_token
    )
    mel_in, mel_tgt = gpt.build_aligned_inputs_and_targets(
        codes, gpt.start_mel_token, gpt.stop_mel_token
    )

    langs = torch.full((text_in.shape[0],), lang_id, dtype=torch.long, device=device)
    text_emb = (
        gpt.text_embedding(text_in)
        + gpt.text_pos_embedding(text_in)
        + gpt.lang_embedding(langs).unsqueeze(1)
    )
    mel_emb = gpt.mel_embedding(mel_in) + gpt.mel_pos_embedding(mel_in)

    text_logits, mel_logits = gpt.get_logits(
        conds, text_emb, gpt.text_head, mel_emb, gpt.mel_head, return_latent=False
    )

    text_tgt = mask_targets(text_tgt, text_lens)
    mel_tgt = mask_targets(mel_tgt, code_lens)
    text_loss = F.cross_entropy(text_logits.float(), text_tgt, ignore_index=IGNORE)
    mel_loss = F.cross_entropy(mel_logits.float(), mel_tgt, ignore_index=IGNORE)

    with torch.no_grad():
        valid = mel_tgt != IGNORE
        top1 = ((mel_logits.argmax(dim=1) == mel_tgt) & valid).sum() / valid.sum().clamp(min=1)

    return text_loss, mel_loss, top1.item()


def build_model(model_dir: Path, device: str) -> tuple[Any, Any]:
    from indextts.gpt.model_v2 import UnifiedVoice
    from indextts.utils.checkpoint import load_checkpoint
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(model_dir / "config.yaml")
    gpt = UnifiedVoice(**cfg.gpt, spk_cond_mode="campplus")
    load_checkpoint(gpt, str(model_dir / cfg.gpt_checkpoint))
    return gpt.to(device), cfg


def trainable_parameters(gpt: Any) -> tuple[Any, int, int]:
    """Everything but the emotion encoder chain, which gets no gradient here."""
    frozen = ("emo_conditioning_encoder", "emo_perceiver_encoder", "emovec_layer", "emo_layer")
    kept, skipped = [], 0
    for name, p in gpt.named_parameters():
        if name.startswith(frozen):
            p.requires_grad_(False)
            skipped += p.numel()
        else:
            kept.append(p)
    return kept, sum(p.numel() for p in kept), skipped


def save_checkpoint(gpt: Any, path: Path) -> None:
    """bf16 weights only. Training never builds `inference_model`, so assert it."""
    import torch

    state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in gpt.state_dict().items()}
    stray = [k for k in state if k.startswith("inference_model.")]
    if stray:
        raise SystemExit(f"ERROR: unexpected inference_model keys in state dict: {stray[:3]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def infer_lang_id(
    model_dir: Path, feats: Path, train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]
) -> tuple[str, int]:
    """The language embedding the data asks for, read off the rows themselves.

    Extraction prefixes every `text_ids` row with its `<|xx|>` tag, so the rows
    state which language embedding inference will feed them. A flag for it would
    be a second, drift-prone source: a Japanese corpus trained against the
    English embedding that way.
    """
    import numpy as np
    from indextts.utils.tokenizer import LANGUAGE_DICT, get_tokenizer, lang_to_token

    tokenizer = get_tokenizer(multilingual=True, model_dir=str(model_dir))
    # Only tags the tokenizer encodes as a single token are usable: the rest are
    # not registered specials and would never appear at position 0.
    tag_ids = {}
    for code in LANGUAGE_DICT:
        ids = tokenizer.encode(f"<|{code}|>", allowed_special="all")
        if len(ids) == 1:
            tag_ids[ids[0]] = code

    codes: set[str] = set()
    for row in train_rows + val_rows:
        first = int(np.load(feats / "text_ids" / f"{row['id']}.npy")[0])
        if first not in tag_ids:
            raise SystemExit(
                f"ERROR: row {row['id']}: text_ids starts with {first}, which is not a "
                "language tag; re-extract with the current pipeline"
            )
        codes.add(tag_ids[first])
    if len(codes) != 1:
        raise SystemExit(f"ERROR: rows disagree on the language tag: {sorted(codes)}")
    code = codes.pop()
    return code, lang_to_token(code)


def evaluate(
    gpt: Any, loader: Any, device: Any, lang_id: int, rng: Any
) -> tuple[float, float, float]:
    import torch

    gpt.eval()
    tl = ml = acc = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            with torch.amp.autocast(device, dtype=torch.bfloat16):
                t, m, a = compute_losses(gpt, batch, device, lang_id, rng)
            tl += t.item()
            ml += m.item()
            acc += a
            n += 1
    gpt.train()
    n = max(n, 1)
    return tl / n, ml / n, acc / n


def add_common_args(ap: argparse.ArgumentParser, *, epochs: int, batch_size: int) -> None:
    """Flags both trainers take, with the same meaning in each.

    `--epochs` and `--batch-size` are shared flags with stage-specific defaults,
    so the caller supplies them. `--save-every` and `--dry-run` stay in each
    trainer: their help describes that stage's step-0 report and checkpoint
    numbering.
    """
    ap.add_argument("--feats", required=True)
    ap.add_argument("--model-dir", required=True, help="engine checkpoints dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--exp-name", required=True, help="checkpoint name prefix")
    ap.add_argument("--epochs", type=int, default=epochs)
    ap.add_argument("--batch-size", type=int, default=batch_size)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=5, help="epochs between checkpoints")
    # The optimum is a step count, not an epoch, and steps/epoch scales with the
    # corpus: a 585-step optimum is epoch 5 of a 117-step epoch but lands inside
    # epoch 2 of a corpus three times the size. Gating on steps is what keeps a
    # bigger speaker's optimum from falling between two checkpoints. 0 keeps the
    # per-epoch behaviour.
    ap.add_argument("--val-every-steps", type=int, default=0, help="0 = validate per epoch")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = run --epochs to the end")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, epochs=60, batch_size=16)
    ap.add_argument("--dry-run", action="store_true", help="report step-0 loss and exit")
    # Only worth it once rows differ wildly in length, i.e. with joined
    # long-form rows. Off by default because it changes which rows share a
    # batch, and so what a given seed reproduces.
    ap.add_argument("--bucket", action="store_true", help="batch rows of similar length together")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from transformers import get_cosine_schedule_with_warmup

    feats = Path(args.feats).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load_rows(feats / "rows_train.jsonl")
    val_rows = load_rows(feats / "rows_val.jsonl")
    lang_code, lang_id = infer_lang_id(model_dir, feats, train_rows, val_rows)
    batching: dict[str, Any] = {"batch_size": args.batch_size, "shuffle": True, "drop_last": False}
    if args.bucket:
        # A 20 s joined row padded into a batch of 2 s rows wastes ~90% of the
        # attention it pays for. Grouping by length keeps the short rows cheap
        # and confines the expensive batches to the few rows that need them.
        batching = {"batch_sampler": LengthBuckets(train_rows, args.batch_size, args.seed)}
    train_loader = DataLoader(
        FeatureRows(feats, train_rows),
        collate_fn=collate,
        num_workers=args.num_workers,
        **batching,
    )
    val_loader = DataLoader(
        FeatureRows(feats, val_rows),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
    )

    gpt, _ = build_model(model_dir, device)
    gpt.train()
    params, n_train, n_frozen = trainable_parameters(gpt)
    # Sampling alpha off a dedicated generator keeps it independent of the
    # shuffle order, so a rerun at the same seed sees the same alphas.
    rng = torch.Generator(device=device).manual_seed(args.seed)

    steps_per_epoch = len(train_loader)
    epochs = epochs_for_step_budget(steps_per_epoch, args.epochs, args.max_steps)
    total_steps = steps_per_epoch * epochs
    if args.max_steps:
        # The cosine schedule has to decay over the run that actually happens,
        # not the one --epochs would have given.
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)
    writer = SummaryWriter(str(out_dir / "logs"))

    print(f"[data] train {len(train_rows)}  val {len(val_rows)}")
    print(f"[model] trainable {n_train / 1e6:.2f}M  frozen {n_frozen / 1e6:.2f}M")
    print(f"[schedule] {steps_per_epoch} steps/epoch, {total_steps} steps total")
    print(f"[lang] {lang_code} -> embedding {lang_id}")
    if args.val_every_steps:
        print(f"[schedule] validating and checkpointing every {args.val_every_steps} steps")

    # Step 0 against the pretrained weights. A mel loss near ln(8194)=9.01 means
    # the conditioning layout or the lang embedding is wrong, and nothing after
    # this point would be worth reading.
    first = next(iter(train_loader))
    with torch.no_grad(), torch.amp.autocast(device, dtype=torch.bfloat16):
        t0, m0, a0 = compute_losses(gpt, first, device, lang_id, rng)
    print(f"[step0] text {t0.item():.4f}  mel {m0.item():.4f}  top1 {a0:.4f}  (random mel = 9.01)")
    if args.dry_run:
        return 0

    best_val = math.inf
    step = 0
    epoch = 0
    # The last step scored, so a run whose --max-steps does not land on the
    # cadence can still score its final state. See the tail of the epoch loop.
    last_validated = 0

    def validate(epoch: int, step: int, *, numbered: bool) -> tuple[float, float]:
        """Score the val set, keep the best, and optionally keep this point too."""
        nonlocal best_val
        vt, vm, va = evaluate(gpt, val_loader, device, lang_id, rng)
        writer.add_scalar("val/mel_loss", vm, step)
        writer.add_scalar("val/text_loss", vt, step)
        writer.add_scalar("val/mel_top1", va, step)
        if vm < best_val:
            best_val = vm
            save_checkpoint(gpt, out_dir / f"{args.exp_name}_best.pth")
        if numbered:
            save_checkpoint(gpt, out_dir / f"{args.exp_name}_e{epoch:02d}_s{step:04d}.pth")
        return vm, va

    for epoch in range(1, epochs + 1):
        started = time.time()
        run_t = run_m = run_a = 0.0
        # Counted rather than assumed: --max-steps cuts the last epoch short, and
        # dividing its total by a full epoch's worth of steps reports a train
        # loss that looks like a sudden improvement and is arithmetic.
        epoch_steps = 0
        for batch in train_loader:
            with torch.amp.autocast(device, dtype=torch.bfloat16):
                text_loss, mel_loss, top1 = compute_losses(gpt, batch, device, lang_id, rng)
                loss = TEXT_LOSS_WEIGHT * text_loss + MEL_LOSS_WEIGHT * mel_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_steps += 1
            run_t += text_loss.item()
            run_m += mel_loss.item()
            run_a += top1
            if step % 50 == 0:
                writer.add_scalar("train/mel_loss", mel_loss.item(), step)
                writer.add_scalar("train/text_loss", text_loss.item(), step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)

            if args.val_every_steps and step % args.val_every_steps == 0:
                vm, va = validate(epoch, step, numbered=True)
                last_validated = step
                print(f"[e{epoch:03d} s{step:05d}] val mel {vm:.4f} top1 {va:.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break

        n = max(epoch_steps, 1)
        done = bool(args.max_steps and step >= args.max_steps)
        if args.val_every_steps:
            # Already validated on the step cadence; scoring again here would
            # cost a val pass to print the same number twice.
            print(
                f"[e{epoch:03d} s{step:05d}] train mel {run_m / n:.4f} "
                f"top1 {run_a / n:.4f} | {time.time() - started:.0f}s",
                flush=True,
            )
        else:
            vm, va = validate(
                epoch, step, numbered=(epoch % args.save_every == 0 or epoch == epochs or done)
            )
            print(
                f"[e{epoch:03d} s{step:05d}] train mel {run_m / n:.4f} top1 {run_a / n:.4f} | "
                f"val mel {vm:.4f} top1 {va:.4f} | {time.time() - started:.0f}s",
                flush=True,
            )
        if done:
            print(f"[schedule] reached --max-steps {args.max_steps}", flush=True)
            break

    if needs_final_validation(step, last_validated, args.val_every_steps):
        vm, va = validate(epoch, step, numbered=True)
        print(f"[e{epoch:03d} s{step:05d}] val mel {vm:.4f} top1 {va:.4f} (final)", flush=True)

    writer.close()
    print(f"\n[done] best val mel loss {best_val:.4f}; checkpoints in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
