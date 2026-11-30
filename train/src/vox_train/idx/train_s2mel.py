"""Fine-tune the IndexTTS-2.5 s2mel stage (semantic tokens -> mel).

This is the stage that carries timbre: the GPT only chooses semantic tokens, and
everything about how the voice actually *sounds* is produced here from the
reference mel and the CAMPPlus style vector. The conditional flow-matching loss
ships in the repo (`CFM.forward`), so no loss has to be invented, only the
data recipe, which has no upstream precedent.

A training row is one clip split at mel frame P: the CFM carves the prompt out
of the target mel itself, so nothing needs pairing. `mu` is assembled the way
inference assembles it: prompt half from raw w2v features, target half from
decoded semantic codes. A self-consistent shortcut using decoded codes for both
would train against something inference never feeds.

Three frame rates are in play and mixing them up is silent: w2v 50 Hz, semantic
codes 25 Hz, mel 86.13 Hz.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vox_train.idx.train_gpt import (
    add_common_args,
    epochs_for_step_budget,
    load_rows,
    needs_final_validation,
)

MEL_PER_W2V = 1.72  # 86.13 Hz mel / 50 Hz w2v, as hardcoded by the engine
PROMPT_MIN, PROMPT_MAX = 0.2, 0.4  # fraction of the clip used as prompt


class MelRows:
    def __init__(
        self,
        feats: Path,
        rows: list[dict[str, Any]],
        min_mel: int,
        max_mel: int = 0,
        exclude_joins: bool = True,
    ) -> None:
        self.feats = feats
        # A prompt plus a target has to leave something on both sides.
        kept = [r for r in rows if r["mel_len"] >= min_mel]
        # A joined row is several clips glued with 200 ms of silence, which is
        # not what this stage models: the recipe is one clip split into prompt
        # and target. The length curriculum exists for the GPT stage, which
        # decides duration; s2mel maps codes to mel and gains nothing from it.
        # The shipped s2mel checkpoints trained on the un-joined tree for that reason.
        self.joins_dropped = 0
        if exclude_joins:
            before = len(kept)
            kept = [r for r in kept if not r["id"].startswith("join")]
            self.joins_dropped = before - len(kept)
        # Anything longer than the caches `setup_caches` allocated cannot be
        # attended over. Dropping it here is the difference between a clear
        # count and a CUDA OOM several minutes into a run.
        self.long_dropped = 0
        if max_mel:
            before = len(kept)
            kept = [r for r in kept if r["mel_len"] <= max_mel]
            self.long_dropped = before - len(kept)
        self.rows = kept

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        import numpy as np

        r = self.rows[i]
        return {
            "mel": np.load(self.feats / "mel" / f"{r['id']}.npy").astype("float32"),
            "w2v": np.load(self.feats / "w2v" / f"{r['id']}.npy").astype("float32"),
            "codes": np.load(self.feats / "codes" / f"{r['id']}.npy").astype("int64"),
            "spk": np.load(self.feats / "spk" / f"{r['id']}.npy").astype("float32"),
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    import torch

    b = len(batch)
    tmax = max(x["mel"].shape[1] for x in batch)
    cmax = max(len(x["codes"]) for x in batch)
    mel = np.zeros((b, 80, tmax), dtype="float32")
    codes = np.zeros((b, cmax), dtype="int64")
    for i, x in enumerate(batch):
        mel[i, :, : x["mel"].shape[1]] = x["mel"]
        codes[i, : len(x["codes"])] = x["codes"]
    return {
        "mel": torch.from_numpy(mel),
        "codes": torch.from_numpy(codes),
        "mel_lens": torch.tensor([x["mel"].shape[1] for x in batch]),
        "code_lens": torch.tensor([len(x["codes"]) for x in batch]),
        "w2v": [torch.from_numpy(x["w2v"]) for x in batch],
        "spk": torch.from_numpy(np.stack([x["spk"] for x in batch])),
    }


def build_mu(
    s2mel: Any, decode: Callable[[Any], Any], batch: dict[str, Any], device: Any, rng: Any
) -> tuple[Any, Any]:
    """Per row: prompt half from w2v, target half from decoded codes.

    Decoding the whole code sequence and slicing the *result* avoids the
    convolutional boundary artefact that slicing the codes first would leave at
    the join.
    """
    import torch

    lr = s2mel.models["length_regulator"]
    mel_lens = batch["mel_lens"]
    tmax = int(mel_lens.max())
    b = len(mel_lens)

    mus = torch.zeros(b, tmax, 512, device=device)
    prompt_lens = torch.zeros(b, dtype=torch.long)
    for i in range(b):
        total = int(mel_lens[i])
        frac = PROMPT_MIN + (PROMPT_MAX - PROMPT_MIN) * torch.rand(1, generator=rng).item()
        p = max(1, min(total - 1, int(total * frac)))
        pw = max(1, round(p / MEL_PER_W2V))

        w2v = batch["w2v"][i].to(device).unsqueeze(0)[:, :pw]
        prompt = lr(w2v, ylens=torch.LongTensor([p]).to(device), f0=None)[0]

        codes = batch["codes"][i][: int(batch["code_lens"][i])].to(device).unsqueeze(0)
        decoded = decode(codes)
        tail = decoded[:, min(pw, decoded.shape[1] - 1) :]
        target = lr(tail, ylens=torch.LongTensor([total - p]).to(device), f0=None)[0]

        mus[i, :total] = torch.cat([prompt, target], dim=1)[0, :total]
        prompt_lens[i] = p
    return mus, prompt_lens


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, epochs=40, batch_size=8)
    ap.add_argument("--min-mel", type=int, default=40)
    ap.add_argument(
        "--include-joins",
        action="store_true",
        help="train on joined rows too; they are off-recipe for this stage and blow up O(T^2)",
    )
    # Longest clip is 8.768 s -> 755 mel frames, so this is generous. It sizes a
    # T x T causal mask, hence not just left at the engine's 8192.
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import torch
    from indextts.codec.models import EnhancedCodec
    from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from transformers import get_cosine_schedule_with_warmup

    feats = Path(args.feats).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load(model_dir / "config.yaml")

    codec = EnhancedCodec(**cfg.semantic_codec, cfg=cfg.semantic_codec)
    codec.load_checkpoint(str(model_dir / "codec.pth"))
    codec = codec.to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)

    s2mel = MyModel(cfg.s2mel)
    s2mel, _, _, _ = load_checkpoint2(
        s2mel,
        None,
        str(model_dir / cfg.s2mel_checkpoint),
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )
    s2mel = s2mel.to(device)
    s2mel.train()
    # The DiT cannot run at all until its rotary tables exist. Inference does
    # this in IndexTTS2.__init__ and it is easy to miss here. DiT.setup_caches
    # already forwards use_kv_cache=False, and .train() suppresses the KV cache
    # anyway, so this allocates only freqs_cis and the causal mask.
    s2mel.models["cfm"].estimator.setup_caches(
        max_batch_size=args.batch_size, max_seq_length=args.max_seq_len
    )

    def decode(codes: Any) -> Any:
        with torch.no_grad():
            return codec.decode(codes)

    train_rows = load_rows(feats / "rows_train.jsonl")
    val_rows = load_rows(feats / "rows_val.jsonl")
    keep = {
        "min_mel": args.min_mel,
        "max_mel": args.max_seq_len,
        "exclude_joins": not args.include_joins,
    }
    train_set = MelRows(feats, train_rows, **keep)
    val_set = MelRows(feats, val_rows, **keep)
    # Both splits, because they are filtered identically and reporting only the
    # train side understates what was excluded.
    joins = train_set.joins_dropped + val_set.joins_dropped
    longs = train_set.long_dropped + val_set.long_dropped
    if joins or longs:
        print(
            f"[data] dropped {joins} joined rows and {longs} rows over "
            f"{args.max_seq_len} mel frames, across train and val"
        )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
    )

    params = [p for p in s2mel.parameters() if p.requires_grad]
    steps_per_epoch = len(train_loader)
    epochs = epochs_for_step_budget(steps_per_epoch, args.epochs, args.max_steps)
    total_steps = steps_per_epoch * epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)
    writer = SummaryWriter(str(out_dir / "logs"))
    rng = torch.Generator().manual_seed(args.seed)

    print(f"[data] train {len(train_loader.dataset)}  val {len(val_loader.dataset)}")
    print(f"[model] trainable {sum(p.numel() for p in params) / 1e6:.2f}M")
    print(f"[schedule] {steps_per_epoch} steps/epoch, {total_steps} steps total")
    if args.val_every_steps:
        print(f"[schedule] validating and checkpointing every {args.val_every_steps} steps")

    def step_loss(batch: dict[str, Any]) -> Any:
        mel = batch["mel"].to(device)
        style = batch["spk"].to(device)
        mus, prompt_lens = build_mu(s2mel, decode, batch, device, rng)
        loss, _ = s2mel.models["cfm"](
            mel,
            batch["mel_lens"].to(device),
            prompt_lens.to(device),
            mus,
            style,
        )
        return loss

    with torch.no_grad():
        l0 = step_loss(next(iter(train_loader)))
    print(f"[step0] cfm loss {l0.item():.4f}")
    if args.dry_run:
        return 0

    best_val = math.inf
    step = 0
    epoch = 0
    # The last step scored, so a run whose --max-steps does not land on the
    # cadence can still score its final state. See the tail of the epoch loop.
    last_validated = 0

    def validate(epoch: int, step: int, *, numbered: bool) -> float:
        """Score the val set, keep the best, and optionally keep this point too.

        Validation runs in train() mode deliberately. BASECFM.forward calls
        `self.estimator(y, prompt, x_lens, t, style, mu, prompt_lens)`, but
        DiT.forward's seventh parameter is `mask_content: bool`, so prompt_lens
        lands in a boolean slot. Under train() the guard
        `if not self.training and mask_content` short-circuits and never sees
        it; under eval() it raises "Boolean value of Tensor ... is ambiguous".
        Dropout stays on, which lifts val loss a little, but identically every
        time, so the curve is still comparable across checkpoints.
        """
        nonlocal best_val
        vtot = vn = 0
        with torch.no_grad():
            for batch in val_loader:
                vtot += step_loss(batch).item()
                vn += 1
        vloss = vtot / max(vn, 1)
        writer.add_scalar("val/cfm_loss", vloss, step)

        state = {k: v.detach().float().cpu() for k, v in s2mel.state_dict().items()}
        if vloss < best_val:
            best_val = vloss
            torch.save(state, out_dir / f"{args.exp_name}_best.pth")
        if numbered:
            torch.save(state, out_dir / f"{args.exp_name}_e{epoch:02d}_s{step:04d}.pth")
        return vloss

    for epoch in range(1, epochs + 1):
        started = time.time()
        run = 0.0
        # --max-steps truncates the last epoch, so the divisor has to be what
        # actually ran; a full epoch's worth would report a phantom improvement.
        epoch_steps = 0
        for batch in train_loader:
            loss = step_loss(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_steps += 1
            run += loss.item()
            if step % 50 == 0:
                writer.add_scalar("train/cfm_loss", loss.item(), step)

            if args.val_every_steps and step % args.val_every_steps == 0:
                vloss = validate(epoch, step, numbered=True)
                last_validated = step
                print(f"[e{epoch:03d} s{step:05d}] val {vloss:.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break

        done = bool(args.max_steps and step >= args.max_steps)
        if args.val_every_steps:
            print(
                f"[e{epoch:03d} s{step:05d}] train {run / max(epoch_steps, 1):.4f} | "
                f"{time.time() - started:.0f}s",
                flush=True,
            )
        else:
            vloss = validate(
                epoch, step, numbered=(epoch % args.save_every == 0 or epoch == epochs or done)
            )
            print(
                f"[e{epoch:03d} s{step:05d}] train {run / max(epoch_steps, 1):.4f} | "
                f"val {vloss:.4f} | {time.time() - started:.0f}s",
                flush=True,
            )
        if done:
            print(f"[schedule] reached --max-steps {args.max_steps}", flush=True)
            break

    if needs_final_validation(step, last_validated, args.val_every_steps):
        vloss = validate(epoch, step, numbered=True)
        print(f"[e{epoch:03d} s{step:05d}] val {vloss:.4f} (final)", flush=True)

    writer.close()
    print(f"\n[done] best val cfm loss {best_val:.4f}; checkpoints in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
