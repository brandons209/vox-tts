"""IndexTTS-2.5 fine-tune launcher.

  vox-idx-finetune [gpt|s2mel|all] --feats <dir> --out-dir <dir>

The two stages do disjoint jobs and are gated separately. The GPT stage turns
text into 25 Hz semantic tokens and so decides timing and prosody; s2mel turns
those tokens into a mel and so decides timbre. Proven rather than assumed: with
the seed fixed, swapping the s2mel checkpoint leaves clip durations identical to
two decimal places while the audio differs.

Neither stage has upstream training code, but both losses ship in the engine:
`get_logits(..., return_latent=False)` for the GPT and `CFM.forward` for s2mel.
Only the data recipe is ours.
"""

from __future__ import annotations

import argparse
import sys

from vox_train import idx_launch

GPT_MODULE = "vox_train.idx.train_gpt"
S2MEL_MODULE = "vox_train.idx.train_s2mel"

# VRAM: the GPT stage is 652M trainable parameters, ~11 GB in AdamW before
# activations, so it needs a 24 GB card. s2mel is 103M and fits a much smaller
# card, as does feature extraction. Nothing here needs multi-GPU.
GPT_EPOCHS = 20
GPT_BATCH = 16
GPT_LR = 1e-5
# Steps, not epochs, because steps/epoch scales with the corpus size while the
# optimum does not: a corpus three times the size reaches the same point inside
# a third of the epochs. Gating on steps keeps that optimum from falling between
# two checkpoints. Measured optima on the shipped bundles span roughly 600 to
# 6,500 steps, and runs whose last checkpoint won outright are runs that stopped
# while still improving, so the budget is set generously and the validation
# curve is what picks the checkpoint.
GPT_MAX_STEPS = 4000
GPT_VAL_EVERY = 150

# High enough that the step budget is what actually stops the run: a low epoch
# cap binds first on a small corpus, which is the thing the step budget exists to
# stop happening.
S2MEL_EPOCHS = 40
S2MEL_BATCH = 8
S2MEL_LR = 1e-5
# This stage wants more rather than less: its validation loss keeps falling well
# past where the GPT stage bottoms out.
S2MEL_MAX_STEPS = 8000
S2MEL_VAL_EVERY = 500


def report_schedule(stage: str, options: dict[str, object]) -> None:
    """Print the schedule and how to read it.

    Epochs are a ceiling and the step budget is the real control, so the
    checkpoint to keep is the one at the validation minimum, not the last one.
    """
    print(
        f"[schedule] {stage}: up to {options['max_steps']} steps "
        f"(cap {options['epochs']} epochs), batch {options['batch_size']}, "
        f"lr {options['lr']}, validating every {options['val_every_steps']}"
    )
    print(
        "[schedule] keep the checkpoint at the validation minimum; the run stopping "
        "at the budget says nothing about where that is"
    )


def stage_options(args: argparse.Namespace, stage: str) -> dict[str, object]:
    """Flags forwarded to one trainer."""
    common = {
        "feats": args.feats,
        "model_dir": idx_launch.model_dir(args),
        "out_dir": args.out_dir,
        "seed": args.seed,
        "dry_run": args.dry_run,
    }
    if stage == "gpt":
        return {
            **common,
            "exp_name": f"{args.exp_name}_gpt",
            "epochs": args.gpt_epochs,
            "batch_size": args.gpt_batch,
            "lr": args.gpt_lr,
            "save_every": args.save_every,
            "max_steps": args.gpt_max_steps,
            "val_every_steps": args.gpt_val_every,
            "bucket": args.bucket,
        }
    return {
        **common,
        "exp_name": f"{args.exp_name}_s2mel",
        "epochs": args.s2mel_epochs,
        "batch_size": args.s2mel_batch,
        "lr": args.s2mel_lr,
        "save_every": args.save_every,
        "max_steps": args.s2mel_max_steps,
        "val_every_steps": args.s2mel_val_every,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("gpt", "s2mel", "all"))
    ap.add_argument("--feats", required=True, help="feature tree from vox-idx-prep")
    ap.add_argument("--out-dir", required=True)
    # Required rather than defaulted: it names every checkpoint this run writes,
    # and any default silently produces that name's `*.pth` files for whoever
    # forgot the flag. `_gpt` and `_s2mel` are appended per stage, so pass the
    # bundle name without a stage suffix.
    ap.add_argument("--exp-name", required=True, help="bundle name, e.g. myvoice_idx_v1")
    idx_launch.add_model_dir(ap)
    ap.add_argument("--gpt-epochs", type=int, default=GPT_EPOCHS)
    ap.add_argument("--gpt-batch", type=int, default=GPT_BATCH)
    ap.add_argument("--gpt-lr", type=float, default=GPT_LR)
    ap.add_argument("--gpt-max-steps", type=int, default=GPT_MAX_STEPS)
    ap.add_argument("--gpt-val-every", type=int, default=GPT_VAL_EVERY)
    ap.add_argument("--s2mel-epochs", type=int, default=S2MEL_EPOCHS)
    ap.add_argument("--s2mel-batch", type=int, default=S2MEL_BATCH)
    ap.add_argument("--s2mel-lr", type=float, default=S2MEL_LR)
    ap.add_argument("--s2mel-max-steps", type=int, default=S2MEL_MAX_STEPS)
    ap.add_argument("--s2mel-val-every", type=int, default=S2MEL_VAL_EVERY)
    ap.add_argument("--save-every", type=int, default=5, help="epochs between checkpoints")
    ap.add_argument("--seed", type=int, default=1337)
    # Worth it once rows differ wildly in length, i.e. with joined long-form
    # rows. Off by default because it changes which rows share a batch, and so
    # what a given seed reproduces.
    ap.add_argument("--bucket", action="store_true", help="GPT: batch rows of similar length")
    ap.add_argument("--gpu", default="0", help="CUDA index; the GPT stage needs a 24 GB card")
    ap.add_argument("--dry-run", action="store_true", help="report step-0 loss and exit")
    args = ap.parse_args(argv)

    stages = ("gpt", "s2mel") if args.stage == "all" else (args.stage,)
    for stage in stages:
        module = GPT_MODULE if stage == "gpt" else S2MEL_MODULE
        options = stage_options(args, stage)
        report_schedule(stage, options)
        idx_launch.run(idx_launch.build_command(module, options), idx_launch.build_env(args.gpu))

    print("\n[done] pick the best checkpoints and update the model bundle.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
