"""IndexTTS-2.5 feature extraction.

  vox-idx-prep --manifest <prepared>/manifest_clean.csv --out-dir <feats>

One pass over the corpus writes every tensor both training stages need, keyed
by clip id, so a paired training row costs no extra disk. The recipe is read off
the inference path rather than guessed: features that do not match what
inference builds would train the model on something it is never given.

Extraction runs under the engine venv (see `idx_launch`); this module only
builds the command.
"""

from __future__ import annotations

import argparse
import sys

from vox_train import idx_launch

MODULE = "vox_train.idx.extract"

# Widths for the long-form join pass. Off by default: joining is an answer to
# long-form degradation, not something every corpus wants.
DEFAULT_JOIN_WIDTHS = "2,3,4,6,8"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav-dir", default=None, help="defaults to <manifest dir>/wavs")
    ap.add_argument("--out-dir", required=True)
    idx_launch.add_model_dir(ap)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    # Rewrites text_ids/ against an existing feature tree and nothing else.
    # Needs no GPU: a transcript or tokenizer change cannot touch audio.
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument(
        "--join-widths",
        default="",
        help=f"comma-separated, e.g. {DEFAULT_JOIN_WIDTHS}; empty disables joining",
    )
    ap.add_argument("--gpu", default="0", help="CUDA index; feature extraction fits a small card")
    args = ap.parse_args(argv)

    widths = parse_widths(args.join_widths)
    cmd = idx_launch.build_command(
        MODULE,
        {
            "manifest": args.manifest,
            "wav_dir": args.wav_dir,
            "out_dir": args.out_dir,
            "model_dir": idx_launch.model_dir(args),
            "lang": args.lang,
            "seed": args.seed,
            "limit": args.limit or None,
            "skip_existing": args.skip_existing,
            "text_only": args.text_only,
            "join_widths": list(widths) or None,
        },
    )
    # Text-only touches no model, so it should not claim a card.
    idx_launch.run(cmd, idx_launch.build_env("" if args.text_only else args.gpu))
    return 0


def parse_widths(raw: str) -> tuple[int, ...]:
    """`"2,3,4"` -> `(2, 3, 4)`. Rejects 1, which would not be a join."""
    widths = tuple(int(p) for p in raw.split(",") if p.strip())
    bad = [w for w in widths if w < 2]
    if bad:
        raise SystemExit(f"--join-widths must all be >= 2, got {bad}")
    return widths


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
