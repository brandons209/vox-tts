"""Entry point: `python -m vox_serve` or the `vox-serve` script.

With no subcommand, or `serve`, this runs the web service. `fetch` is the
one-shot base-weights download a fresh machine needs before the service can load
a model; it lives in `fetch.py`, which imports nothing heavy.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import uvicorn
from fastapi import FastAPI

from . import fetch
from .api import create_app
from .catalog import CatalogError
from .settings import Settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vox-serve", description="OpenAI-compatible TTS serving.")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("serve", help="run the web service (the default)")

    get = sub.add_parser("fetch", help="download the IndexTTS base weights")
    get.add_argument(
        "--checkpoints",
        metavar="DIR",
        default=None,
        help="where to write them; defaults to VOX_IDX_CHECKPOINTS, "
        "else <VOX_IDX_ROOT>/checkpoints",
    )
    get.add_argument("--repo", default=fetch.DEFAULT_REPO, help="Hugging Face repo id")
    get.add_argument(
        "--revision",
        default=None,
        help="branch, tag or commit of that repo; defaults to its default branch",
    )
    return parser


def run_server(settings: Settings, app: FastAPI) -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


def _startup_error(exc: BaseException) -> int:
    """A bad configuration is fatal, and under a restart policy a traceback
    repeating in the log is noise. One line, and a non-zero exit."""
    print("vox-serve: " + " ".join(str(exc).split()), file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # Everything that reads configuration, so a bad env value or an unusable
    # models dir is reported here rather than as a traceback.
    try:
        settings = Settings()
        if args.command == "fetch":
            return fetch.run(args.checkpoints, args.repo, args.revision, settings)
        app = create_app(settings)
    except (CatalogError, ValueError) as exc:
        return _startup_error(exc)
    run_server(settings, app)
    return 0


if __name__ == "__main__":
    sys.exit(main())
