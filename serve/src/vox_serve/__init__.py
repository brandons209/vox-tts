"""vox: an OpenAI-compatible serving layer for local TTS models.

Importing this package must stay cheap: no torch, no fastapi. `vox-train`
depends on it only for `manifest`, and the backend registry defers its heavy
imports until a backend is actually constructed.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vox-serve")
except PackageNotFoundError:  # a source checkout on sys.path, not an install
    __version__ = "0.0.0+unknown"
