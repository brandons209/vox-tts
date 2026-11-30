"""Configuration, entirely from the environment.

Every knob is a `VOX_`-prefixed variable so the container needs nothing but an
env file.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class WorkerSpec:
    """One entry of `VOX_WORKERS`: which card, and what it starts on.

    `device` is a GPU index as a string ("0", "1", ...) or "cpu". `model` is
    the optional `@` target: a bundle id, an alias, or an engine name.
    """

    device: str
    model: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOX_",
        env_file=".env",
        extra="ignore",
        # `model_aliases` would otherwise collide with pydantic's namespace.
        protected_namespaces=(),
    )

    # -- service ----------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = "info"
    api_keys: str = ""

    # -- catalog ----------------------------------------------------------
    models_dir: Path = Path("/models")
    default_model: str = ""
    default_voice: str = ""
    model_aliases: str = ""

    # -- backend ----------------------------------------------------------
    # One synthesis worker per entry, as `<gpu>[@<model>]`: `0,1` runs one
    # worker per card on the default bundle, `0,0,1@bundle_b` runs two on the
    # first card and one on the second starting at `bundle_b`. `cpu` is a valid
    # `<gpu>`. Naming a bundle pins that worker to it; naming an engine lets
    # that worker retarget across the engine.
    workers: str = "0"
    half: bool = True
    # Run one throwaway synthesis before reporting ready. CUDA graph capture on
    # the first call costs ~20 s, which would otherwise land on a real request.
    warmup: bool = True
    idx_root: Path = Path("/opt/index-tts")
    # 11 GB of base weights, bind-mounted rather than baked into the image.
    idx_checkpoints: Path | None = None
    # Backends shipped outside this package, for a child process to import.
    extra_backends: str = ""
    # A per-engine interpreter, for engines that pin incompatible versions of
    # torch and friends: `indextts=/venv/idx/bin/python,other=/venv/o/bin/python`.
    # The child runs `python -m vox_serve.worker`, so vox-serve itself has to be
    # installed in that virtualenv too.
    backend_python: str = ""

    # -- request handling -------------------------------------------------
    default_format: str = "mp3"
    # Send audio as it is decoded rather than waiting for the whole utterance.
    # Only mp3, opus, aac and pcm can stream; wav and flac always buffer.
    stream: bool = True
    max_input_chars: int = Field(default=1000, ge=1)
    # Per worker, not per server: a request queued on one worker is not waiting
    # behind a synthesis on another card.
    max_queue: int = Field(default=4, ge=0)
    request_timeout_s: float = Field(default=120.0, gt=0)
    # Weights on a cold disk can take minutes to reach the GPU.
    load_timeout_s: float = Field(default=1800.0, gt=0)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    ffmpeg_bin: str = "ffmpeg"

    @cached_property
    def idx_checkpoints_dir(self) -> Path:
        """Where the base weights live: the override, else inside the checkout."""
        return self.idx_checkpoints or self.idx_root / "checkpoints"

    @cached_property
    def api_key_set(self) -> frozenset[str]:
        """Accepted bearer tokens. Empty means authentication is disabled."""
        return frozenset(k.strip() for k in self.api_keys.split(",") if k.strip())

    @cached_property
    def alias_map(self) -> dict[str, str]:
        """`tts-1=pinkie_idx_v2,tts-1-hd=pinkie_idx_v2` -> a dict."""
        return _pairs(self.model_aliases)

    @cached_property
    def extra_backend_map(self) -> dict[str, str]:
        """`fake=tests.fakes:ChildFake,other=pkg.mod:Cls` -> a dict."""
        return _pairs(self.extra_backends)

    @cached_property
    def backend_python_map(self) -> dict[str, str]:
        """`indextts=/venv/a/bin/python,other=/venv/b/bin/python` -> a dict."""
        return _pairs(self.backend_python)

    def backend_python_for(self, backend: str) -> str | None:
        """The interpreter a worker running `backend` should use, if any."""
        return self.backend_python_map.get(backend)

    @cached_property
    def worker_specs(self) -> list[WorkerSpec]:
        """`0, 0,1@bundle_b` -> the specs, in order, worker index 0 upward.

        The order is the worker index, and a repeated `<gpu>` is deliberate: two
        workers on one card is how a small model fills a big GPU.
        """
        specs: list[WorkerSpec] = []
        for raw in self.workers.split(","):
            entry = raw.strip()
            if not entry:
                raise ValueError(f"VOX_WORKERS has an empty entry in {self.workers!r}")
            device, _, model = entry.partition("@")
            device, model = device.strip(), model.strip()
            if not device:
                raise ValueError(f"VOX_WORKERS entry {entry!r} names no device")
            if device != "cpu" and not (device.isdigit() and int(device) >= 0):
                raise ValueError(
                    f"VOX_WORKERS entry {entry!r}: device must be a non-negative GPU index or 'cpu'"
                )
            if "@" in entry and not model:
                raise ValueError(f"VOX_WORKERS entry {entry!r} names no model after '@'")
            specs.append(WorkerSpec(device=device, model=model or None))
        return specs

    def backend_options(self, device: str) -> dict[str, object]:
        """Constructor keywords for the backend.

        `create_backend` passes these straight through as `**kwargs`, so only
        what the engine reads belongs here. `device` comes from the worker, not
        from the settings: each worker is told which card it owns.
        """
        return {
            "device": device,
            "is_half": self.half,
            "idx_root": self.idx_root,
            "checkpoints_dir": self.idx_checkpoints_dir,
        }


def _pairs(raw: str) -> dict[str, str]:
    """`a=1,b=2` -> {"a": "1", "b": "2"}; blank or half-empty entries are skipped.

    Map fields stay strings on the model and get parsed here, because
    pydantic-settings would otherwise JSON-decode them.
    """
    pairs: dict[str, str] = {}
    for pair in raw.split(","):
        name, _, value = pair.partition("=")
        name, value = name.strip(), value.strip()
        if name and value:
            pairs[name] = value
    return pairs
