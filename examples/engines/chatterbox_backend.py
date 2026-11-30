"""A vox-serve backend for Chatterbox, as an operator-registered engine.

Not part of the package and not imported by the tests: nothing here runs
without `pip install chatterbox-tts`. It is a worked example of the smallest
engine that can be added: one class over the upstream's Python API, with the
heavy imports kept inside `load()` so the module is importable anywhere.

Register it from the environment, and give it its own interpreter, because it
pins torch itself:

    VOX_EXTRA_BACKENDS=chatterbox=chatterbox_backend:ChatterboxBackend
    VOX_BACKEND_PYTHON=chatterbox=/venv/chatterbox/bin/python
    PYTHONPATH=/path/to/this/directory

It pins torch==2.6.0, which is the situation a per-engine virtualenv exists
for.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from vox_serve.backends.base import BackendError, SynthRequest, SynthResult
from vox_serve.manifest import ModelManifest

# The upstream's own defaults, which is what a bare bundle should sound like.
DEFAULTS = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8}


class ChatterboxBackend:
    """One loaded Chatterbox model, serving the voices of its bundle.

    The engine has no streaming API, so `stream` yields the whole utterance as
    one fragment: the caller still gets a response, it just arrives at once.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        *,
        device: str = "cuda",
        **_: Any,
    ) -> None:
        self.manifest = manifest
        self.device = device
        self._model: Any = None

    def load(self) -> None:
        # torch, transformers and the model itself arrive here, not at import:
        # the registry imports this module by name to build a backend, and the
        # test suite and the parent process have none of it installed.
        from chatterbox.tts import ChatterboxTTS

        self._model = ChatterboxTTS.from_pretrained(device=self.device)

    def retarget(self, manifest: ModelManifest) -> None:
        # Chatterbox has no fine-tuned checkpoints to swap: a voice is a
        # reference clip, which every request carries. Only the manifest moves.
        self.manifest = manifest

    def cancel(self) -> None:
        """A no-op: the engine has no stop hook and renders a clip in one call."""

    def close(self) -> None:
        self._model = None

    def synthesize(self, request: SynthRequest) -> SynthResult:
        if self._model is None:
            raise BackendError("backend used before load()")
        import torch

        if request.seed >= 0:
            torch.manual_seed(request.seed)
        voice = request.voice
        if voice.primary is None:
            raise BackendError(f"{self.manifest.id}: voice {voice.name!r} has no reference audio")

        settings = {**DEFAULTS, **self.manifest.defaults, **dict(request.params)}
        try:
            wave = self._model.generate(
                request.text,
                audio_prompt_path=str(voice.primary),
                exaggeration=float(settings["exaggeration"]),
                cfg_weight=float(settings["cfg_weight"]),
                temperature=float(settings["temperature"]),
            )
        except BackendError:
            raise
        except Exception as exc:  # engine failures are not the caller's fault
            raise BackendError(f"Chatterbox failed: {exc}") from exc

        # `generate` returns a (1, N) tensor at the model's own rate.
        samples = wave.squeeze(0).detach().cpu().numpy().astype("float32")
        return SynthResult(sample_rate=int(self._model.sr), samples=samples)

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        yield self.synthesize(request)
