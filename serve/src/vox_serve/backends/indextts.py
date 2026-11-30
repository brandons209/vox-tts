"""IndexTTS-2.5, in process.

Anything that changes the voice comes from the bundle manifest, not from here.

Every heavy import happens inside `load()`: importing this module on a machine
with no CUDA and no IndexTTS checkout must still work, because the registry
imports it by name and the test suite runs without either.

Two engine properties drive most of what follows. It emits 22.05 kHz, not the
24 kHz its paper claims. And it silently enables a low-VRAM mode on any card
under 10 GB, which re-cuts text at 40 characters and generates the pieces
independently, measured as both slower and worse, so it is forced off.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..manifest import ModelManifest
from .base import BackendError, SynthRequest, SynthResult
from .nonverbal import speakable
from .segment import balanced_cap, preprocess

log = logging.getLogger(__name__)


def pins_the_rng(seed: int) -> bool:
    """Whether this request asks for a reproducible sample.

    `SynthesisService._resolve_seed` hands back -1 when nothing pinned a seed.
    `-1` means unseeded. `torch.manual_seed(-1)` is an ordinary fixed seed, so
    the sentinel must never reach the engine: passing it through would pin every
    unseeded request to one sample.
    """
    return seed >= 0


# Measured, not taken from the paper.
SAMPLE_RATE = 22050
# The engine clamps to int16 range but hands back float; `encode()` wants float
# in [-1, 1].
INT16_FULL_SCALE = 32767.0
# Keys a training checkpoint legitimately lacks. `IndexTTS2.__init__` runs
# `post_init_gpt2_config`, which adds an `inference_model` view over the same
# tensors plus a regenerated `gpt.wte`; a checkpoint saved by the trainer
# predates both.
_POST_INIT_KEYS = ("inference_model.", "gpt.wte.weight")


def check_finetuned_state(name: str, missing: Iterable[str], unexpected: Iterable[str]) -> None:
    """Police a non-strict load of a fine-tuned checkpoint.

    A training checkpoint legitimately lacks the post-init keys; anything else
    missing, or anything unexpected, means the file is not this model and the
    base weights are still in place. `name` is the checkpoint filename.
    """
    unexplained = [k for k in missing if not k.startswith(_POST_INIT_KEYS)]
    if unexpected or unexplained:
        raise BackendError(
            f"{name} does not match this model.\n"
            f"  unexpected: {list(unexpected)[:5]}\n"
            f"  unexplained missing: {unexplained[:5]}"
        )


def check_inference_shares_gpt(gpt_module: Any) -> None:
    """Check that `inference_model` still shares tensors with `gpt`.

    It shares rather than copies, so a load into `gpt` reaches it. If that ever
    stops holding, every clip would silently be the base model.
    """
    shared = (
        gpt_module.inference_model.transformer.h[0].ln_1.weight.data_ptr()
        == gpt_module.gpt.h[0].ln_1.weight.data_ptr()
    )
    if not shared:
        raise BackendError("inference_model no longer shares weights with gpt")


class IndexTTSBackend:
    def __init__(
        self,
        manifest: ModelManifest,
        *,
        idx_root: Path | str,
        checkpoints_dir: Path | str | None = None,
        device: str = "cuda",
        is_half: bool = True,
        **_: Any,
    ) -> None:
        self.manifest = manifest
        self.idx_root = Path(idx_root).resolve()
        self.checkpoints_dir = (
            Path(checkpoints_dir) if checkpoints_dir else self.idx_root / "checkpoints"
        )
        self.device = device
        self.use_bf16 = is_half
        self._tts: Any = None
        self._apply_pron: Any = None
        self._cancelled = False
        # Stages currently holding a bundle's fine-tuned weights rather than base.
        self._tuned: set[str] = set()

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        if self._tts is not None:
            return
        # Check the checkout before touching torch, so a wrong VOX_IDX_ROOT
        # reads as a wrong VOX_IDX_ROOT rather than an ImportError.
        if not (self.idx_root / "indextts").is_dir():
            raise BackendError(f"no indextts/ under {self.idx_root}; set VOX_IDX_ROOT")
        # `infer_v2_5` sets HF_HUB_CACHE relative to the CWD at import time, so
        # the working directory has to be right before the import.
        os.chdir(self.idx_root)
        tts_cls, self._apply_pron = _import_indextts(self.idx_root)

        cfg_path = self.checkpoints_dir / "config.yaml"
        if not cfg_path.is_file():
            raise BackendError(f"no config.yaml in {self.checkpoints_dir}; set VOX_IDX_CHECKPOINTS")

        log.info("loading %s on %s from %s", self.manifest.id, self.device, self.checkpoints_dir)
        self._tts = tts_cls(
            cfg_path=str(cfg_path),
            model_dir=str(self.checkpoints_dir),
            use_bf16=self.use_bf16,
            # Another 1.2 GB, and only `use_emo_text` needs it. Emotion here
            # comes from reference audio.
            use_qwen_emo=False,
            # Without it the engine's own default is cuda:0, which ignores the
            # device this worker was given.
            device=self.device,
        )
        # Forced, not left to the auto-detect, which turns it on below 10 GB.
        self._tts.low_vram = False
        # The engine drops bf16 on CPU. Follow it, or the fine-tuned GPT below is
        # cast to bf16 while every input stays fp32.
        self.use_bf16 = bool(self._tts.use_bf16)

        self._load_finetuned("gpt_weights", self._tts.gpt)
        self._load_finetuned("s2mel_weights", self._tts.s2mel)

    def retarget(self, manifest: ModelManifest) -> None:
        """Swap both stages for another character's.

        A stage the new bundle names no checkpoint for goes back to base
        weights, which is what a zero-shot bundle runs on.

        Every bundle here sits on the same base checkpoints and the same
        `IndexTTS2`, so this reads roughly 2 GB from disk into tensors that
        already exist on the card. VRAM does not move, and neither does the
        ~11 GB of base weights.

        `self.manifest` is reassigned before the loads, since `_kwargs` and
        `_segment_cap` read `defaults` off it on every request.
        """
        if self._tts is None:
            raise BackendError("backend used before load()")
        # Failing between the two stages leaves one character's GPT over
        # another's s2mel, which no manifest describes and which cannot be
        # rolled back from here. Nothing is caught: a failed retarget gets this
        # worker process killed and reloaded, because the alternative is
        # answering in a voice that is half of each.
        self.manifest = manifest
        self._load_finetuned("gpt_weights", self._tts.gpt)
        self._load_finetuned("s2mel_weights", self._tts.s2mel)
        log.info("retargeted to %s", manifest.id)

    # -- synthesis ---------------------------------------------------------

    def synthesize(self, request: SynthRequest) -> SynthResult:
        self._cancelled = False
        result = self._infer(request, stream=False)
        if result is None:
            raise BackendError("IndexTTS returned no audio")
        rate, samples = result
        return SynthResult(sample_rate=rate, samples=_to_float32(samples))

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        """One `SynthResult` per text segment, as soon as it is decoded.

        `_segment_cap` decides the segment size, so how early the first fragment
        lands is a property of the bundle rather than of this code.
        """
        self._cancelled = False
        pending: SynthResult | None = None
        yielded = False
        # `infer(stream_return=True)` hands back a generator without running
        # anything, so engine failures surface here rather than in `_infer`.
        try:
            for fragment in self._infer(request, stream=True):
                if self._cancelled:
                    break
                if pending is not None:
                    yield pending
                    yielded = True
                pending = SynthResult(
                    sample_rate=SAMPLE_RATE, samples=_to_float32(fragment.cpu().numpy())
                )
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"IndexTTS failed: {exc}") from exc

        # The engine emits interval silence after every segment including the
        # last, so the final yield is a pad the buffered path never produces.
        # Holding one fragment back drops exactly that.
        if pending is not None and not self._cancelled and pending.samples.any():
            yield pending
            yielded = True
        if not yielded and not self._cancelled:
            raise BackendError("IndexTTS returned no audio")

    def cancel(self) -> None:
        """Stop at the next segment boundary.

        The engine exposes no stop hook, so this only sets a flag that `stream`
        checks between fragments, which is all the protocol asks for.
        """
        self._cancelled = True

    def close(self) -> None:
        """Nothing to release: the weights go when the process does."""

    # -- internals ---------------------------------------------------------

    def _infer(self, request: SynthRequest, *, stream: bool) -> Any:
        if self._tts is None:
            raise BackendError("backend used before load()")
        import torch

        text = speakable(request.text)
        kwargs = self._kwargs(request, text)
        try:
            # The engine hardcodes `do_sample=True` and seeds nothing, so a
            # reproducible clip means seeding here.
            if pins_the_rng(request.seed):
                torch.manual_seed(request.seed)
            return self._tts.infer(text=text, output_path=None, stream_return=stream, **kwargs)
        except Exception as exc:  # engine failures are not the caller's fault
            raise BackendError(f"IndexTTS failed: {exc}") from exc

    def _lang(self) -> str:
        """The bundle's language tag, upper case, as the engine wants it.

        Read from `self.manifest` per call: `retarget` swaps it.
        """
        raw = self.manifest.defaults.get("lang", "EN")
        if not isinstance(raw, str):
            raise BackendError(f"{self.manifest.id}: defaults lang must be a string, got {raw!r}")
        return raw.strip().upper() or "EN"

    def _kwargs(self, request: SynthRequest, text: str) -> dict[str, Any]:
        defaults = self.manifest.defaults
        voice = request.voice
        # `speed` multiplies rate, `duration_factor` multiplies length.
        duration_factor = float(defaults.get("duration_factor", 1.0)) / max(request.speed, 1e-3)
        if voice.primary is None:
            raise BackendError(f"{self.manifest.id}: voice {voice.name!r} has no reference audio")
        kwargs: dict[str, Any] = {
            "spk_audio_prompt": str(voice.primary),
            "lang": self._lang(),
            "duration_factor": duration_factor,
            "max_text_tokens_per_segment": self._segment_cap(text),
            "interval_silence": defaults.get("interval_silence", 200),
            "text_normalization": defaults.get("text_normalization", True),
            "verbose": False,
        }
        if voice.emo_ref is not None:
            # Without an external reference the engine uses the speaker prompt
            # as its own emotion reference and forces alpha to 1.0, so passing
            # an alpha with no reference would be a silent no-op.
            kwargs["emo_audio_prompt"] = str(voice.emo_ref)
            kwargs["emo_alpha"] = float(voice.params.get("emo_alpha", 1.0))
        kwargs.update(request.params)
        return kwargs

    # -- segmentation ------------------------------------------------------

    def _segment_cap(self, text: str) -> int:
        """A cap that cuts this text into even segments, per the bundle.

        The search itself lives in `segment.balanced_cap` so the training
        renderer can call the same code rather than reimplement it.
        """
        defaults = self.manifest.defaults
        hard = int(defaults.get("max_text_tokens_per_segment", 120))
        target = defaults.get("target_text_tokens_per_segment")
        if not target or self._tts is None:
            return hard

        return balanced_cap(
            self._preprocess(text),
            split=self._split,
            token_len=self._token_len,
            target=min(int(target), hard),
            hard=hard,
        )

    def _split(self, processed: str, cap: int) -> list[str]:
        lang = self._lang().lower()
        return list(self._tts.split_text_by_tokens(processed, cap, f"<|{lang}|> "))

    def _token_len(self, segment: str) -> int:
        lang = self._lang().lower()
        prefixed = f"<|{lang}|> " + segment
        return len(self._tts.tokenizer.encode(prefixed, allowed_special="all"))

    def _preprocess(self, text: str) -> str:
        defaults = self.manifest.defaults
        return preprocess(
            text,
            text_process=self._tts.text_process,
            apply_pron=self._apply_pron,
            lang=self._lang(),
            normalize=bool(defaults.get("text_normalization", True)),
            segment_ja=self._tts.ja_text_process.process_ja_text,
        )

    def _load_finetuned(self, key: str, module: Any) -> None:
        """Swap in a fine-tuned checkpoint, loudly.

        The engine's own loader is non-strict, so a mismatched file would
        silently leave the base model in place.
        """
        import torch

        if key not in self.manifest.backend_config:
            if key in self._tuned:
                self._restore_base(key)
            return
        path = self.manifest.weight_path(key)
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        missing, unexpected = module.load_state_dict(state, strict=False)
        check_finetuned_state(path.name, missing, unexpected)
        if key == "gpt_weights":
            check_inference_shares_gpt(module)
            module.to(self.device).eval()
            if self.use_bf16:
                module.bfloat16()
        else:
            module.to(self.device).eval()
        self._tuned.add(key)
        log.info("loaded fine-tuned %s from %s", key, path.name)

    def _restore_base(self, key: str) -> None:
        """Reload a stage's base weights in place, with the engine's own loader.

        Re-read from disk rather than kept in RAM: a host copy of both stages
        is ~2 GB held for a swap that only zero-shot bundles need.
        """
        from indextts.s2mel.modules.commons import load_checkpoint2
        from indextts.utils.checkpoint import load_checkpoint

        tts = self._tts
        if key == "gpt_weights":
            # `inference_model` shares these tensors, so it follows.
            load_checkpoint(tts.gpt, tts.gpt_path)
        else:
            path = Path(tts.model_dir) / tts.cfg.s2mel_checkpoint
            load_checkpoint2(tts.s2mel, None, str(path), load_only_params=True)
        self._tuned.discard(key)
        log.info("restored base %s", key)


def _to_float32(samples: Any) -> Any:
    """Engine output -> mono float32 in [-1, 1].

    Buffered inference returns int16 shaped (N, 1); streaming yields float
    already scaled to int16 range and shaped (1, N).

    The int16 round-trip is not redundant on the streaming side. The engine
    finishes its buffered path with `wav.type(torch.int16)`, which truncates,
    and yields the streaming path the same values unrounded. Rounding those
    instead leaves the two bodies differing by an LSB on most samples.
    """
    array = np.asarray(samples)
    if array.ndim > 1:
        array = array.reshape(-1)
    return (array.astype(np.int16).astype(np.float32) / INT16_FULL_SCALE).astype(np.float32)


def _import_indextts(idx_root: Path) -> tuple[Any, Any]:
    if str(idx_root) not in sys.path:
        sys.path.insert(0, str(idx_root))
    try:
        # infer_v2_5, not infer_v2: the 2.5 checkpoints ship a tiktoken vocab
        # and no bpe.model, so the 2.x loader dies on a missing vocab_file.
        from indextts.infer_v2_5 import IndexTTS2, apply_pronunciation_annotations
    except ImportError as exc:
        raise BackendError(f"cannot import IndexTTS from {idx_root}: {exc}") from exc
    return IndexTTS2, apply_pronunciation_annotations
