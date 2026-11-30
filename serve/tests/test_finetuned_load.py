"""The shared fine-tuned checkpoint checks, without torch.

The engine is not installed here, so the checks are exercised against tiny
objects that only expose `data_ptr`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vox_serve.backends.base import BackendError
from vox_serve.backends.indextts import check_finetuned_state, check_inference_shares_gpt


def test_allowed_post_init_keys_pass() -> None:
    """A training checkpoint predates `post_init_gpt2_config`, so those keys are
    legitimately missing."""
    check_finetuned_state(
        "gpt.pth",
        ["inference_model.transformer.h.0.ln_1.weight", "gpt.wte.weight"],
        [],
    )


def test_unexpected_keys_are_refused() -> None:
    with pytest.raises(BackendError, match="does not match"):
        check_finetuned_state("gpt.pth", [], ["bpe_tokenizer.decoder"])


def test_unexplained_missing_keys_are_refused() -> None:
    """A missing key outside the post-init set means the file is not this model,
    and the base weights are still loaded."""
    with pytest.raises(BackendError, match="unexplained missing"):
        check_finetuned_state("gpt.pth", ["gpt.h.0.ln_1.weight"], [])


def test_s2mel_refuses_any_missing_key() -> None:
    """s2mel has no post-init keys, so nothing is excused there."""
    with pytest.raises(BackendError, match="does not match"):
        check_finetuned_state("s2mel.pth", ["bigvgan.conv_first.weight"], [])


class _Tensor:
    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _Layer:
    def __init__(self, ptr: int) -> None:
        self.ln_1 = SimpleNamespace(weight=_Tensor(ptr))


def gpt_module(shared: bool) -> object:
    """A gpt module whose `inference_model` view does or does not alias `gpt`."""
    ptr = 1 if shared else 2
    return SimpleNamespace(
        inference_model=SimpleNamespace(transformer=SimpleNamespace(h=[_Layer(1)])),
        gpt=SimpleNamespace(h=[_Layer(ptr)]),
    )


def test_shared_weights_pass() -> None:
    check_inference_shares_gpt(gpt_module(True))


def test_copied_weights_are_refused() -> None:
    """If the view stopped aliasing, a gpt load would never reach inference_model
    and every clip would be the base voice."""
    with pytest.raises(BackendError, match="shares weights"):
        check_inference_shares_gpt(gpt_module(False))
