"""IndexTTS-2.5 feature extraction, training and rendering.

Everything in here runs under the *engine's* virtualenv, not vox-train's: it
imports torch and the `indextts` package, and it expects the engine root as its
working directory because `infer_v2_5` sets `HF_HUB_CACHE` relative to the CWD
at import time. `vox_train.idx_launch` is what arranges both.

Consequently none of it is exercised by `make test`: the coverage config omits
this package. The pure logic these modules depend on lives outside, in
`vox_train.idx_rows`.
"""
