"""Route torchaudio.load through soundfile, for every process in the image.

torchaudio 2.11 made torchcodec a hard requirement for `.load()`, and the
prebuilt torchcodec wheel has CUDA symbol mismatches with this torch+cu128
build. Reading through soundfile avoids torchcodec entirely, for the engine and
for anything else in the image that calls it.

Python imports this automatically when it is on the path, so it must stay
silent and must not fail the interpreter if the dependencies are absent.
"""

try:
    import soundfile as _sf
    import torch as _torch
    import torchaudio as _ta

    def _sf_load(path, *args, **kwargs):
        data, rate = _sf.read(str(path), dtype="float32", always_2d=True)
        return _torch.from_numpy(data.T).contiguous(), rate

    _ta.load = _sf_load
except ImportError:
    pass
