# An out-of-tree engine: Chatterbox

`chatterbox_backend.py` is a complete `Backend` adapter for
`pip install chatterbox-tts`. No test imports it. The engine pins
`torch==2.6.0`, so it goes in its own venv, with vox-serve installed there too
(the child runs `python -m vox_serve.worker`):

    export PYTHONPATH=/path/to/vox-tts/examples/engines
    export VOX_EXTRA_BACKENDS=chatterbox=chatterbox_backend:ChatterboxBackend
    export VOX_BACKEND_PYTHON=chatterbox=/venv/chatterbox/bin/python
    vox-serve

A bundle: `primary` becomes `audio_prompt_path`, `params` / `defaults` are the
engine's knobs (`exaggeration`, `cfg_weight`, `temperature`).

    id: chatterbox_demo
    backend: chatterbox
    voices:
      demo: {primary: refs/demo.wav, params: {exaggeration: 0.6}}
    defaults: {cfg_weight: 0.4, temperature: 0.9}
