# Adding a TTS engine

There are three ways to add an engine, cheapest first. Which one fits depends on
what API the engine already has.

## 1. Config only: the `openai` backend

If the engine already serves OpenAI's `POST /v1/audio/speech`, as Kokoro-FastAPI
does, you write no code. A bundle points at it:

```yaml
# models/kokoro/model.yaml
id: kokoro
backend: openai
backend_config:
  url: http://kokoro:8880/v1      # the backend appends /audio/speech
  model: kokoro                   # the upstream's model name
  api_key_env: KOKORO_API_KEY     # optional: env var holding a bearer token
  sample_rate: 24000              # optional; OpenAI's pcm rate is the default
  timeout_s: 120                  # optional
voices:
  heart:
    upstream_voice: af_heart      # sent as `voice`; no reference audio
  bella:
    upstream_voice: af_bella
```

Then add a worker for it: `VOX_WORKERS=0,cpu@kokoro` keeps the GPU worker for
the IndexTTS bundles and adds a CPU worker for this one.

[model-bundles.md](model-bundles.md#the-openai-backend) documents every
`backend_config` key, the `upstream_voice` rule, and which server features this
backend keeps.

Turn `VOX_WARMUP` off for these bundles. A warmup synthesis here is only a
network call, and the startup probe already logs an upstream that is not
answering.

## 2. One adapter class

An engine with a Python API needs one class, constructed as
`MyBackend(manifest, **options)`. The protocol is a `manifest` attribute and
six methods:

```python
class MyBackend:
    manifest: ModelManifest                            # the bundle it serves now
    def load(self) -> None: ...                        # weights, once, off the loop
    def retarget(self, manifest) -> None: ...          # switch to another bundle of this engine
    def synthesize(self, request) -> SynthResult: ...  # text + voice -> audio
    def stream(self, request):  yield self.synthesize(request)
    def cancel(self) -> None: ...                      # set a flag; clear it when a call starts
    def close(self) -> None: ...
```

For a zero-shot engine `retarget` only reassigns `self.manifest`; the voice's
reference clip arrives with every request.

`request` arrives fully resolved: text, a `VoiceSpec` (its `primary` is the
reference clip), a seed, a speed, and per-voice `params`. `SynthResult` is a
sample rate and mono float32 in [-1, 1]. Raise `BackendError` when generation
fails; the service turns it into a 500 and restarts nothing.

`request.text` is the caller's text, stripped but not rewritten: `*giggles*` and
`hehe` arrive as typed, because the server uses the rewrite only to validate
input. An engine that reads text literally should call
`vox_serve.backends.nonverbal.speakable(request.text)` itself, as the IndexTTS
backend does.

Register it by name, with no edit to this package:

    VOX_EXTRA_BACKENDS=chatterbox=chatterbox_backend:ChatterboxBackend

The class is imported only inside the worker child, so its dependencies need to
be installed only there. Put the heavy imports in `load()`, and put the
adapter's directory on `PYTHONPATH` so the child can import it.

An operator backend cannot drop `primary` from its voices. Only the shipped
backends named in `backends/registry.REFERENCE_FREE` (currently only `openai`) may
omit it. Detecting a class attribute on an operator backend would mean importing
the operator's engine into every process that reads a manifest, which is what
the lazy registry exists to avoid. An engine that conditions on audio should
keep `primary` and read it as the reference clip.

`examples/engines/chatterbox_backend.py` is a complete adapter for
`chatterbox-tts` in 51 lines of code, not counting blanks, comments and
docstrings. It maps `voice.primary` to `audio_prompt_path`, maps `voice.params`
and the bundle's `defaults` to `exaggeration`, `cfg_weight` and `temperature`,
seeds `torch` when the request asks for a reproducible sample, and squeezes the
engine's `(1, N)` tensor down to samples at `model.sr`. For comparison, the
shipped `openai` backend, streaming included, is 247 lines by the same count.

## 3. A separate virtualenv per engine

Engines pin their own torch, and two engines with different pins cannot share a
process. So a worker can run under another interpreter entirely:

    VOX_BACKEND_PYTHON=indextts=/venv/idx/bin/python,chatterbox=/venv/chatterbox/bin/python

A worker whose home bundle uses that backend spawns its child with that
interpreter. The child runs `python -m vox_serve.worker`, so vox-serve itself has
to be installed in that virtualenv, but the engine's dependencies do not have to
be installed anywhere else.
