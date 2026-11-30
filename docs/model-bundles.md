# Model bundles

A bundle is a directory: `model.yaml`, reference audio, and optionally
fine-tuned checkpoints. Paths in the manifest are relative to the bundle, so a
bundle is self-contained and can be mounted anywhere. `VOX_MODELS_DIR` is scanned
for `*/model.yaml`; there is no registry to edit.

```
models/pinkie_idx_v2/
├── model.yaml
├── gpt_e03_s1125.pth          # fine-tuned stage 1
├── s2mel_e28_s6524.pth        # fine-tuned stage 2
└── refs/
    ├── speaker.wav            # the speaker prompt
    └── emo/{happy,amused,excited,neutral,smug}.wav
```

## Keys

Required:

| Key | Meaning |
| --- | --- |
| `id` | The bundle id: what `model` and `bundle/voice` name. Must be unique; a duplicate is skipped with a warning and the first one wins. |
| `backend` | Engine name: `indextts`, `openai`, or one registered by `VOX_EXTRA_BACKENDS`. An unknown name skips the bundle. |
| `voices` | Mapping of voice name → voice spec. |

Optional:

| Key | Default | Meaning |
| --- | --- | --- |
| `display_name` | `id` | Shown in `/v1/models`. |
| `default_voice` | first voice listed | Used when a request names this bundle and no voice. Must be one of `voices`. |
| `backend_config` | `{}` | Engine-specific: checkpoints for IndexTTS, the URL for `openai`. |
| `defaults` | `{}` | Per-bundle synthesis parameters, read on every request. |

## Voices

Each voice is a speaker prompt, plus optionally an emotion prompt:

```yaml
voices:
  pinkie:
    primary: refs/speaker.wav
  pinkie_smug:
    primary: refs/speaker.wav
    emo_ref: refs/emo/smug.wav
    params:
      emo_alpha: 0.4
```

| Key | Meaning |
| --- | --- |
| `primary` | The speaker reference clip. Required for every backend that conditions on audio. IndexTTS takes its timbre from this file. |
| `emo_ref` | An emotion reference separate from the speaker prompt. Optional. |
| `params` | Free-form per-voice parameters, handed to the backend with every request. IndexTTS reads `emo_alpha` (see below); the `openai` backend reads `upstream_voice`. |

IndexTTS uses the speaker prompt as its own emotion reference when there is no
`emo_ref`, and forces alpha to 1.0 in that case, so `emo_alpha` with no
`emo_ref` is a silent no-op. The shipped bundles use `emo_alpha: 0.4`, which
adds enough of the emotion reference to color the delivery without overriding
the speaker.

In the shipped bundles, one character's voices share a speaker prompt and differ
only by `emo_ref`: `pinkie`, `pinkie_happy`, `pinkie_amused`, `pinkie_excited`,
`pinkie_neutral` and `pinkie_smug` are one persona with five emotion readings
and a plain one.

## IndexTTS

### `backend_config`

| Key | Meaning |
| --- | --- |
| `gpt_weights` | Fine-tuned GPT checkpoint, a path inside the bundle. This stage sets timing and delivery. |
| `s2mel_weights` | Fine-tuned s2mel checkpoint. This stage maps semantic codes to mel, so it carries timbre. |

A stage the bundle does not name runs on the **base weights**. So an empty
`backend_config` is a zero-shot bundle: the voice comes entirely from
`refs/speaker.wav`, with no training. Naming only `gpt_weights` gives a
fine-tuned delivery over the base model's timbre.

On a retarget, a stage the new bundle does not name is reset to the base file
rather than left on the previous bundle's checkpoint, which is what lets a
worker move between zero-shot and fine-tuned bundles.

A checkpoint whose keys do not match the model is a hard error that names the
unexpected and missing keys. The engine's own loader is non-strict and would
silently keep the base weights instead. Keys the engine adds after loading
(`inference_model.*`, `gpt.wte.weight`) are expected to be absent from a
training checkpoint.

### `defaults`

Every key is read per request; the table shows the default used when a bundle
leaves it out. These settings change how the voice sounds and how the text is
cut, so they live in the bundle rather than in server settings.

| Key | Code default | What it does |
| --- | --- | --- |
| `lang` | `"EN"` | Passed to the engine, and used for token counting and segmentation. The engine lowercases the text for `ja`, `zh`, `zhen` and `en`, and additionally segments `ja` into morphemes. |
| `duration_factor` | `1.0` | Multiplies length: `1.1` is 10% slower. The request's `speed` divides it, so `speed: 2` halves the duration. |
| `max_text_tokens_per_segment` | `120` | The hard cap on a segment. See [Segmentation](#segmentation). |
| `target_text_tokens_per_segment` | *(unset)* | Picks the segment count. See [Segmentation](#segmentation). |
| `interval_silence` | `200` | Silence inserted between segments, in the engine's units. |
| `text_normalization` | `true` | Number and abbreviation normalization. Applied for `zh`, `zhen` and `en` only (the engine's own list). |

The shipped bundles all set:

```yaml
defaults:
  lang: EN
  duration_factor: 1.0
  text_normalization: true
  target_text_tokens_per_segment: 40
  max_text_tokens_per_segment: 120
  interval_silence: 200
```

Because `target_text_tokens_per_segment` sets the segment size, it also sets how
early the first fragment of a streamed response arrives.

## Segmentation

Long text is cut into segments, each synthesized on its own. Two keys shape the
cut, and they do different jobs:

- `max_text_tokens_per_segment` is the hard cap. The engine packs each segment
  greedily up to it and leaves the remainder to the last one, so the cap limits
  segment size without evening the segments out.
- `target_text_tokens_per_segment` picks the segment *count*: the count a cap
  equal to the target would give. The server then tries every cap up to the
  target that still gives that count and keeps the one with the smallest spread
  between segments, the lowest cap on a tie. Unset, the engine's greedy packing
  at the hard cap is used as-is.

Text short enough for one segment is left alone. On a 92-token input, a cap of 40
gives segments of 39, 38 and 19 tokens while 37 gives 26, 37 and 33. The shipped
bundles use `40`, and in listening tests the even cut won every time.

## The `openai` backend

An `openai` bundle proxies to another OpenAI-compatible speech server, such as
Kokoro-FastAPI, a container on another host, or a vendor API. It has no weights
and no reference audio.

`backend_config`:

| Key | Default | Meaning |
| --- | --- | --- |
| `url` | *(required)* | The upstream's base URL, e.g. `http://kokoro:8880/v1`. `/audio/speech` is appended. |
| `model` | `id` | The upstream's model name. |
| `api_key_env` | *(empty)* | Name of an environment variable holding a bearer token. |
| `sample_rate` | `24000` | The upstream's PCM rate. |
| `timeout_s` | `120.0` | Per-request upstream timeout. |

`sample_rate` and `timeout_s` must be positive when set. A response over 64 MiB
(about 23 minutes of 24 kHz audio) is refused as an error.

Voices carry no `primary`. Each names the upstream's own voice as
`upstream_voice`, either directly on the voice or under `params`. A voice that
has neither fails validation with a message naming the voice.

```yaml
id: kokoro
backend: openai
backend_config:
  url: http://kokoro:8880/v1
  model: kokoro
voices:
  heart:
    upstream_voice: af_heart
```

Point a worker at it: `VOX_WORKERS=cpu@kokoro`. The backend always asks the
upstream for `response_format: "pcm"` and `stream: true`, because raw PCM needs
no decoding or resampling before this server encodes it. Auth, aliases, voice
names, every response format, streaming and routing all still apply. Seed
reproducibility and emotion references are lost, because the backend sends the
upstream neither a seed nor reference audio. See [adding-an-engine.md](adding-an-engine.md).

## Validation at startup

Every bundle is parsed and checked when the server starts. A bundle that fails is
skipped with a warning (`skipping bundle <dir>: <why>`) and the rest keep
serving, so one broken bundle costs only its own voices. Failure cases:

- Missing `id`, `backend` or `voices`; `voices` not a mapping; a voice not a mapping.
- Unknown `backend`.
- A voice with no `primary` (for a backend that conditions on audio), or no
  `upstream_voice` (for `openai`).
- `default_voice` not among the voices.
- A reference file that does not exist; the message lists every missing path.
- A reference file that exists but will not decode: every clip is opened with
  `soundfile` at startup, so an unreadable WAV is a startup error rather than a
  mid-request one.
- A duplicate `id`: the first bundle found is kept, the second is skipped.

If no bundle is usable, the server refuses to start. A bundle id that is also an
engine name is logged as a warning: the bundle wins, and that engine cannot be
named as a `model`.

## Retargeting

One worker holds one engine and can point it at any other bundle of **the same
engine**, whatever checkpoints the two bundles name.

Every bundle of one engine shares the same ~11 GB of base weights and the same
loaded model, so a swap reads roughly 2 GB of fine-tuned files from disk into
tensors that already exist on the card. VRAM use does not change. A request naming a
bundle the worker is not holding pays that swap as part of the same job; the cost
is reported as `last_retarget_s` on `/health`.

For the `openai` backend a swap costs nothing: a bundle is only a URL and a set
of voice names, so one worker can serve every such bundle.

A worker **pinned** to a bundle (`VOX_WORKERS=0@pinkie_idx_v2`) never swaps, and a
bundle outside a worker's scope (a different engine, so a different base model)
is refused with a 400 naming both.

## Examples

Zero-shot: one clip per voice, no training, base weights for both stages.

```yaml
id: dmitri
backend: indextts
display_name: Dmitri (zero-shot)
default_voice: dmitri
voices:
  dmitri:
    primary: refs/dmitri.wav
```

Fine-tuned, with emotion voices:

```yaml
id: pinkie_idx_v2
backend: indextts
display_name: Pinkie Pie (EN, IndexTTS-2.5 v2)
default_voice: pinkie
backend_config:
  gpt_weights: gpt_e03_s1125.pth
  s2mel_weights: s2mel_e28_s6524.pth
defaults:
  lang: EN
  duration_factor: 1.0
  text_normalization: true
  target_text_tokens_per_segment: 40
  max_text_tokens_per_segment: 120
  interval_silence: 200
voices:
  pinkie:
    primary: refs/speaker.wav
  pinkie_excited:
    primary: refs/speaker.wav
    emo_ref: refs/emo/excited.wav
    params:
      emo_alpha: 0.4
```

[training.md](training.md) covers how those checkpoints are produced and
chosen.
