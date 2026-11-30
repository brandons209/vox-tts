# vox-tts

vox-tts is a self-hosted text-to-speech server. `vox-serve` exposes an
OpenAI-compatible `POST /v1/audio/speech` backed by a local GPU, so any client
written for OpenAI's speech API works when pointed at `http://localhost:8080/v1`
instead of `api.openai.com`. The engine is
[IndexTTS-2.5](https://github.com/index-tts/index-tts), which takes a voice and
its emotion from reference audio: one clip gives a zero-shot voice, and
fine-tuning on a corpus gets closer to the speaker. The repo also ships
`vox-train`, the tooling for that fine-tuning, and eight My Little Pony character
voices built with it (educational and research use only; see
[License](#license--disclaimer)).

## Quickstart

You need an NVIDIA GPU with at least 8 GB of VRAM, the
[nvidia-container-toolkit](https://nvidia.github.io/nvidia-container-toolkit/),
and about 27 GB of disk (11 GB of base weights plus 16 GB of voice checkpoints).
Without a GPU it also runs on CPU, 9 to 16 times slower than real time; see
[CPU only](docs/serving.md#cpu-only) for the worker setting, the compose GPU
reservation and the timeouts it needs.

```bash
git clone https://github.com/brandons209/vox-tts && cd vox-tts
cp serve/.env.example serve/.env          # set VOX_API_KEYS at minimum
```

Download the fine-tuned voice checkpoints into `models/`, then the IndexTTS base
weights (about 11 GB) into `checkpoints/`. The first command needs the Hugging
Face CLI (`pip install -U "huggingface_hub[cli]"`) and writes each `.pth` file
into its bundle directory; the compose file mounts `models/` read-only. Run
compose from `serve/`, because that is the only place it picks up a
`docker-compose.override.yaml` if you add one.

```bash
hf download brandons209/vox-tts-mlp --local-dir models --include "*.pth"   # all eight, ~16 GB
# or only one bundle:
# hf download brandons209/vox-tts-mlp --local-dir models --include "pinkie_idx_v2/*"
cd serve
docker compose run --rm vox-tts vox-serve fetch
```

Start it and wait for the health check. First start loads the base weights and
runs one throwaway synthesis, so expect a couple of minutes of `503`
(`"status": "loading"`) before the `200`.

```bash
docker compose up -d
curl -i localhost:8080/health
```

Ask for a voice:

```bash
curl -X POST localhost:8080/v1/audio/speech \
  -H 'Authorization: Bearer <a key from VOX_API_KEYS>' \
  -H 'Content-Type: application/json' \
  -d '{"input": "Hi! I am Pinkie. Say something and I will read it out.", "voice": "pinkie"}' \
  --output pinkie.mp3
```

The response carries `X-Vox-Model`, `X-Vox-Voice`, `X-Vox-Sample-Rate` and
`X-Vox-Worker`, so a client can see which bundle answered.

## Voices

A bundle's base voice (`pinkie`) uses the speaker reference alone, and each
suffixed voice adds an emotion reference to it. `voice` accepts any name in the
table, and the server loads whichever bundle defines it.

| Bundle | Voices |
| --- | --- |
| `pinkie_idx_v2` | `pinkie`, `pinkie_neutral`, `pinkie_happy`, `pinkie_amused`, `pinkie_excited`, `pinkie_smug` |
| `applejack_idx_v1` | `applejack`, `applejack_neutral`, `applejack_happy`, `applejack_amused`, `applejack_smug` |
| `fluttershy_idx_v1` | `fluttershy`, `fluttershy_neutral`, `fluttershy_happy`, `fluttershy_amused` |
| `rainbow_dash_idx_v1` | `rainbow_dash`, `rainbow_dash_neutral`, `rainbow_dash_happy`, `rainbow_dash_amused`, `rainbow_dash_excited`, `rainbow_dash_smug` |
| `rarity_idx_v1` | `rarity`, `rarity_neutral`, `rarity_happy`, `rarity_amused`, `rarity_smug` |
| `starlight_idx_v1` | `starlight`, `starlight_neutral`, `starlight_happy`, `starlight_amused`, `starlight_smug` |
| `trixie_idx_v1` | `trixie`, `trixie_neutral`, `trixie_happy`, `trixie_smug` |
| `twilight_sparkle_idx_v1` | `twilight_sparkle`, `twilight_sparkle_neutral`, `twilight_sparkle_happy`, `twilight_sparkle_amused`, `twilight_sparkle_smug` |

All eight are English and fine-tuned on the character's dialogue from the show.
One server holds all of them, and `GET /v1/models` lists each bundle with its
voices.

## What it does

- `POST /v1/audio/speech` takes OpenAI's fields: `input`, `voice`, `model`,
  `response_format` (`mp3` `wav` `flac` `opus` `aac` `pcm`) and `speed`. Two
  non-standard fields are added: `seed` reproduces a clip byte for byte, and
  `stream` turns streaming on or off. Unknown fields are ignored, so clients
  that send `instructions` work.
- `mp3`, `opus`, `aac` and `pcm` stream: the first text segment goes out as
  soon as it is decoded. `wav` and `flac` buffer, because their headers declare
  the total length before any audio is written.
- A voice name is enough to pick a bundle: `{"voice": "rarity"}` needs no
  `model`. `model` also accepts an engine name (`indextts`), for clients whose
  model setting is global while the voice is per-request.
- Emotion voices blend an emotion reference into the speaker by a per-voice
  weight set in the bundle.
- `VOX_WORKERS` runs one worker per GPU (`0,1`), two on one card (`0,0`), a
  worker pinned to one voice so it is never swapped out (`0,1@pinkie_idx_v2`),
  or a worker on CPU (`cpu`).
- A crashed worker restarts with backoff, and `GET /health` reports every
  worker's device, bundle and timings.
- Switching to another bundle of the same engine reads its checkpoints into the
  loaded model in a couple of seconds, without a full reload.
  [`POST /v1/models/{id}/load`](docs/serving.md#post-v1modelsmodel_idload) pays
  that cost ahead of the request that needs it.
- An engine that already serves `/v1/audio/speech` is added with a bundle file
  alone (the `openai` backend). Any other engine needs one adapter class.
- `vox-train` covers training your own voice from the command line: corpus
  prep, feature extraction, fine-tuning and a listening gate.

## Docs

- [docs/serving.md](docs/serving.md): every setting, workers and GPUs,
  routing, queueing, timeouts, endpoints, streaming, client setup, troubleshooting.
- [docs/model-bundles.md](docs/model-bundles.md): the `model.yaml` reference.
- [docs/training.md](docs/training.md): training a voice end to end.
- [docs/adding-an-engine.md](docs/adding-an-engine.md): the backend protocol.

## Without Docker

```bash
pip install './serve[api,indextts]'
git clone https://github.com/index-tts/index-tts ~/index-tts
git -C ~/index-tts checkout 4f8792f          # the pinned commit
pip install -e ~/index-tts
VOX_MODELS_DIR=./models VOX_IDX_ROOT=~/index-tts \
VOX_IDX_CHECKPOINTS=~/index-tts/checkpoints \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  vox-serve fetch                            # base weights + auxiliary models
VOX_MODELS_DIR=./models VOX_IDX_ROOT=~/index-tts vox-serve
```

Everything is configured by `VOX_`-prefixed environment variables;
[`serve/.env.example`](serve/.env.example) lists the set with defaults, and
[docs/serving.md](docs/serving.md) explains each one. `ffmpeg` must be on
`PATH`, because it does every encode except WAV, FLAC and raw PCM.

## Development

```bash
python -m venv .venv
make install     # editable installs of both packages with their dev extras
make test        # ruff, mypy, and both test suites
```

The suites need no GPU, no CUDA torch and no engine checkout, and a test
enforces it by asserting that importing `vox_serve` pulls in neither torch nor
FastAPI.

## License & disclaimer

The code in this repository (`serve/`, `train/`) is MIT; see [LICENSE](LICENSE).

IndexTTS (code and weights both) is "bilibili indextts2" under the bilibili
Model Use License Agreement ([LICENSE-INDEXTTS](LICENSE-INDEXTTS)). Every
derivative of it is under that agreement too: the Docker image, the bundles
under `models/`, their fine-tuned checkpoints, and anything you train from
them. Section 4.1(a) requires a distributed derivative to state:

> Any modifications made to the original model in this Derivative Work are not
> endorsed, warranted, or guaranteed by the original right-holder of the
> original model, and the original right-holder disclaims all liability related
> to this Derivative Work.

The agreement's use restrictions (section 4) and its large-operator threshold
(section 2.2) apply to anyone who runs or redistributes those artifacts.

The voices imitate characters from *My Little Pony: Friendship is Magic* and are
provided for educational and research purposes only. My Little Pony and its
characters are trademarks and copyrights of Hasbro, Inc.; this project is not
affiliated with, endorsed by, or sponsored by Hasbro. Do not use these voices to
deceive, to impersonate a real person, or for commercial purposes. See
[NOTICE](NOTICE) for the full statement, including the provenance of the
reference and training audio.
