# Serving

Reference for `vox-serve`: every setting, how requests are routed and queued,
what each endpoint returns, and the client setups that are known to work.

- [Configuration](#configuration): [service](#service),
  [catalog](#catalog), [backend](#backend), [request
  handling](#request-handling), [compose-only settings](#compose-only)
- [Workers and GPUs](#workers-and-gpus), [CPU only](#cpu-only)
- [Routing](#routing)
- [Queueing and timeouts](#queueing-and-timeouts)
- [Worker crashes and restarts](#worker-crashes-and-restarts)
- [Endpoints](#endpoints)
- [Model and voice resolution](#model-and-voice-resolution)
- [Streaming](#streaming)
- [Text rewriting](#text-rewriting)
- [Clients](#clients)
- [Troubleshooting](#troubleshooting)

## Configuration

Every setting is one `VOX_`-prefixed environment variable. A `.env` file in the
working directory is read too, which is what `serve/.env` is for. No server
setting lives in YAML; the only YAML is each bundle's `model.yaml`, described in
[model-bundles.md](model-bundles.md).

### Service

| Variable | Default | Meaning |
| --- | --- | --- |
| `VOX_HOST` | `0.0.0.0` | Bind address. |
| `VOX_PORT` | `8080` | Port. In Docker, change `VOX_HOST_PORT` on the host instead. |
| `VOX_LOG_LEVEL` | `info` | Log level for the server and its worker children. |
| `VOX_API_KEYS` | *(empty)* | Comma-separated bearer tokens. Empty disables authentication entirely; set it before exposing the port. |

Authentication is `Authorization: Bearer <token>`. A missing or unmatched token
is a 401 with `code: "invalid_api_key"`. `/health` is the one path reachable
without a token, because the container healthcheck curls it; it reveals each
worker's state, bundle, device, timings and last error, nothing else.

### Catalog

| Variable | Default | Meaning |
| --- | --- | --- |
| `VOX_MODELS_DIR` | `/models` | Directory scanned for `*/model.yaml`. Set it when running from pip. |
| `VOX_DEFAULT_MODEL` | *(the bundle in the alphabetically first directory)* | The bundle a request with no `model` starts in, and the bundle workers start on when `VOX_WORKERS` names no model. Must be a bundle id, not an engine name. |
| `VOX_DEFAULT_VOICE` | *(bundle's own)* | The voice a request with no `voice` gets, when the bundle it resolves to defines that voice; otherwise that bundle's own `default_voice`. |
| `VOX_MODEL_ALIASES` | *(empty)* | `tts-1=pinkie_idx_v2,old_id=new_id`, comma-separated. |

`tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` are aliased to the default model
automatically, so stock OpenAI clients work with no configuration. An alias maps
a name a client already sends to the bundle that answers it:
`tts-1=pinkie_idx_v2` answers `model: "tts-1"` from that bundle.

A bundle that fails validation is skipped with a warning rather than taking the
server down, so one broken bundle costs only its own voices. See
[model-bundles.md](model-bundles.md#validation-at-startup).

### Backend

| Variable | Default | Meaning |
| --- | --- | --- |
| `VOX_WORKERS` | `0` | One synthesis worker per entry, as `<gpu>[@<model>]`. See [Workers and GPUs](#workers-and-gpus). |
| `VOX_HALF` | `true` | Run the engine in bf16. Set `false` for fp32, which needs roughly twice the VRAM. |
| `VOX_WARMUP` | `true` | Run one throwaway synthesis before reporting ready. CUDA graph capture on the first real call costs ~20 s; this keeps it behind the 503 that `/health` is already returning. Turn off for `openai` bundles, where a synthesis is a network call. |
| `VOX_IDX_ROOT` | `/opt/index-tts` | The IndexTTS checkout. Must contain `indextts/`. |
| `VOX_IDX_CHECKPOINTS` | `<VOX_IDX_ROOT>/checkpoints` | The ~11 GB of base weights. A missing `config.yaml` here is the usual "engine won't load". |
| `VOX_EXTRA_BACKENDS` | *(empty)* | `name=module.path:ClassName`, comma-separated, for engines shipped outside this package. The class is imported only in the worker child, so its dependencies need to be installed only there. |
| `VOX_BACKEND_PYTHON` | *(empty)* | `indextts=/venv/idx/bin/python`, a per-engine interpreter. Engines pin their own torch, so a worker runs under the interpreter of the engine it loaded. vox-serve must be installed in that virtualenv too, because the child runs `python -m vox_serve.worker`. |

### Request handling

| Variable | Default | Meaning |
| --- | --- | --- |
| `VOX_DEFAULT_FORMAT` | `mp3` | Used when a request omits `response_format`. `mp3` matches OpenAI's own default. |
| `VOX_STREAM` | `true` | Send audio as each fragment is decoded. Per-request override: `"stream": false`. |
| `VOX_MAX_INPUT_CHARS` | `1000` | Input cap. Longer input is a 400. The engine splits long text and synthesizes each segment, so synthesis time grows with length; the cap is a resource guard. |
| `VOX_MAX_QUEUE` | `4` | Per worker: one synthesis in flight plus this many waiting. Beyond that, 503. |
| `VOX_REQUEST_TIMEOUT_S` | `120` | See [Queueing and timeouts](#queueing-and-timeouts). |
| `VOX_LOAD_TIMEOUT_S` | `1800` | How long a worker child gets to load its engine before it is killed, the worker reports `error`, and the load is retried. Raise it if the base weights sit on a slow disk. |
| `VOX_SEED` | *(unset)* | Pin a seed for every request. Unset means a fresh seed each time; set it only to reproduce output. |
| `VOX_FFMPEG_BIN` | `ffmpeg` | The ffmpeg executable. Needed for mp3, opus and aac; wav, flac and pcm are encoded in-process. |

`speed` is clamped to 0.25 to 4.0. `seed` in a request overrides `VOX_SEED`.

### Compose-only

Read by `serve/docker-compose.yaml`, not by the server.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VOX_IMAGE_TAG` | `latest` | Which image tag to run: `latest`, `X.Y.Z`, `X.Y`, `main`, `sha-<commit>`. |
| `VOX_HOST_PORT` | `8080` | Host port published to the container's 8080. |
| `VOX_MODELS_HOST_DIR` | `../models` | Host directory mounted at `VOX_MODELS_DIR`, read-only. |
| `VOX_IDX_CHECKPOINTS_HOST_DIR` | `../checkpoints` | Host directory for the base weights. Writable, so `vox-serve fetch` can fill it. |

Machine-specific settings (extra ports, paths, GPUs) belong in a
`docker-compose.override.yaml` next to the compose file. Compose merges it in
only when it finds both files itself, so run `docker compose` from `serve/`; with
`-f serve/docker-compose.yaml` the override is silently ignored.

## Workers and GPUs

Each worker is a child process that holds one engine and one bundle and sees
exactly one device. `VOX_WORKERS` has one entry per worker, as `<gpu>[@<model>]`:

| Value | Effect |
| --- | --- |
| `0` | One worker on the first card, starting on the default bundle, free to retarget across every bundle of its engine. |
| `0,1` | One worker per card. Each starts on the default bundle. |
| `0,0` | Two workers on the first card. This is how a small model fills a big GPU. |
| `0,1@pinkie_idx_v2` | The second worker is pinned to `pinkie_idx_v2`: it loads that bundle and never swaps, so that voice is always hot. |
| `0,1@indextts` | Naming an engine instead of a bundle gives the worker that engine's whole scope, retargeting between its bundles. |
| `cpu@kokoro` | A CPU worker pinned to one bundle, which is all an `openai` (proxy) bundle needs. |

Rules:

- The entry order is the worker index, 0 upward.
- Repeating a `<gpu>` is deliberate: two entries for the same card start two
  workers on it.
- Naming a **bundle** pins the worker to it: it serves only that bundle. Other
  workers whose scope includes it can still take the request when the pinned one
  is busy.
- Naming an **engine** (or naming nothing) gives the worker every bundle of that
  engine, and it retargets between them.
- `cpu` starts the worker with `CUDA_VISIBLE_DEVICES` set to empty, so it sees
  no GPU.

**GPU numbers count within the parent's `CUDA_VISIBLE_DEVICES`** when it is set,
the way torch counts them, which keeps UUID-style and non-contiguous entries
working: `<gpu>` *n* takes entry *n* of that list. Each worker is handed exactly
that one device, so the engine is always told `cuda:0`; `/health` reports the
card itself as each worker's `gpu`. With `CUDA_VISIBLE_DEVICES` unset, as in the
compose setup, the number counts within the GPUs the container can open, one
`/dev/nvidiaN` node each. Either way, an index past the end of the list, or one
landing on a blank entry such as the second of `0,`, is a startup error.

`CUDA_DEVICE_ORDER=PCI_BUS_ID` is set for each child unless you already set it,
so a `VOX_WORKERS` index matches `nvidia-smi`'s order.

**VRAM.** One IndexTTS worker takes about 5 to 7 GB with `VOX_HALF=true`, so a
12 GB card holds one worker and a 24 GB card holds two. A third on a 24 GB card is
tight; watch `/health`'s `detail` for CUDA out-of-memory.

Recipes:

```
VOX_WORKERS=0                   # single card
VOX_WORKERS=0,1                 # two cards
VOX_WORKERS=0,0                 # two workers on one 24 GB card
VOX_WORKERS=0,1@pinkie_idx_v2   # pinkie always loaded on the second card
```

At startup, a bundle no worker can reach is logged
(`no worker can serve [...]; name their engine in VOX_WORKERS`). A bundle of a
second engine needs a worker naming that engine.

### CPU only

IndexTTS runs without a GPU, 9 to 16 times slower than real time. Set
`VOX_WORKERS=cpu`. The engine always runs fp32 on CPU, so `VOX_HALF` has no
effect there, and one worker needs about 6 GB of RAM.

Measured on a 24-core AMD EPYC 7F52 with the shipped bundles:

| Request | Synthesis time | Audio |
| --- | --- | --- |
| 31 characters | 21 to 23 s | 1.4 to 1.6 s |
| 161 characters | 62 s | 6.6 s |
| 31 characters in another bundle, including the swap | 41 s | 2.1 s |

Startup, including the warmup synthesis, took 45 s and a bundle swap took 5 s.
That works out to about 385 ms of compute per input character, against about
34 ms on a GPU. Size the timeouts for it. A buffered request has to finish
inside `VOX_REQUEST_TIMEOUT_S`, so at the default of 120 s it is cut off at
about 300 characters: raise the timeout, or lower `VOX_MAX_INPUT_CHARS`. A
streamed request only has to deliver each segment inside the timeout, and one
segment at the shipped `target_text_tokens_per_segment: 40` took about 60 s.

Run one CPU worker. Two `cpu` workers on the same host would compete for the
same cores; that setup is untested.

The compose file reserves every NVIDIA GPU, and compose refuses to start the
container on a host without the NVIDIA container runtime. On a CPU-only host,
drop the reservation in `serve/docker-compose.override.yaml`:

```yaml
services:
  vox-tts:
    deploy: !reset {}
```

and set `VOX_WORKERS=cpu` in `serve/.env`. This was tested
with Docker Compose 5.8.

A bundle of the `openai` backend needs no GPU at all, since synthesis happens
upstream, and a CPU worker serves it at the upstream's own speed.

## Routing

A request is resolved to a bundle and voice first, then handed to one worker:

1. Only workers whose scope includes that bundle are candidates. A pinned worker
   answers for its one bundle; an unpinned worker answers for every bundle of its
   engine.
2. If no candidate is ready, the request is a 503 (`model_loading`).
3. If every ready candidate is at its limit (one in flight plus `VOX_MAX_QUEUE`),
   the request is a 503 (`server_busy`).
4. Among the rest, the pick prefers a worker **already holding the bundle and
   idle**, then an idle worker that is not holding it, then a busy worker that is
   holding it, then any other busy worker. Within each of those the least-loaded
   worker wins, and a remaining tie goes to the lowest worker index.

So an idle worker beats a busy one even when it has to swap, and among workers
in the same state the one already holding the bundle wins. What a swap costs is
described in [model-bundles.md](model-bundles.md#retargeting).

`X-Vox-Worker` on the response names the worker that answered, so a client can
watch how the pool spreads load.

## Queueing and timeouts

Each worker has its own queue: capacity is `1 + VOX_MAX_QUEUE` requests, in
flight and waiting together. A request queued on one card is not waiting behind a
synthesis on another, so `VOX_MAX_QUEUE` is per worker.

`VOX_REQUEST_TIMEOUT_S` bounds:

- **buffered** requests: the whole synthesis, from admit to the last sample.
- **streamed** requests: each fragment. The timeout resets per fragment, so a
  long input can run well past it as long as fragments keep arriving.

A timeout is a 504 with `code: "timeout"`. A request that times out, or whose
client hangs up, while it is still waiting in the queue never synthesizes. It
still performs any checkpoint swap it asked for, so the worker ends up holding
the bundle `committed_model` promised. A request that times out mid-synthesis
keeps its worker and its queue slot until the engine call returns.

IndexTTS renders at roughly 34 ms of compute per input character, so raise
`VOX_REQUEST_TIMEOUT_S` along with `VOX_MAX_INPUT_CHARS`.

## Worker crashes and restarts

A worker child that dies is restarted automatically. The worker goes to
`loading` with `detail: "worker died; restarting"` and restarts after a backoff
of 1, 2, 4, 8, 16, 30, then 60 s, staying at 60 s. Between failed attempts it
reports `error` with the failure in `detail`, and keeps retrying. A worker whose
first load fails (an upstream that is not up yet, a card another process still
holds) goes through the same retries, starting from `error`. A successful reload
resets the backoff. A restarted worker comes back on its home bundle, the one it
started on, whatever it held when it died. Requests during a restart get a 503
(`model_loading`), so a client that retries on 503 rides out a crash.

Three kinds of failure are handled differently:

- An engine error inside a synthesis (a bad reference clip, a CUDA failure) is a
  500 and restarts nothing.
- A child process dying (an OOM kill, a segfault) restarts the worker.
- A **failed retarget** kills the worker's child and restarts it like a crash,
  on its home bundle. A half-finished swap can leave one bundle's GPT stage
  paired with another bundle's s2mel stage, a combination no manifest describes,
  and only a reload clears it. The request that asked for the swap gets a 500.

## Endpoints

### `POST /v1/audio/speech`

```json
{
  "input": "Hello there.",
  "model": "pinkie_idx_v2",
  "voice": "pinkie_smug",
  "response_format": "mp3",
  "speed": 1.0,
  "seed": 1337,
  "stream": true
}
```

`input` is required and must not be empty after stripping. `model`, `voice` and
`response_format` are optional; `model` and `voice` are resolved as described
[below](#model-and-voice-resolution), and `response_format` falls back to
`VOX_DEFAULT_FORMAT`. `speed` is clamped to 0.25 to 4.0. `seed` and `stream` are not
part of the OpenAI schema: `seed` reproduces a clip exactly, `stream` overrides
`VOX_STREAM` for one request. Unknown fields such as `instructions` are ignored
rather than rejected.

The body is the audio. Content types: `mp3` → `audio/mpeg`, `wav` → `audio/wav`,
`flac` → `audio/flac`, `opus` → `audio/ogg`, `aac` → `audio/aac`, `pcm` →
`audio/pcm` (headerless little-endian int16 mono). Sample rate comes from the
engine: 22,050 Hz for IndexTTS bundles.

Response headers, on streamed and buffered responses alike:

| Header | Value |
| --- | --- |
| `X-Vox-Model` | the bundle that answered |
| `X-Vox-Voice` | the voice that was used |
| `X-Vox-Sample-Rate` | sample rate of the audio |
| `X-Vox-Worker` | which worker rendered it |

Errors use OpenAI's envelope, so clients can read the message:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "voice", "code": null}}
```

| Status | `code` | When |
| --- | --- | --- |
| 400 | `string_above_max_length` | `input` longer than `VOX_MAX_INPUT_CHARS`, before or after [text rewriting](#text-rewriting) (spelled-out laughter gets longer). |
| 400 | *(none)* | empty `input`, or `input` with nothing left to speak once stage directions are removed; unknown `model` or `voice` (the message lists the valid values); `response_format` ffmpeg cannot encode; a bundle no worker can serve. |
| 401 | `invalid_api_key` | missing or unmatched bearer token. |
| 413 | `request_too_large` | request body over 64 KiB or 8 × `VOX_MAX_INPUT_CHARS` bytes, whichever is larger; refused before the body is parsed. |
| 422 | `validation_error` | a field of the wrong type or out of range, such as a non-numeric `speed` or a negative `seed`; `param` names the field. |
| 503 | `model_loading` | no worker that can serve this bundle is ready, including during a restart. |
| 503 | `server_busy` | every candidate worker is at `1 + VOX_MAX_QUEUE`. |
| 504 | `timeout` | synthesis exceeded `VOX_REQUEST_TIMEOUT_S` (whole request buffered, per fragment streamed). |
| 500 | *(none)* | the engine failed. |

### `GET /v1/models`

`{"object": "list", "data": [...]}`. One entry per **engine**, then one per
**bundle**. Each entry is OpenAI's model object plus:

| Field | Meaning |
| --- | --- |
| `voices` | bare voice names, deduplicated across the entry's bundles. |
| `default_voice` | the bundle's own declared default. |
| `loaded` | servable now: a ready worker's scope includes this bundle, so a request needs a checkpoint swap at most. `false` while every such worker is still loading or has failed. |
| `active` | some worker holds this bundle right now, so a request needs no swap. |

The engine entry (`id: "indextts"`, display name `IndexTTS (any bundle)`) is not a
bundle on disk. Some clients set `model` once for every request and vary only the
voice, and listing the engine lets a client that fills a dropdown from this
endpoint offer it.

### `POST /v1/models/{model_id}/load`

Pre-warm a bundle so the swap happens before the request that needs it rather than
during it. It is optional: a request for a bundle that no worker holds swaps it
in either way.

```bash
curl -X POST 'localhost:8080/v1/models/pinkie_idx_v2/load'
curl -X POST 'localhost:8080/v1/models/indextts/load?voice=fluttershy'
```

Naming an engine needs `?voice=` to say which of its bundles to load; without it
the call is a 400 that lists the bundles. Pre-warming a bundle a worker
already holds is free and moves nothing.

```json
{"model": "pinkie_idx_v2", "retargeted": true, "took_s": 2.31, "worker": 1}
```

### `GET /health`

200 when at least one worker is ready, 503 otherwise, so a single ready worker
is enough for the whole server to report healthy. No token needed.

```json
{
  "status": "ready",
  "workers": [
    {
      "index": 0, "device": "cuda:0", "gpu": "0", "pinned": false, "state": "ready",
      "model": "pinkie_idx_v2", "committed_model": "pinkie_idx_v2",
      "detail": null,
      "last_synthesis_s": 1.94, "last_first_chunk_s": 0.62, "last_retarget_s": 2.31
    }
  ]
}
```

`status` is `ready`, `loading` or `error`. `gpu` is the card the worker runs on,
as its `CUDA_VISIBLE_DEVICES` entry (an index or a UUID), and `null` for a CPU
worker; `device` is the engine's view of it. `model` is the bundle the worker holds
right now; `committed_model` is the one it will hold once everything already
admitted has run, so it runs ahead of `model` while a queue drains. `detail`
carries the error when a worker is not ready. The gap between
`last_first_chunk_s` and `last_synthesis_s` is the latency streaming saved.
`last_first_chunk_s` includes a checkpoint swap when the request triggered one,
and `last_retarget_s` says how much of it the swap took.

## Model and voice resolution

`model` names a *scope*, the set of bundles a request may resolve to:

| `model` | Scope |
| --- | --- |
| *(absent)* | every bundle in the catalog. |
| a bundle id | that bundle alone. |
| an alias | the bundle it maps to. |
| an engine name (`indextts`) | every bundle of that engine. |

Precedence is alias, then bundle id, then engine name, so a bundle id beats an
engine of the same spelling.

`voice` is looked up inside the scope, default model first:

- `bundle/voice` (`pinkie_idx_v2/pinkie`) names the bundle exactly. The qualifier
  takes a bundle or an alias, never an engine.
- A bare name in the default model, when that model is in scope and defines it,
  wins outright. So `pinkie` resolves to `pinkie_idx_v2`, and
  `pinkie_idx_v2/pinkie` is the same request spelled out.
- Otherwise exactly one bundle in scope must define it. If two do, the request
  is a 400 that names both qualified forms instead of guessing.
- No `voice` at all takes `VOX_DEFAULT_VOICE` if the scope's head bundle has it,
  else that bundle's own `default_voice`.

In practice a bare voice name is enough: `{"voice": "rarity"}` needs no `model`,
and the worker swaps in `rarity_idx_v1` before synthesizing.

Naming the engine is for clients whose model setting is global while the voice is
per-request:

```bash
-d '{"input": "...", "model": "indextts", "voice": "fluttershy"}'   # fluttershy_idx_v1
-d '{"input": "...", "model": "indextts", "voice": "pinkie"}'       # pinkie_idx_v2
```

## Streaming

IndexTTS splits the input by token count and decodes the pieces in order, so the
first piece is finished long before the last one, and streaming sends it as soon
as it is ready. The bundle's `target_text_tokens_per_segment` (see
[model-bundles.md](model-bundles.md#segmentation)) sets the segment size, and
with it how early the first fragment arrives. Short input is one segment and
streams as a single fragment.

- `mp3`, `opus`, `aac` and `pcm` stream. `wav` and `flac` buffer, because both
  write a byte count into a header before any audio exists. The usual workaround,
  a `0xFFFFFFFF` placeholder, breaks any client that reads that length and
  trusts it.
- A streamed response carries no `Content-Length`.
- The first fragment is pulled *before* the response starts, so any failure up
  to that point comes back as JSON with a real status: a bad voice, an unloaded
  model, a busy server, a missing ffmpeg. A failure **after** the first fragment
  can only truncate the body, because the `200` status line has already been
  sent.
- At a fixed seed, each path is reproducible on its own, and a single-segment
  clip is byte-identical streamed or buffered. A multi-segment clip is not:
  streaming decodes segments in reading order rather than sorted by length, so
  the seeded sampler is consumed in a different order.
- `VOX_STREAM=false` disables streaming globally; `"stream": false` disables it
  for one request, which is how a client gets a `Content-Length` without touching
  the server.

## Text rewriting

IndexTTS reads text literally, so it mumbles a spelled-out laugh as one long
word and reads a `*stage direction*` aloud. Every request is rewritten before the
engine sees it:

- `Hahaha` → `Ha ha ha` (capped at four units), `Hehehe` → `Heh heh heh`.
- `*giggles*` → `Hee hee!`, `*laughs*` → `Ha ha!`: a direction is judged by its
  first word.
- `*nods*`, `*sighs*`, `*smiles*` and 35 other pure actions → nothing.
- `*really*` → `really`: emphasis loses its asterisks.
- A direction longer than four words keeps its text and loses its asterisks.

Bold (`**...**`) is handled before single asterisks. As in Markdown, the
asterisks must touch the text, so `2 * 3 * 4` is untouched. Newlines are preserved: they separate
the segments the engine splits on. The table of words lives in
`serve/src/vox_serve/backends/nonverbal.py`.

## Clients

### Any OpenAI-compatible client

Point the client's base URL at `http://<host>:8080/v1` and give it one of
`VOX_API_KEYS` as the API key. Then set two things:

- **Voice**: a voice name from `GET /v1/models`, such as `pinkie` or
  `fluttershy_happy`. Most clients default to `alloy`, which does not exist
  here and is a 400.
- **Model**: `tts-1` (an alias for the default bundle), a bundle id, or the
  engine name `indextts`. With the engine name, the voice alone picks the
  bundle.

A wrong voice or model gets a 400 whose body lists the valid values. A client
that shows only `400 Bad Request` hides that list; see
[Troubleshooting](#troubleshooting).

### Clients that set the model once

Some clients take `model` as one global setting and let only the voice vary
per request, per user or per character. Set `model` to the engine name
(`indextts`) in those. A bundle id there would pin every voice to one bundle,
while the engine name leaves each request free to name a voice from any bundle.

If the client knows which voice it will need next, it can call `POST
/v1/models/indextts/load?voice=<next>` ahead of time, so the checkpoint swap
is done before that request arrives.

### Clients that save the whole file

A client that writes the full response to disk before playing it gains nothing
from streaming and loses nothing by leaving it on. [Streaming](#streaming)
covers turning it off per request or for the whole server.

### Notes on specific clients

**Home Assistant.** Use `sfortis/openai_tts` from HACS, v3.5 or newer, which
added support for Home Assistant's streaming TTS API. The core
`openai_conversation` integration is locked to `api.openai.com`. Turn the
**chime** and **audio normalization** off: both need the finished clip, so they
make the integration buffer the whole response and give up the latency
streaming saves.

**Open WebUI.** Set **TTS Voice** to a voice name and **TTS Model** to `tts-1`
or `indextts`. Its error for a bad voice is only
`External: 400, message='Bad Request'`.

**SUB/WAVE.** Use the **Cloud** engine with the `openai-compatible` provider.
The Remote engine does not work, because its client sends no `Authorization`
header. `model` is station-wide there and a persona overrides only `voice`, so
set `model` to `indextts`. SUB/WAVE omits `response_format` (it gets
`VOX_DEFAULT_FORMAT`) and saves the whole body to a file, and its admin
**extra body fields** setting is where `{"stream": false}` goes.

## Troubleshooting

**404 on `/v1/audio/speech`.** The base URL needs the `/v1` prefix:
`http://<host>:8080/v1`. Some clients append the path themselves, some expect you
to include it.

**401.** The token must be sent as `Authorization: Bearer <token>`, and must
exactly match one entry of `VOX_API_KEYS`. If `VOX_API_KEYS` is empty,
authentication is off and a 401 means you are hitting something else.

**400 naming a voice.** The message lists the valid voices. If your client shows
only `400 Bad Request`, curl the request directly and read the body: the usual
cause is a client default voice (`alloy`, `af_heart`) that does not exist here.

**`/health` returns 503.** Read `status` and each worker's `detail`. `loading`
means weights are coming up; the first start also runs a warmup synthesis, so
allow a couple of minutes. `error` with a `detail` naming `config.yaml` means the
base weights are not where `VOX_IDX_CHECKPOINTS` points: run
`vox-serve fetch`.

**First requests are slow, then fast.** Weights load in the background so the
port binds immediately, and the first synthesis pays about 20 s of CUDA graph
capture. `VOX_WARMUP=true` spends that during the startup 503, so the first real
caller gets steady-state latency. With warmup off, the first request pays it.

**A worker's `detail` says "Found no NVIDIA driver on your system".** The worker
asked for a GPU on a host or container that has none. Set `VOX_WORKERS=cpu`, or
under compose check that the NVIDIA container runtime is installed. See
[CPU only](#cpu-only).

**A worker's `detail` mentions CUDA out of memory.** Run fewer workers, fewer per
card, or set `VOX_HALF=true`. One IndexTTS worker takes about 5 to 7 GB, so `0,0`
on a 12 GB card will not fit.

**A bundle is missing from `/v1/models`.** It failed validation at startup and was
skipped with a warning. Check the server log for `skipping bundle <dir>:`: the
message names the missing file, the unreadable reference clip, or the unknown
backend.

**"no worker can serve ..."** The bundle's engine has no worker. Add an entry
naming it: `<gpu>@<bundle>` for a worker pinned to that bundle, `<gpu>@<engine>`
for one free to retarget across that engine, as in `VOX_WORKERS=0,cpu@openai`.

**503 `server_busy`.** Every candidate worker is at `1 + VOX_MAX_QUEUE`. Retry,
raise `VOX_MAX_QUEUE` for bursty clients, or add a worker.

**504.** The synthesis ran past `VOX_REQUEST_TIMEOUT_S`. For a streamed request
the engine produced no fragment for that long, which points at a stuck engine
rather than long input. For a buffered request, raise the timeout along with
`VOX_MAX_INPUT_CHARS`.

**A request for another bundle is a 500 and the worker restarts.** The retarget
failed part-way, so the worker was reloaded on its home bundle. The log line
`retarget to <id> killed the worker` names the bundle whose files did not load.
