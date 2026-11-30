# Training an IndexTTS-2.5 voice

This guide goes from a folder of clips to a served voice bundle. Typical training breakdown:
about 25 minutes of GPU time, 20 minutes of listening, and the rest waiting on feature extraction.

## 1. What you get, and what it costs

IndexTTS-2.5 splits generation in two, and every later decision depends on which half you are
touching.

- The **GPT stage** turns text into 25 Hz semantic tokens. It fixes timing, phrasing and prosody.
- The **s2mel stage** turns those tokens into a mel spectrogram. It fixes timbre: whether the output
  sounds like the speaker at all.

The split shows up in measurements. With the seed fixed, swapping only the s2mel checkpoint leaves
every clip's duration identical down to the sample while the audio differs.

Two consequences follow. Sharing an s2mel checkpoint across speakers gives the new speaker's
pacing in the other speaker's voice, and retraining the GPT cannot fix a timbre problem.

| Stage | Card |
| --- | --- |
| Feature extraction (`vox-idx-prep`) | fits an 8 GB card |
| GPT fine-tune | needs a 24 GB card: 652M trainable parameters, about 11 GB in AdamW before activations |
| s2mel fine-tune | 103M parameters, fits a 12 GB card |

Long-form joins wider than 3 can OOM a 12 GB card during extraction on corpora whose clips run long
(section 7). At the default step budgets a run writes up to 27 GPT checkpoints at 1.55 GB and 17
s2mel at 0.39 GB, about 48 GB; a small corpus hits the GPT epoch cap first and writes fewer. Keep
them all until listening picks a winner (section 5). The base weights are about 11 GB,
downloaded once.

## 2. Setup

### Engine checkout

`vox-train` drives the engine through its own interpreter, so you need a checkout pinned to the
commit the server image uses. This needs [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/index-tts/index-tts.git
cd index-tts && git checkout 4f8792f
uv sync --all-extras
export VOX_IDX_ROOT=$PWD
```

`VOX_DATA_DIR` is where `vox-corpus-prep` and `vox-pick-refs` write when no output flag is given;
it defaults to `data/` in the repo checkout, else in the working directory.
`VOX_IDX_PYTHON` defaults to `$VOX_IDX_ROOT/.venv/bin/python`, `VOX_IDX_CHECKPOINTS` to
`$VOX_IDX_ROOT/checkpoints`. `VOX_IDX_ROOT` has no default, because a checkout plus 11 GB of
weights has no standard location, and a wrong guess fails later with a message that does not name
the variable. The working directory matters too: `infer_v2_5` sets `HF_HUB_CACHE` relative to it at
import time, so importing it from anywhere else downloads w2v-bert again. The launchers run the
engine from `$VOX_IDX_ROOT` for that reason.

### Base weights

```bash
uv tool install huggingface-hub
hf download IndexTeam/IndexTTS-2.5 --local-dir checkpoints
```

Then the auxiliary models the engine fetches at runtime into `checkpoints/hf_cache`: w2v-bert-2.0,
CAMPPlus, BigVGAN. Run this from the checkout:

```bash
.venv/bin/python -c "from indextts.utils.model_download import ensure_models_available; ensure_models_available('checkpoints')"
```

### vox-train

From a vox-tts checkout:

```bash
pip install './serve' './train[prep,asr]'
```

`vox-train` imports vox-serve's manifest module, and vox-serve is not on PyPI, so both install from
the checkout. `prep` adds librosa and pyloudnorm for `vox-prep` and
`vox-corpus-prep`. `asr` adds faster-whisper, needed only to re-transcribe clips over 14 seconds and
for the gate's word error rate. `dev` is pytest, ruff and mypy.

## 3. Your corpus

### The contract

`vox-prep` takes a directory of audio plus a `metadata.csv`:

- Columns `file,text`, plus two optional ones:
  - `style`, an emotion or delivery label. A missing or empty style becomes `Neutral`.
  - `noise`, any text that marks the clip noisy, such as `music` or `crowd`. Leave it empty for a
    clean clip. See [How much audio](#how-much-audio).
- `file` is relative to the `--in` directory and has to stay inside it: an absolute path or a `..`
  is dropped as `outside_input_dir`, because the corpus directory is what travels with the manifest.
- One speaker per corpus.
- Any audio format libsndfile reads: wav, flac, ogg.

Each file is one utterance with a known transcript, so by default one file becomes one clip and
keeps its transcript. Only files over 14 seconds get split. A split loses the alignment between
transcript and segments, so ASR re-transcribes those segments. ASR is optional and turns itself off
when faster-whisper is missing. With `--no-split`, over-length files are dropped instead.

### Example corpus

A podcast host's voice, cut into one file per sentence:

```
clips/
├── metadata.csv
├── ep01/
│   ├── 001.wav
│   ├── 002.wav
│   └── 003.wav
└── ep02/
    ├── 001.flac
    └── 002.flac
```

```csv
file,text,style,noise
ep01/001.wav,"Welcome back to the show. Today we are talking about tide tables.",Neutral,
ep01/002.wav,"Honestly? I did not expect that to work.",Surprised,
ep01/003.wav,"Ha! You should have seen the look on his face.",Amused,music
ep02/001.flac,"Okay. Let's try that one more time, slowly.",,
ep02/002.flac,"That is all for this week. Thanks for listening.",Neutral,
```

- Quote any `text` that contains a comma. The file is read as UTF-8, with or without a BOM.
- Subdirectories are fine, and two files may share a name in different directories.
- `ep02/001.flac` has an empty style, so it becomes `Neutral`.
- `ep01/003.wav` has the show's theme music under it, so it is marked `music`. Every other row is
  clean.
- `text` is what was actually said, including fillers like "Okay" and "Honestly?". A transcript
  that drifts from the audio teaches the model the drift.
- Keep the rows in the order they were spoken if you will use `--join-widths` (see
  [vox-prep](#vox-prep)). Clip ids follow row order, so `ep01/003.wav` and `ep02/001.flac` get
  consecutive ids, and a join can glue the end of one episode to the start of the next. The
  pipeline has no record of where one recording ends.

`vox-prep --in ./clips --out ./corpus --speaker host` turns that into `corpus/wavs/host_00001.wav`
through `host_00005.wav` and one `corpus/manifest.jsonl` row per kept clip:

```json
{"id": "host_00002", "file": "wavs/host_00002.wav", "transcription": "Honestly? I did not expect that to work.", "style": "Surprised", "noise": "", "source": "metadata"}
```

`source` is `metadata` for a transcript taken from your CSV and `asr` for a segment of a split file.
`noise` carries the CSV's `noise` value, and every segment of a split file inherits it.

### How much audio

Aim for **45 minutes of clean speech**. Clean means the speaker alone: no music or effects under the
voice, no crosstalk, and little room echo. The shipped bundles that trained on clean audio alone had
between 49 and 174 minutes of it.

| Audio | Minimum | Recommended |
| --- | --- | --- |
| Clean speech | 30 minutes | 45 minutes or more |
| Clean plus noisy, when clean falls short of 45 | 30 minutes clean, 40 minutes total | noisy clips at most about 30% of the total |

Below 30 minutes of clean speech is untested here. For a speaker with only a few minutes of audio,
start with a zero-shot bundle instead: one reference clip and no training (see
[model-bundles.md](model-bundles.md#examples)).

Noisy clips can make up the total when clean speech falls short. The one shipped voice trained this
way, `trixie_idx_v1`, had 30.0 clean minutes and 12.5 noisy ones, so noisy clips were about 30% of
its corpus; a larger noisy share is untested. Mark noisy clips in the `noise` column of
`metadata.csv`, train from `manifest_all.csv` instead of `manifest_clean.csv`, and say so in the
bundle README. `vox-prep` prints the noisy and clean minutes when it finishes.

Any text in `noise` marks a clip noisy, so `vox-prep` refuses values that look meant as clean (`no`,
`0`, `false`, `none`, `clean` and the like) and names the rows; leave those cells empty instead.

More audio does not mean a longer run: the step budget is the same at 30 minutes and at 175, and a
bigger corpus spends it over fewer epochs.

### Style labels

Style labels are what give a bundle its emotion voices. IndexTTS-2.5 takes an `emo_audio_prompt`
separate from the speaker prompt, so every labeled clip is a candidate emotion reference:
`vox-pick-refs` exports candidates per style, and each one you keep becomes a voice. A label on two
clips or fewer is dropped. A corpus with no style column still works and gives one voice with no
emotion variants.

Labels are free text, so use whatever set fits the material. `Neutral` is the one name with a
special role: `vox-pick-refs` takes speaker-reference candidates from it.

### Where the shipped bundles' audio came from

The eight My Little Pony bundles were trained on the community pony-speech dataset,
<https://huggingface.co/datasets/synthbot/pony-speech>, which already carries per-clip style and
noise labels. Those voices imitate copyrighted characters and are for educational and research use
only. See `NOTICE`.

## 4. Pipeline

### vox-prep

```bash
vox-prep --in ./clips/ --out ./corpus/ [--lang en] [--no-split] [--speaker NAME]
```

Reads the audio directory and `metadata.csv`. Resamples to 40 kHz mono, trims edge silence, keeps
clips at or under 14 seconds whole, splits longer ones and re-transcribes the pieces, and
normalizes to -23 LUFS with a -1 dBFS true-peak ceiling. Writes `wavs/` (flat PCM-16),
`manifest.jsonl` (kept clips) and `manifest.csv` (every clip, kept or dropped). `--skip` excludes named files;
`--asr-device cuda|cpu` forces the transcriber device.

Every output clip is renamed `<speaker>_00001`, `<speaker>_00002`, ... in `metadata.csv` row order,
so two source files with the same name in different directories cannot overwrite each other. The
source path survives in `manifest.csv`'s `src_path`. Numbering counts rows, not kept clips: a dropped
row and a dropped segment leave a gap. That is deliberate, because `vox-idx-prep --join-widths`
glues consecutive clips into one longer training row and reads a `+1` id step as proof that nothing
was skipped between them. So list your clips in the order they were spoken if you use
`--join-widths`; row order is the only record of speech order the pipeline has.

### vox-corpus-prep

```bash
vox-corpus-prep --manifest ./corpus/manifest.jsonl --speaker NAME [--out-root DIR]
```

Re-encodes each clip to 24 kHz mono PCM-16, trims, loudness-normalizes, drops clips under 0.5
seconds, and drops styles that appear on two clips or fewer. Writes `manifest_all.csv` and
`manifest_clean.csv` under `data/prepared/<speaker>/` by default, both pointing into one shared
`wavs/` tree. `manifest_clean.csv` leaves out every clip with a `noise` value, and
`manifest_all.csv` keeps them. With no `noise` column in `metadata.csv`, the two match. Check the
printed minutes against [How much audio](#how-much-audio).

### vox-pick-refs

```bash
vox-pick-refs --manifest data/prepared/<speaker>/manifest_clean.csv [--top 5]
```

Exports three speaker-reference candidates (the longest `Neutral` clips in a 3 to 10 second window,
or clips of the corpus's most frequent style when it has no `Neutral`) and up to `--top` emotion
candidates per style (2 to 8 seconds). Candidates are ranked by duration. The corpus is
loudness-normalized, so RMS does not separate emotions, and a longer clip gives the emotion encoder
more prosody to read.

Pools are counted in **distinct lines**, not clips, because corpora hold alternate takes. A style
with fewer than three distinct lines is skipped, and the skip is printed. Listen to the thin pools
yourself, because a style can clear the count with clips that do not sound like the label. Audition
the candidates and put your picks in `chosen/`.

### vox-idx-prep

```bash
vox-idx-prep --manifest data/prepared/<speaker>/manifest_clean.csv \
             --out-dir ./feats \
             --join-widths 2,3,4,6,8 --gpu 0
```

One pass writes every tensor both stages need, keyed by clip id. Each feature is built the way the
inference path builds it, because a feature that differs would train the model on input it never
sees at inference.

`--join-widths` adds synthetic rows that glue consecutive clips together with 200 ms of silence.
That gives the GPT stage longer training rows: the longest goes from about 40 text tokens to about
125, and a long line at inference runs 85 to 98 tokens. Without the joins, long-form output
degrades. It is off by default (`--join-widths ""`).

`--gpu` takes any CUDA index; extraction fits a small card, so use the one you are not training on.
`--lang` tags the text (section 7). `--text-only` rewrites `text_ids/` against an existing tree,
needs no GPU, and is what you run after a tokenizer or segmentation change.

### vox-idx-finetune

```bash
vox-idx-finetune all --feats ./feats --out-dir ./runs \
                     --exp-name myvoice_idx_v1 --bucket --gpu 0
```

The positional stage is `gpt`, `s2mel`, or `all`. Each stage appends `_gpt` or `_s2mel` to
`--exp-name`, so pass the bundle name with no suffix. Running the two stages on two cards at once
roughly halves wall time.

| Flag | Default | Notes |
| --- | --- | --- |
| `--gpt-max-steps` | 4000 | the real stop condition for GPT |
| `--gpt-val-every` | 150 | validation and checkpoint interval, in steps |
| `--s2mel-max-steps` | 8000 | s2mel loss keeps falling well past where GPT bottoms out |
| `--s2mel-val-every` | 500 | same, for s2mel |
| `--gpt-epochs` / `--s2mel-epochs` | 20 / 40 | a backstop, see below |
| `--bucket` | off | GPT: batch rows of similar length. Worth it once you have joined long rows; it changes which rows share a batch, so a given seed reproduces something else |
| `--gpu` | 0 | CUDA index; GPT needs a 24 GB card |
| `--dry-run` | off | report the step-0 loss and exit |

**Steps, not epochs.** Validation and checkpointing run on a step interval rather than at epoch
ends, because steps per epoch scales with corpus size and the useful step count does not: a corpus
at 173 steps per epoch and one at 450 reach the same point in the same number of steps. A step
interval keeps that optimum from falling between two checkpoints. Measured optima span 600 to 6,500
steps.

The epoch ceiling must never stop a run before the step budget does, so `epochs_for_step_budget`
raises it as far as the budget needs. Confirm that the printed `[schedule] N steps/epoch, M steps
total` shows your budget as `M`.

**Check step 0.** GPT mel loss must sit well below 9.01, which is `ln(8194)` and the value for
random output. A number near 9.01 means the conditioning layout or the language embedding is wrong
and nothing after it is worth reading.

## 5. Choosing checkpoints

Keep every checkpoint: validation loss does not localize the useful region, and checkpoints with a
higher loss may sound better.

A typical GPT validation curve bottoms out early and rises for the rest of the run, and the shipped
checkpoint usually sits on the rising part. The curve is good for one thing: locating the turn. Put
the **bottom** of your test bracket at the turn and extend it to the last checkpoint. Do not center
a sweep on a multiple of the turn. Across seven gated voices the winner landed between 1.25x and
4.89x its turn with no cluster, and the 2.0x arm lost outright wherever it was tested. The turn is
not at a fixed step count either: it arrives after about 3 to 4 **epochs** for most speakers, so its
step count scales with corpus size, and a fixed step budget buys a different number of epochs for
every voice. Voices that get few epochs need the full bracket.

When the last checkpoint of a run wins outright, the run stopped while the voice was still
improving. That happened for four of the seven gated voices, which is why the GPT budget is set
generously.

### Arm spacing

Training is not bit-reproducible: the CUDA kernels are nondeterministic, so an identical seed and
identical hyperparameters land on different weights. Across two runs of one speaker's GPT stage,
re-running moved the weights 74% as far as 450 more steps did. A blind round confirmed it by ear:
two arms at the same step from different runs split the short lines between them. Space arms at
least 300 steps apart; anything closer is inside the noise.

### The gate

Report the metrics; gate by ear. Two rounds per voice is enough.

**Round 1, the speaker reference.** Three candidates from `vox-pick-refs`, four lines, one take
each, checkpoints fixed. Blind the arms and keep the key outside the folder. Judge on whether the
output matches the speaker's temperament: how energetic, warm or reserved they sound. Report pace,
and say in the README that it was not a criterion: candidates lose for sounding more outspoken than
the speaker is, and that judgement does not track pace.

**Round 2, the GPT checkpoint.** Three arms at least 300 steps apart, bracketing from the validation
turn to the end of the run. Long lines only, two takes each.

```bash
vox-idx-eval render --ref ./chosen/speaker.wav --out-dir ./gate/s1650 \
                    --sentences v4 --keys long_soft_welcome long_soft_story \
                    --takes 2 --tag s1650 \
                    --gpt-ckpt runs/myvoice_idx_v1_gpt_e10_s1650.pth \
                    --s2mel-ckpt runs/myvoice_idx_v1_s2mel_best.pth \
                    --target-text-tokens-per-segment 40 --gpu 1
```

Then, wherever the clips ended up:

```bash
vox-idx-eval gate --in-dir ./gate/raw --out-dir ./gate/listen \
                  --sentences v4 \
                  --manifest data/prepared/<speaker>/manifest_clean.csv
```

`gate` loudness-matches every clip to -23 LUFS before you hear it and scores word error rate and
pace. Listen to its output, never the raw renders, or you will end up picking on loudness. Pass
`--manifest` for the speaker's own pace baseline: letters per second from clips of 3 s or more.
It counts letters rather than characters, because spaces and punctuation inflate the rate by about
27%.

Pick the sentence set that matches how the speaker talks. Lines written against a speaker's register
make every arm sound wrong, which hides the differences you are listening for.

| Set | Register |
| --- | --- |
| `v1`, `v2`, `v3` | fast, bouncy and performative. `v3` has four long lines that end on a resolved cadence. |
| `v4` | quiet and soft-spoken, almost all long lines |
| `v5` | ornate and theatrical, almost all long lines |
| `nw` | laughter, stage directions, stretched vowels and false starts, as chat models write them |

`vox-idx-eval render` defaults to `v2`.

Rounds you can skip:

- **Short lines.** Arms at the same step from two runs split one speaker's short lines between
  them, so short lines cannot separate checkpoints on corpora of this size.
- **The s2mel checkpoint.** Three arms were indistinguishable by ear and scored identically by
  construction. Take `_best` unless the validation curve spreads more than about 0.03 across the
  back half of the run.
- **Segmentation.** `target_text_tokens_per_segment` swept at 40, 80 and none with the weights
  fixed: 40 won, and 40 is the recommended bundle value.

## 6. Making a bundle

```
models/<bundle_id>/
  model.yaml
  README.md
  gpt_e03_s1125.pth
  s2mel_e28_s6524.pth
  refs/speaker.wav
  refs/emo/happy.wav
```

`refs/` is your `chosen/` output from `vox-pick-refs`. The `.pth` files are gitignored and live only
in the deployed tree. `model.yaml`, with every path relative to the file:

```yaml
id: myvoice_idx_v1
backend: indextts
display_name: My Voice (EN, IndexTTS-2.5 v1)
default_voice: myvoice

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
  myvoice:
    primary: refs/speaker.wav

  myvoice_happy:
    primary: refs/speaker.wav
    emo_ref: refs/emo/happy.wav
    params:
      emo_alpha: 0.4
```

- `target_text_tokens_per_segment` is a target, not a cap;
  [model-bundles.md](model-bundles.md#segmentation) explains how the two
  segmentation keys interact.
- Keep `duration_factor: 1.0`. Do not correct a speaker's pace toward the corpus average: that
  baseline describes the average of the source material, not the speaker's range, and blind
  listening rejected a pace correction built on it.
- `emo_alpha: 0.4` is the shipped value, settled once and not retested per voice. Record in your
  README which settings you inherited untested.

To serve it, drop the directory into the models directory the server reads (`VOX_MODELS_DIR`;
under compose that is the repo's `models/`, mounted at `/models`) and restart the server. It needs
no compose change, no new port and no rebuild. A worker retargets between every bundle of its
engine; [model-bundles.md](model-bundles.md#retargeting) covers what a retarget costs and what it
requires.

```bash
curl -s localhost:8080/v1/audio/speech -H 'Authorization: Bearer <key>' \
  -H 'content-type: application/json' \
  -d '{"input": "Hello there.", "voice": "myvoice"}' -o out.mp3
```

`POST /v1/models/{id}/load` swaps a bundle in before the request that needs it; see
[serving.md](serving.md#post-v1modelsmodel_idload). Check `last_retarget_s`
on `/health` after the first switch.

See [model-bundles.md](model-bundles.md) for the manifest reference and
[serving.md](serving.md) for deployment.

## 7. Non-English corpora

A non-English corpus trains and serves with the same pipeline. Four things change.

**The language embedding comes from the data.** The GPT trainer reads the `<|xx|>` tag at the front
of every `text_ids` row and feeds the matching `lang_embedding`, and refuses to start if the rows
disagree. Check the `[lang] ja -> embedding 7` line next to `[schedule]`.

**Japanese text is segmented.** For `ja` the engine splits text into morphemes with fugashi and
joins them with spaces before tokenizing. `vox-idx-prep`'s `preprocess` does the same and raises if
it is not given the segmenter. A tree extracted without the segmenter holds unsegmented `text_ids`;
rewrite them with `--text-only`.

**Size the budget in epochs.** Steps per epoch scales with corpus size, so a small corpus spends a
large step budget over a large number of epochs. A 30.7-minute corpus runs about 38 GPT steps per
epoch, so the 4,000-step default would be over 100 epochs, against winners at 3 to 22 epochs
elsewhere. Start at 2,000 GPT and 4,000 s2mel steps instead. That run's GPT curve turned at
epoch 8, not the 3 to 4 most larger corpora showed, and its shipped checkpoint sat at epoch 36: past
every large-corpus winner in epochs, inside their range in multiples of the turn.

**Keep join widths at `2,3`.** Clips running to 14 seconds make wider joins OOM a 12 GB card during
extraction.

## 8. Known limitations

**Emphasis on long lines.** Some words in long lines come out over-stressed. It is audible and not
fixed.

Segmentation was the first suspect: a long line is cut into pieces that are generated
independently and glued with 200 ms of silence, and test lines were cut mid-sentence after a
comma, so a subordinate clause got a full utterance-final cadence. Rendering the same weights at
three segments, two and one put the three-segment arm first, so the seams are not the cause. That
leaves the training data. The join curriculum glues clips with the same 200 ms of silence, so the
model may have learned per-clip prominence from it. This has not been tested.
