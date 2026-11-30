# Starlight Glimmer (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `starlight_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `starlight` | the base voice: speaker reference only |
| `starlight_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `starlight_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `starlight_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |
| `starlight_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `starlight_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "starlight_idx_v1/*" --local-dir models
```

- `gpt_e20_s2200.pth`: the GPT stage, timing and prosody
- `s2mel_e16_s2000.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
1,075 clean clips, 48.9 minutes of Starlight dialogue, resampled to 24 kHz mono, with
the dataset's own style labels.

Step 2200, the last checkpoint in the run, chosen by blind listening. Validation mel
loss bottoms out at step 450, so the shipped checkpoint sits well up the rising part of the curve. See
[docs/training.md](../../docs/training.md).

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
