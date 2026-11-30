# Twilight Sparkle (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `twilight_sparkle_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `twilight_sparkle` | the base voice: speaker reference only |
| `twilight_sparkle_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `twilight_sparkle_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `twilight_sparkle_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |
| `twilight_sparkle_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `twilight_sparkle_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "twilight_sparkle_idx_v1/*" --local-dir models
```

- `gpt_e05_s2200.pth`: the GPT stage, timing and prosody
- `s2mel_e10_s5000.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
4,449 clean clips, 174.3 minutes of Twilight Sparkle dialogue at 24 kHz mono, the
largest corpus of the eight.

Step 2200, the last checkpoint in the run, chosen by blind listening; validation mel
loss bottoms out at 1350. At about 450 steps per epoch the run's 2,200 steps covered 5 epochs,
the fewest of the eight.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
