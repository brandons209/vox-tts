# Applejack (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `applejack_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `applejack` | the base voice: speaker reference only |
| `applejack_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `applejack_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `applejack_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |
| `applejack_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `applejack_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "applejack_idx_v1/*" --local-dir models
```

- `gpt_e05_s1500.pth`: the GPT stage, timing and prosody
- `s2mel_e23_s8000.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
2,966 clean clips, 114.9 minutes of Applejack dialogue, resampled to 24 kHz mono, with
the dataset's own style labels.

Blind listening over three GPT arms 300 steps apart, long lines, two takes each: step
1500 won 2 of 4 lines. It is not the lowest-validation checkpoint (validation mel
loss bottoms out at 1200). See [docs/training.md](../../docs/training.md) for why.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
