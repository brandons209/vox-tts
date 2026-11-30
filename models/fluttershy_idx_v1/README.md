# Fluttershy (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `fluttershy_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `fluttershy` | the base voice: speaker reference only |
| `fluttershy_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `fluttershy_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `fluttershy_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `fluttershy_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "fluttershy_idx_v1/*" --local-dir models
```

- `gpt_e10_s1650.pth`: the GPT stage, timing and prosody
- `s2mel_e32_s6500.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
1,716 clean clips, 70.5 minutes of Fluttershy dialogue, resampled to 24 kHz mono. No
`_smug` voice: her `Smug` pool is four distinct lines, none of which sound smug.

Step 1650, picked by blind listening on long lines. Validation mel loss bottoms out at
step 600 and rises from there; the shipped checkpoint is twelfth of fifteen on that curve. The
three s2mel arms were indistinguishable by ear, so `_best` was taken.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
