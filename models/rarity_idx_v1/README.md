# Rarity (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `rarity_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `rarity` | the base voice: speaker reference only |
| `rarity_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `rarity_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `rarity_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |
| `rarity_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `rarity_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "rarity_idx_v1/*" --local-dir models
```

- `gpt_e09_s1800.pth`: the GPT stage, timing and prosody
- `s2mel_e25_s6000.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
2,050 clean clips, 86.6 minutes of Rarity dialogue, resampled to 24 kHz mono. No
`_excited` voice: she has no `Happy,Shouting` lines.

Blind listening could not separate step 1800 from step 2200 on any of three long lines
(each was better in different parts of the same line), and step 1500 was chosen on
none. 1800 was taken on a coin flip between the two that tied.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
