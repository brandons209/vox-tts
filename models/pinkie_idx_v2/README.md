# Pinkie Pie (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `pinkie_idx_v2` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `pinkie` | the base voice: speaker reference only |
| `pinkie_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `pinkie_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |
| `pinkie_excited` | a `Happy,Shouting` emotion reference, mixed at `emo_alpha: 0.4` |
| `pinkie_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `pinkie_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `pinkie_idx_v2/`:

```
hf download brandons209/vox-tts-mlp --include "pinkie_idx_v2/*" --local-dir models
```

- `gpt_e03_s1125.pth`: the GPT stage, timing and prosody
- `s2mel_e28_s6524.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
1,962 clean clips, about 71 minutes of Pinkie Pie dialogue at 24 kHz mono, plus 1,137
synthetic rows joining consecutive clips, which raise the longest training row from 39 text
tokens to 125.

The GPT checkpoint is from epoch 3, where validation mel loss bottoms out at 5.1442 before
rising. The s2mel learning rate was swept: 1e-5 reached a validation loss of 0.6151, against
0.6263 at 1e-4.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
