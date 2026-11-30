# Rainbow Dash (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `rainbow_dash_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `rainbow_dash` | the base voice: speaker reference only |
| `rainbow_dash_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `rainbow_dash_excited` | a `Happy,Shouting` emotion reference, mixed at `emo_alpha: 0.4` |
| `rainbow_dash_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `rainbow_dash_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |
| `rainbow_dash_amused` | an `Amused` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `rainbow_dash_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "rainbow_dash_idx_v1/*" --local-dir models
```

- `gpt_e11_s2200.pth`: the GPT stage, timing and prosody
- `s2mel_e28_s7000.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
2,179 clean clips, 83.2 minutes of Rainbow Dash dialogue, resampled to 24 kHz mono.
`_excited` exists here and on Pinkie only: she has 4 distinct `Happy,Shouting` lines.

Step 2200, the last checkpoint in the run, won all four long lines in blind listening
despite the worst validation loss of the three arms. `refs/emo/neutral.wav` is
byte-identical to `refs/speaker.wav`: the same clip ranked first in both candidate
windows.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
