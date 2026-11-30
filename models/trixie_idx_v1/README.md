# Trixie (IndexTTS-2.5 fine-tune)

A fine-tuned IndexTTS-2.5 voice, served by vox-serve as the `trixie_idx_v1` bundle. Every
path in `model.yaml` is relative to that file.

## Voices

| Voice | What it is |
| --- | --- |
| `trixie` | the base voice: speaker reference only |
| `trixie_happy` | a `Happy` emotion reference, mixed at `emo_alpha: 0.4` |
| `trixie_neutral` | a `Neutral` emotion reference, mixed at `emo_alpha: 0.4` |
| `trixie_smug` | a `Smug` emotion reference, mixed at `emo_alpha: 0.4` |

## Checkpoints

Fine-tuned weights are not in git. Download them into `trixie_idx_v1/`:

```
hf download brandons209/vox-tts-mlp --include "trixie_idx_v1/*" --local-dir models
```

- `gpt_e22_s2200.pth`: the GPT stage, timing and prosody
- `s2mel_e60_s5500.pth`: the s2mel stage, timbre

## Training data

The community pony-speech dataset, <https://huggingface.co/datasets/synthbot/pony-speech>:
774 clips, 42.5 minutes of Trixie dialogue at 24 kHz mono. Trained on the full corpus,
noisy tier included: her clean tier is 30.0 minutes, under the 45-minute floor, and the
full corpus does not clear it either. No `_amused` voice: no distinct `Amused` lines.

Step 2200, the last checkpoint in the run, chosen by blind listening. Her 38-row
validation set makes her curve the noisiest of the eight, so her validation turn (step
600) is a weak signal.

Educational and research use only. My Little Pony and its characters are trademarks and copyrights
of Hasbro, Inc., which is not affiliated with this project. These voices are derivative works of IndexTTS-2.5
under the bilibili Model Use License; see `../../NOTICE` and `../../LICENSE-INDEXTTS`.
