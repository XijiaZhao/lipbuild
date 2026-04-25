# Run Summary

End-to-end run from a single front-face photo (`assets/531.jpg`) to a
trained VAE + FAT + final speech showcase.

---

## Faceset sizes & how they were obtained

| | Count | Source |
|---|---|---|
| FacesetA | 1 | `assets/531.jpg` (user-provided) |
| FacesetB | 500 | Wav2Lip(audio, FacesetA) over 10 TTS sentences |
| FacesetC | 1000 | Wav2Lip(audio, FacesetA) over 30 TTS sentences (rate-varied) + audio-derived 10-D commands |

---

## Phase metrics

| Phase | Metric | Value |
|---|---|---|
| 3 | Real-VAE val MSE | 0.00021 |
| 3 | Hybrid-VAE val MSE (synth) | 0.00014 |
| 3 | latent variance, active dims | up to 1.46 (anti-collapse OK) |
| 4 | mean latent NN distance | 0.065 (steady across 4 iters) |
| 5 | FAT final MAE | 0.140 |
| 5 | FAT closure loss | 0.003 |
| 6 | avg latent MSE (rendered vs synth) | 0.24 |
| 6 | unique FacesetC frames retrieved | up to 18/30 per phrase |

---

## Per-phrase showcase

Three test phrases under `outputs/showcase/`:

| folder | phrase | n_frames | latent_mse |
|---|---|---|---|
| 00_hello_world | "hello world" | 30 | 0.26 |
| 01_my_name_is_a_robot | "my name is a robot" | 30 | 0.22 |
| 02_a_quick_brown_fox_jumps | "a quick brown fox jumps" | 30 | 0.25 |

Each folder contains:
* `audio.wav` — pyttsx3 speech
* `wav2lip_output.gif` + `wav2lip_frames.npz` — raw 96×96 Wav2Lip output
* `synth_lip_strip.png` — VAE input
* `rendered_lip_strip.png` — grayscale lip retrieval
* **`facesetC_retrieval.gif`** — FacesetC frames matched to FAT outputs (full colour)
* **`facesetC_retrieval_strip.png`** — 20-frame strip of those retrievals
* `comparison.gif` — synth vs rendered side-by-side
* `commands.png` — 10-D trajectory
* `report.json`

---

## Headline takeaway

The user supplies a single photograph. Everything else — audio, target
lip frames, motor-command-tagged frames, learned VAE/FAT, and the
final speaking-face animation — is generated automatically.

For a real robot, replace **only** Phase 1 (FacesetC) with actual motor
babbling. The other 5 phases transfer unchanged.
