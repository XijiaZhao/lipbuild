#!/usr/bin/env bash
# End-to-end pipeline starting from a single front-face photo.
set -euo pipefail
cd "$(dirname "$0")"

echo "=== PHASE 1: FacesetC  (Wav2Lip + preset 10-DoF commands, ~1000 frames) ==="
python3 scripts/01_make_facesetC.py

echo "=== PHASE 2: FacesetB  (Wav2Lip synth speech targets, ~500 frames) ==="
python3 scripts/02_make_facesetB.py

echo "=== PHASE 3: VAE training (Real then Hybrid) ==="
python3 scripts/03_train_vae.py

echo "=== PHASE 4: Iterative latent matching ==="
python3 scripts/04_latent_match.py

echo "=== PHASE 5: Facial Action Transformer ==="
python3 scripts/05_train_fat.py

echo "=== PHASE 6: End-to-end inference on new phrases ==="
python3 scripts/06_inference.py

echo "=== all phases complete ==="
echo "   outputs/facesetC/      — 1000 synth {image, command} pairs"
echo "   outputs/facesetB/      — 500 synth speech target frames"
echo "   outputs/vae/           — trained VAE + latent visualisations"
echo "   outputs/matching/      — matched NN pairs + convergence"
echo "   outputs/fat/           — FAT training curves + checkpoint"
echo "   outputs/showcase/      — final end-to-end demo per phrase"
