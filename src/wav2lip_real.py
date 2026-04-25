"""Real Wav2Lip (Rudrabha/Wav2Lip pretrained GAN) wrapper.

Loads the pretrained Wav2Lip checkpoint (~416 MB) and runs it on an
(audio waveform + reference face image) pair, returning a sequence of
generated lip-synced face frames at 25 fps.

This is the same component the paper uses to produce its training
targets — we ship it here so the pipeline can use the *actual* Wav2Lip
output (not a surrogate) when the pretrained weights are available.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path
import numpy as np
import cv2
import torch
from huggingface_hub import hf_hub_download

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parent.parent
_WAV2LIP_SRC = _ROOT / "third_party" / "Wav2Lip"


def _ensure_path():
    if str(_WAV2LIP_SRC) not in sys.path:
        sys.path.insert(0, str(_WAV2LIP_SRC))


def _download_checkpoint() -> str:
    return hf_hub_download(repo_id="Nekochu/Wav2Lip", filename="wav2lip.pth")


def _load_model(device: torch.device):
    _ensure_path()
    # Import here so the rest of the project doesn't require these.
    from models import Wav2Lip   # noqa: E402
    ckpt_path = _download_checkpoint()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # strip 'module.' prefix if present
    sd = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    m = Wav2Lip()
    m.load_state_dict(sd)
    m.to(device).eval()
    return m


# ---------------------------------------------------------------- audio → mels

def _melspec(wav: np.ndarray, sr: int) -> np.ndarray:
    """Match the exact preprocessing used by Wav2Lip (`audio.py`).

    Returns an (80, T) mel-spectrogram (80 mel bins × T time steps),
    matching the shape Wav2Lip's inference code indexes.
    """
    _ensure_path()
    import audio as wav2lip_audio   # noqa: E402
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    return wav2lip_audio.melspectrogram(wav)    # (80, T)


# ---------------------------------------------------------------- main driver

def synthesize(
    audio_wav: np.ndarray, audio_sr: int,
    reference_face_bgr: np.ndarray,
    fps: int = 25,
    device: torch.device | None = None,
) -> np.ndarray:
    """Generate lip-synced frames.

    Parameters
    ----------
    audio_wav : mono waveform, float32 in [-1,1]
    audio_sr  : sample rate of audio_wav
    reference_face_bgr : reference face as a BGR uint8 image (the Wav2Lip model
        expects an input sized to 96x96 when passed to the generator, but the
        upstream pipeline in the public repo crops from a larger image).
    fps : output framerate.

    Returns
    -------
    frames : (T, 96, 96, 3) uint8 array of generated lip-region frames.
        Each frame is the model's direct 96×96 output.
    """
    if device is None:
        device = torch.device("cpu")
    model = _load_model(device)

    mel = _melspec(audio_wav, audio_sr)     # (80, T_mel)
    mel_step_size = 16                      # per-chunk = 16 frames ≈ 0.2 s

    # Reference face: resize to 96x96
    face = cv2.resize(reference_face_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    face_img = face.copy()
    face_masked = face.copy()
    face_masked[96 // 2 :] = 0              # Wav2Lip conditions on upper half

    # For each audio window, produce one lip-synced frame.
    n_video_frames = max(1, int(round(len(audio_wav) / audio_sr * fps)))
    mel_chunks = []
    mel_idx_multiplier = 80.0 / fps
    for i in range(n_video_frames):
        s = int(i * mel_idx_multiplier)
        if s + mel_step_size > mel.shape[1]:
            s = max(0, mel.shape[1] - mel_step_size)
        mel_chunks.append(mel[:, s : s + mel_step_size])   # (80, 16)
    mel_chunks = np.stack(mel_chunks)[:, None, :, :]       # (T, 1, 80, 16)

    # Batch face tensor: same ref face repeated across all frames
    img_batch = np.concatenate([face_masked, face_img], axis=2)  # (96,96,6)
    img_batch = img_batch.astype(np.float32) / 255.0
    img_batch = np.repeat(img_batch[None, ...], n_video_frames, axis=0)
    img_batch = img_batch.transpose(0, 3, 1, 2)   # (T,6,96,96)

    out_frames = []
    BATCH = 32
    with torch.no_grad():
        for k in range(0, n_video_frames, BATCH):
            ib = torch.from_numpy(img_batch[k : k + BATCH]).float().to(device)
            mb = torch.from_numpy(mel_chunks[k : k + BATCH]).float().to(device)
            pred = model(mb, ib)                  # (b, 3, 96, 96) in [0,1]
            pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
            out_frames.append(pred.clip(0, 255).astype(np.uint8))
    return np.concatenate(out_frames, axis=0)     # (T, 96, 96, 3) BGR
