"""Single-image data generation via Wav2Lip.

This is the **only** data loader in the project. Everything starts from
one front-face photo (`assets/531.jpg` by default):

    FacesetA : {the single reference face}                    — 1 image
        │
        │      (TTS audio + FacesetA)
        ▼
    FacesetB : Wav2Lip outputs for a FIXED set of sentences   — ~500 frames
               Used as the "what the robot should look like when
               speaking" synth corpus (paper's role for Wav2Lip).
        │
        │      (many more TTS variations + FacesetA, each tagged
        │       with a PRESET 10-DoF command vector)
        ▼
    FacesetC : Wav2Lip outputs for a LARGER set of sentences  — ~1000 frames
               Used as the "motor-babbling" corpus stand-in: each frame
               is assigned a synthetic 10-DoF command derived from
               audio features of its sentence, playing the role of the
               real robot's servo commands.

Why this works: the REAL pipeline needs photos of the robot paired with
motor commands (FacesetC) and audio-driven target photos (FacesetB). In
simulation with no hardware we generate BOTH via Wav2Lip, assigning a
heuristic 10-DoF descriptor to FacesetC. The command assignment is
deterministic per audio window, so the (frame → command) mapping is
self-consistent — exactly what the VAE+FAT need to learn.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import numpy as np
import cv2
import torch
import librosa
from PIL import Image
from tqdm import tqdm

from .real_tts import text_to_wav
from .wav2lip_real import synthesize


# ---------------------------------------------------------------- face prep

def load_reference_face(path: str | Path, out_size: int = 96) -> np.ndarray:
    """Load a front-face photo and resize to (out_size, out_size, 3) BGR.

    We try a Haar face detector first; if nothing is found (as can happen
    with stylised / artistic faces), we fall back to a centred square crop
    of the image — the downstream model is robust to this."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cc = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cc.detectMultiScale(gray, 1.1, 4)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face = img[y : y + h, x : x + w]
    else:
        # centre-crop to a square
        h, w = img.shape[:2]
        s = min(h, w)
        y0 = (h - s) // 2
        x0 = (w - s) // 2
        face = img[y0 : y0 + s, x0 : x0 + s]
    return cv2.resize(face, (out_size, out_size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- audio feats

@dataclass
class AudioFeatures:
    energy: np.ndarray
    centroid: np.ndarray
    low_ratio: np.ndarray
    times_sec: np.ndarray


def extract_audio_features(wav: np.ndarray, sr: int, hop_ms: int) -> AudioFeatures:
    hop = max(1, int(sr * hop_ms / 1000))
    win = hop * 2
    rms = librosa.feature.rms(y=wav, frame_length=win, hop_length=hop, center=True)[0]
    cent = librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=max(256, win),
                                              hop_length=hop)[0]
    S = np.abs(librosa.stft(wav, n_fft=max(256, win), hop_length=hop, center=True))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=max(256, win))
    low_mask = freqs < 400
    low_ratio = S[low_mask].sum(axis=0) / (S.sum(axis=0) + 1e-9)
    T = min(len(rms), len(cent), len(low_ratio))
    rms = rms[:T]; cent = cent[:T]; low_ratio = low_ratio[:T]
    times = np.arange(T) * hop / sr
    rms_n = np.clip(rms / (np.percentile(rms, 95) + 1e-6), 0, 1.5)
    cent_n = np.clip(cent / 4000.0, 0, 1)
    low_n = np.clip(low_ratio, 0, 1)
    return AudioFeatures(rms_n.astype(np.float32),
                         cent_n.astype(np.float32),
                         low_n.astype(np.float32),
                         times.astype(np.float32))


def features_to_command(feat: AudioFeatures, t: int) -> np.ndarray:
    """Preset 10-DoF command derived from audio cues at frame t.

    Used to tag FacesetC frames with a deterministic servo-like vector,
    playing the role of the motor commands recorded during real-robot
    motor babbling.
    """
    e = float(feat.energy[t]); c = float(feat.centroid[t]); lo = float(feat.low_ratio[t])
    voiced = e > 0.08
    cmd = np.full(10, 0.40, dtype=np.float32)
    if not voiced:
        cmd[9] = 0.05; cmd[0] = 0.80; cmd[1] = 0.80
        return cmd
    jaw = np.clip(0.1 + 0.90 * e, 0, 1)
    smile = np.clip(c, 0, 1); rnd = 1.0 - smile
    cmd[0] = np.clip(0.55 - 0.45 * jaw + 0.35 * lo, 0, 1)   # upper-lip press
    cmd[1] = np.clip(0.55 - 0.40 * jaw + 0.40 * lo, 0, 1)   # lower-lip press
    cmd[2] = np.clip(0.50 - 0.45 * smile + 0.40 * rnd, 0, 1)  # L-corner H
    cmd[3] = np.clip(0.50 + 0.25 * smile, 0, 1)               # L-corner V
    cmd[4] = np.clip(0.50 - 0.45 * smile + 0.40 * rnd, 0, 1)  # R-corner H
    cmd[5] = np.clip(0.50 + 0.25 * smile, 0, 1)               # R-corner V
    cmd[6] = np.clip(0.05 + 0.70 * smile * jaw, 0, 1)         # upper-centre lift
    cmd[7] = np.clip(0.10 + 0.45 * jaw, 0, 1)
    cmd[8] = np.clip(0.10 + 0.45 * jaw, 0, 1)
    cmd[9] = jaw
    if lo > 0.55 and e < 0.4:                                  # bilabial closure
        cmd = np.array([0.85, 0.85, 0.45, 0.50, 0.45, 0.50, 0.00, 0.85, 0.85, 0.03],
                       dtype=np.float32)
    return cmd


# ---------------------------------------------------------------- frame gen

def _resample_features(feat: AudioFeatures, n_frames: int) -> AudioFeatures:
    grid_t = np.linspace(0, feat.times_sec[-1] if len(feat.times_sec) > 0 else 0,
                          n_frames)
    def _i(x):
        if len(feat.times_sec) == 0: return np.zeros(n_frames, np.float32)
        return np.interp(grid_t, feat.times_sec, x).astype(np.float32)
    return AudioFeatures(_i(feat.energy), _i(feat.centroid), _i(feat.low_ratio),
                         grid_t.astype(np.float32))


def generate_clip(text: str, ref_face_bgr: np.ndarray, *,
                  sample_rate: int, fps: int, hop_ms: int,
                  assign_commands: bool, device: torch.device,
                  rate_wpm: int | None = None,
                  seed: int | None = None) -> dict:
    """Wav2Lip one clip from text. Returns
    { frames: (T,96,96,3 uint8), commands: (T,10) or None,
      wav: (N,) float32, sr: int, feat: AudioFeatures, text: str }."""
    wav = text_to_wav(text, sample_rate=sample_rate, rate=rate_wpm)
    frames_bgr = synthesize(wav, sample_rate, ref_face_bgr, fps=fps, device=device)
    feat_raw = extract_audio_features(wav, sample_rate, hop_ms)
    feat = _resample_features(feat_raw, len(frames_bgr))
    commands = None
    if assign_commands:
        commands = np.stack([features_to_command(feat, t) for t in range(len(frames_bgr))])
    return {
        "text": text, "wav": wav, "sr": sample_rate, "frames_bgr": frames_bgr,
        "commands": commands, "feat": feat, "fps": fps,
    }


def generate_faceset(texts: list[str], ref_face_bgr: np.ndarray, *,
                    sample_rate: int, fps: int, hop_ms: int,
                    assign_commands: bool, device: torch.device,
                    rate_wpm_range: tuple[int, int] = (150, 150),
                    desc: str = "Wav2Lip faceset") -> list[dict]:
    """Generate multiple clips; `rate_wpm_range` varies TTS speed per clip
    to add temporal diversity (so different clips produce different lip
    trajectories even if text partially overlaps)."""
    rng = np.random.default_rng(0)
    clips = []
    for i, t in enumerate(tqdm(texts, desc=desc)):
        if rate_wpm_range[0] == rate_wpm_range[1]:
            rate = rate_wpm_range[0]
        else:
            rate = int(rng.integers(rate_wpm_range[0], rate_wpm_range[1] + 1))
        clips.append(generate_clip(
            t, ref_face_bgr, sample_rate=sample_rate, fps=fps,
            hop_ms=hop_ms, assign_commands=assign_commands, device=device,
            rate_wpm=rate))
    return clips


# ---------------------------------------------------------------- IO helpers

def frames_to_grayscale_crops(frames_bgr: np.ndarray, out_size: int = 64
                              ) -> np.ndarray:
    """Downstream VAE takes 64×64 grayscale; lower-half of 96×96 frame
    is the lip region the model regenerated."""
    n = len(frames_bgr)
    out = np.zeros((n, out_size, out_size), dtype=np.uint8)
    for i, f in enumerate(frames_bgr):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        # crop lower half (96x48) — that's where Wav2Lip regenerates pixels
        lower = gray[48:, :]
        lower = cv2.resize(lower, (out_size, out_size), interpolation=cv2.INTER_AREA)
        out[i] = lower
    return out


def save_strip(frames_bgr: np.ndarray, path: Path, n_max: int = 20) -> None:
    n = len(frames_bgr)
    ids = np.linspace(0, n - 1, min(n_max, n)).astype(int)
    strip = np.concatenate([cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB)
                             for i in ids], axis=1)
    Image.fromarray(strip).save(path)


def save_gif(frames_bgr: np.ndarray, path: Path, fps: int) -> None:
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr]
    pil[0].save(path, save_all=True, append_images=pil[1:],
                duration=max(1, int(1000 / fps)), loop=0)


def save_mosaic(all_frames_rgb_lower: np.ndarray, path: Path,
                n_cols: int = 20) -> None:
    """Save a whole-dataset 'wall' showing lip-region variation."""
    n = len(all_frames_rgb_lower)
    h, w = all_frames_rgb_lower.shape[1], all_frames_rgb_lower.shape[2]
    n_rows = (n + n_cols - 1) // n_cols
    pad = 1
    canvas = np.full(((h + pad) * n_rows + pad, (w + pad) * n_cols + pad),
                     255, dtype=np.uint8)
    for i, im in enumerate(all_frames_rgb_lower):
        r, c = divmod(i, n_cols)
        canvas[pad + r * (h + pad): pad + r * (h + pad) + h,
                pad + c * (w + pad): pad + c * (w + pad) + w] = im
    Image.fromarray(canvas).save(path)
