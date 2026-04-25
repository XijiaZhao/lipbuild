"""Phase 2 — Build FacesetB (synth speech targets) from one face.

Feed the same reference face + a smaller, separate text corpus through
Wav2Lip to produce ~500 frames that act as the "what the robot should
look like when speaking" target set (paper's FacesetB role). We do NOT
assign commands here — FacesetB is the target side of the pipeline.

Outputs:
    outputs/facesetB/
        images.npz         — (N, 64, 64) uint8 grayscale lip crops
        clip_index.npy     — (N, 2) (clip_id, frame_in_clip)
        faceset_wall.png   — mosaic of all frames
        sample_strip.png   — strip of 20 frames
        sample.gif         — animation of clip 0
        source_clips/      — per-clip wavs + npz
"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed, ensure_dir, get_device
from src.wav2lip_data import (
    load_reference_face, generate_faceset, frames_to_grayscale_crops,
    save_strip, save_gif, save_mosaic,
)


# FacesetB texts — disjoint from FacesetC so the synth set tests coverage
FACESET_B_TEXTS = [
    "hello there my name is robot",
    "how are you doing today",
    "i can speak many different words",
    "my lips move when i talk to you",
    "the weather is very nice outside",
    "please listen carefully to my voice",
    "one two three four five six seven",
    "good evening everyone how are you",
    "welcome to the laboratory",
    "the experiment is now beginning",
]


def main():
    cfg = load_config(ROOT / "configs/config.yaml")
    set_seed(cfg["seed"] + 7)
    device = get_device()
    out_dir = ensure_dir(ROOT / "outputs/facesetB")
    src_dir = ensure_dir(out_dir / "source_clips")

    ref_path = ROOT / "assets/531.jpg"
    ref_face = load_reference_face(ref_path, out_size=96)
    print(f"[02] reference face loaded: {ref_path.name}")

    print(f"[02] generating FacesetB from {len(FACESET_B_TEXTS)} phrases")
    clips = generate_faceset(
        FACESET_B_TEXTS, ref_face,
        sample_rate=cfg["synth"]["sample_rate"],
        fps=cfg["synth"]["fps"],
        hop_ms=cfg["synth"]["hop_ms"],
        assign_commands=False,
        device=device,
        rate_wpm_range=(150, 150),
        desc="FacesetB (Wav2Lip target frames)",
    )

    imgs64 = []
    idxs = []
    for ci, c in enumerate(clips):
        crops = frames_to_grayscale_crops(c["frames_bgr"], out_size=64)
        imgs64.append(crops)
        idxs.extend((ci, t) for t in range(len(crops)))
        sf.write(src_dir / f"clip_{ci:02d}.wav", c["wav"], c["sr"])
        np.savez_compressed(src_dir / f"clip_{ci:02d}.npz",
                             frames_bgr=c["frames_bgr"], text=c["text"])

    imgs64 = np.concatenate(imgs64, axis=0)
    idxs = np.asarray(idxs, dtype=np.int32)

    TARGET = cfg.get("faceset_b_size", 500)
    if len(imgs64) > TARGET:
        rng = np.random.default_rng(cfg["seed"] + 7)
        keep = np.zeros(len(imgs64), dtype=bool)
        sel = rng.choice(len(imgs64), size=TARGET, replace=False)
        keep[sel] = True
        imgs64 = imgs64[keep]; idxs = idxs[keep]
    print(f"[02] FacesetB final size: {len(imgs64)}")

    np.savez_compressed(out_dir / "images.npz",
                         images=imgs64, clip_index=idxs)
    np.save(out_dir / "clip_index.npy", idxs)

    save_strip(clips[0]["frames_bgr"], out_dir / "sample_strip.png", n_max=20)
    save_gif(clips[0]["frames_bgr"], out_dir / "sample.gif", fps=cfg["synth"]["fps"])
    save_mosaic(imgs64, out_dir / "faceset_wall.png", n_cols=25)

    (out_dir / "summary.json").write_text(json.dumps({
        "reference_image": str(ref_path.name),
        "n_source_clips": len(clips),
        "n_frames_total": int(len(imgs64)),
        "image_size": int(imgs64.shape[-1]),
    }, indent=2))
    print(f"[02] saved → {out_dir}")


if __name__ == "__main__":
    main()
