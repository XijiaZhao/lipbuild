"""Phase 6 — End-to-end inference for new phrases.

    text  →  TTS  →  audio.wav
                        │
                        ▼
                  Wav2Lip(audio, 531.jpg) → synth frames (unseen phrase)
                        │
                        ▼                    VAE.encode
                        ▼                         │
                                                  ▼
                                                 FAT → 10-DoF command sequence
                                                  │
                                                  ▼   (retrieve nearest FacesetC frame)
                                                  ▼
                                              rendered strip + gif
"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed, ensure_dir, get_device, grid_image
from src.vae import load_checkpoint as load_vae, encode_all
from src.fat import load_checkpoint as load_fat, predict_sequence
from src.wav2lip_data import (load_reference_face, generate_clip,
                               frames_to_grayscale_crops, save_gif,
                               save_strip)


DOF_LABELS = [
    "upper-lip press", "lower-lip press",
    "L corner H",      "L corner V",
    "R corner H",      "R corner V",
    "upper-centre lift", "upper L lift", "upper R lift",
    "jaw open",
]


TEST_PHRASES = [
    "hello world",
    "my name is a robot",
    "a quick brown fox jumps",
]


def _strip(frames, n_max=12):
    n = len(frames)
    ids = np.linspace(0, n - 1, min(n_max, n)).astype(int)
    return grid_image([frames[i] for i in ids], n_cols=len(ids), pad=2, bg=255)


def _side_by_side_gif(synth, rendered, path, fps):
    pad = 2
    h, w = synth.shape[1:]
    cw = 2 * w + 3 * pad; ch = h + 2 * pad
    pil = []
    for s, r in zip(synth, rendered):
        c = np.full((ch, cw), 255, dtype=np.uint8)
        c[pad:pad+h, pad:pad+w] = s
        c[pad:pad+h, 2*pad+w:2*pad+2*w] = r
        pil.append(Image.fromarray(c))
    pil[0].save(path, save_all=True, append_images=pil[1:],
                 duration=max(1, int(1000/fps)), loop=0)


def _plot_cmds(cmds, path, labels):
    fig, axes = plt.subplots(2, 5, figsize=(15, 5), sharex=True)
    for d, ax in enumerate(axes.flat):
        ax.plot(cmds[:, d], color="tab:red")
        ax.set_ylim(0, 1); ax.set_title(labels[d], fontsize=9)
    fig.suptitle("FAT-predicted 10-DoF command trajectory")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main():
    cfg = load_config(ROOT / "configs/config.yaml")
    set_seed(cfg["seed"] + 1)
    device = get_device()
    show_dir = ensure_dir(ROOT / "outputs/showcase")
    ckpt_dir = ROOT / "checkpoints"

    vae = load_vae(ckpt_dir / "vae_hybrid.pt", device)
    fat, fat_meta = load_fat(ckpt_dir / "fat.pt", device)

    # retrieval pool for rendering (FacesetC). `pool_imgs` is the 64x64
    # grayscale lip crops (matches the VAE's input space); `pool_bgr` is
    # the full 96x96 colour Wav2Lip frame so the user-facing showcase GIF
    # shows complete faces, not just lip strips.
    C = np.load(ROOT / "outputs/facesetC/images.npz")
    pool_imgs = C["images"]; pool_cmds = C["commands"]
    pool_bgr = C["frames_bgr"] if "frames_bgr" in C.files else None

    ref_face = load_reference_face(ROOT / "assets/531.jpg", out_size=96)

    overall = []
    for i, phrase in enumerate(TEST_PHRASES):
        slug = "".join(ch if ch.isalnum() else "_" for ch in phrase)[:32]
        clip_dir = ensure_dir(show_dir / f"{i:02d}_{slug}")

        # Phase-6 Wav2Lip call (just like training)
        clip = generate_clip(
            phrase, ref_face,
            sample_rate=cfg["synth"]["sample_rate"],
            fps=cfg["showcase"]["fps"],
            hop_ms=cfg["synth"]["hop_ms"],
            assign_commands=False, device=device,
        )
        synth64 = frames_to_grayscale_crops(clip["frames_bgr"], out_size=64)
        latents = encode_all(vae, synth64, device)
        init_cmd = np.full((10,), 0.4, dtype=np.float32)
        cmds = predict_sequence(fat, latents, past=fat_meta["past"],
                                 future=fat_meta["future"],
                                 init_cmd=init_cmd, device=device)

        # retrieve nearest FacesetC frame per predicted command
        def _retrieve_idx(c):
            d = np.linalg.norm(pool_cmds - c[None, :], axis=1)
            return int(np.argmin(d))
        idxs = [_retrieve_idx(c) for c in cmds]
        rendered = np.stack([pool_imgs[i] for i in idxs])
        rendered_bgr = (np.stack([pool_bgr[i] for i in idxs])
                         if pool_bgr is not None else None)

        sf.write(clip_dir / "audio.wav", clip["wav"], clip["sr"])
        # Save the FULL Wav2Lip output (color BGR frames)
        save_gif(clip["frames_bgr"], clip_dir / "wav2lip_output.gif",
                  fps=cfg["showcase"]["fps"])
        np.savez_compressed(clip_dir / "wav2lip_frames.npz",
                             frames_bgr=clip["frames_bgr"])

        # FacesetC retrieval — animated full-colour GIF + strip
        if rendered_bgr is not None:
            save_gif(rendered_bgr,
                      clip_dir / "facesetC_retrieval.gif",
                      fps=cfg["showcase"]["fps"])
            save_strip(rendered_bgr,
                        clip_dir / "facesetC_retrieval_strip.png",
                        n_max=20)

        # Downstream grayscale strips (lip-region only, what the VAE/FAT see)
        Image.fromarray(_strip(synth64)).save(clip_dir / "synth_lip_strip.png")
        Image.fromarray(_strip(rendered)).save(clip_dir / "rendered_lip_strip.png")
        _side_by_side_gif(synth64, rendered, clip_dir / "comparison.gif",
                           cfg["showcase"]["fps"])
        _plot_cmds(cmds, clip_dir / "commands.png", DOF_LABELS)

        L_s = encode_all(vae, synth64, device)
        L_r = encode_all(vae, rendered, device)
        latent_mse = float(np.mean((L_s - L_r) ** 2))
        report = {
            "phrase": phrase,
            "n_frames": int(len(cmds)),
            "audio_duration_sec": float(len(clip["wav"]) / clip["sr"]),
            "latent_mse_render_vs_synth": latent_mse,
        }
        (clip_dir / "report.json").write_text(json.dumps(report, indent=2))
        print(f"  - {phrase!r:30s}  latent_mse={latent_mse:.5f}")
        overall.append(report)

    avg = {
        "n_phrases": len(overall),
        "avg_latent_mse": float(np.mean([r["latent_mse_render_vs_synth"] for r in overall])),
    }
    (show_dir / "summary.json").write_text(json.dumps(
        {"phrase_reports": overall, "averages": avg}, indent=2))
    print("[06] done", json.dumps(avg, indent=2))


if __name__ == "__main__":
    main()
