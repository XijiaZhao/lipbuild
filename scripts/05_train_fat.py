"""Phase 5 — Train the Facial Action Transformer."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed, ensure_dir, get_device
from src.vae import load_checkpoint as load_vae, encode_all
from src.fat import Sequence, train_fat, predict_sequence, save_checkpoint


def main():
    cfg = load_config(ROOT / "configs/config.yaml")
    set_seed(cfg["seed"])
    device = get_device()
    out_dir = ensure_dir(ROOT / "outputs/fat")
    ckpt_dir = ensure_dir(ROOT / "checkpoints")

    B = np.load(ROOT / "outputs/facesetB/images.npz")
    M = np.load(ROOT / "outputs/matching/matched.npz")
    synth_frames = B["images"]; clip_idx = B["clip_index"]
    matched_cmds = M["matched_cmds"]
    print(f"[05] synth={len(synth_frames)}  clips={int(clip_idx[:,0].max())+1}")

    vae = load_vae(ckpt_dir / "vae_hybrid.pt", device)
    latents = encode_all(vae, synth_frames, device)

    sequences = []
    n_clips = int(clip_idx[:, 0].max()) + 1
    for c in range(n_clips):
        mask = clip_idx[:, 0] == c
        order = clip_idx[mask][:, 1].argsort()
        sequences.append(Sequence(cmds=matched_cmds[mask][order],
                                   lats=latents[mask][order]))

    model, losses = train_fat(
        sequences,
        latent_dim=cfg["vae"]["latent_dim"], dof=cfg["simulator"]["dof"],
        d_model=cfg["fat"]["d_model"], nhead=cfg["fat"]["nhead"],
        num_enc_layers=cfg["fat"]["num_enc_layers"],
        num_dec_layers=cfg["fat"]["num_dec_layers"],
        dim_feedforward=cfg["fat"]["dim_feedforward"],
        dropout=cfg["fat"]["dropout"],
        past=cfg["fat"]["context_past"], future=cfg["fat"]["context_future"],
        batch_size=cfg["fat"]["batch_size"], lr=cfg["fat"]["lr"],
        epochs=cfg["fat"]["epochs"],
        closure_actuators=cfg["fat"]["closure_actuators"],
        closure_weight=cfg["fat"]["closure_weight"],
        device=device,
    )
    meta = {
        "latent_dim": cfg["vae"]["latent_dim"], "dof": cfg["simulator"]["dof"],
        "d_model": cfg["fat"]["d_model"], "nhead": cfg["fat"]["nhead"],
        "num_enc_layers": cfg["fat"]["num_enc_layers"],
        "num_dec_layers": cfg["fat"]["num_dec_layers"],
        "dim_feedforward": cfg["fat"]["dim_feedforward"],
        "dropout": cfg["fat"]["dropout"],
        "past": cfg["fat"]["context_past"],
        "future": cfg["fat"]["context_future"],
    }
    save_checkpoint(model, ckpt_dir / "fat.pt", meta)

    test = sequences[0]
    fat_pred = predict_sequence(model, test.lats, past=meta["past"],
                                 future=meta["future"], init_cmd=test.cmds[0],
                                 device=device)
    nn_jitter = float(np.mean(np.abs(np.diff(test.cmds, axis=0))))
    fat_jitter = float(np.mean(np.abs(np.diff(fat_pred, axis=0))))

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1); plt.plot(test.cmds[:, 9], label="NN match"); plt.plot(fat_pred[:, 9], label="FAT")
    plt.ylabel("jaw open"); plt.legend(); plt.ylim(0, 1)
    plt.subplot(1, 2, 2); plt.plot(test.cmds[:, 0], label="NN match"); plt.plot(fat_pred[:, 0], label="FAT")
    plt.ylabel("upper lip"); plt.legend(); plt.ylim(0, 1)
    plt.tight_layout(); plt.savefig(out_dir / "smoothness.png", dpi=120); plt.close()

    plt.figure(figsize=(6, 3.5))
    plt.plot([l["loss"] for l in losses], label="total")
    plt.plot([l["mae"] for l in losses], label="MAE")
    plt.plot([l["closure"] for l in losses], label="closure")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("FAT training")
    plt.tight_layout(); plt.savefig(out_dir / "loss_curve.png", dpi=120); plt.close()

    (out_dir / "summary.json").write_text(json.dumps({
        "final_loss": losses[-1],
        "n_train_sequences": len(sequences),
        "nn_jitter": nn_jitter, "fat_jitter": fat_jitter,
        "jitter_reduction_pct": float((nn_jitter - fat_jitter) / max(nn_jitter, 1e-9) * 100),
    }, indent=2))
    print("[05] done")


if __name__ == "__main__":
    main()
