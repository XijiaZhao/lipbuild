"""Phase 3 — Train Real-VAE on FacesetC, then Hybrid-VAE on C ∪ B."""
from pathlib import Path
import json
import sys
import copy
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed, ensure_dir, get_device, grid_image
from src.vae import (VAE, train_real_vae, train_hybrid_vae, encode_all,
                     reconstruct, save_checkpoint)


def _save_recon(model, real_imgs, synth_imgs, device, path):
    real_sel = real_imgs[:8]; synth_sel = synth_imgs[:8]
    rec_real = reconstruct(model, real_sel, device)
    rec_synth = reconstruct(model, synth_sel, device)
    rows = list(real_sel) + list(rec_real) + list(synth_sel) + list(rec_synth)
    Image.fromarray(grid_image(rows, n_cols=8, pad=2, bg=255)).save(path)


def _tsne_plot(latents, labels, path):
    try:
        from sklearn.manifold import TSNE
        emb = TSNE(n_components=2, init="pca", perplexity=30,
                    random_state=0, learning_rate="auto").fit_transform(latents)
    except Exception:
        from sklearn.decomposition import PCA
        emb = PCA(n_components=2).fit_transform(latents)
    plt.figure(figsize=(6, 5))
    for lab, name, c in [(0, "FacesetC (babble)", "tab:blue"),
                          (1, "FacesetB (synth)", "tab:red")]:
        m = labels == lab
        plt.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.6, label=name, c=c)
    plt.legend(); plt.title("VAE latent space")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main():
    cfg = load_config(ROOT / "configs/config.yaml")
    set_seed(cfg["seed"])
    device = get_device()
    out_dir = ensure_dir(ROOT / "outputs/vae")
    ckpt_dir = ensure_dir(ROOT / "checkpoints")

    C = np.load(ROOT / "outputs/facesetC/images.npz")
    B = np.load(ROOT / "outputs/facesetB/images.npz")
    real_imgs = C["images"]; synth_imgs = B["images"]
    print(f"[03] FacesetC={len(real_imgs)}  FacesetB={len(synth_imgs)}  device={device}")

    real_vae = VAE(image_size=cfg["simulator"]["image_size"],
                    channels=cfg["simulator"]["channels"],
                    latent_dim=cfg["vae"]["latent_dim"],
                    base_ch=cfg["vae"]["base_ch"]).to(device)
    print("[03] training Real-VAE on FacesetC")
    res_real = train_real_vae(real_vae, real_imgs,
                               epochs=cfg["vae"]["epochs_real"],
                               batch_size=cfg["vae"]["batch_size"],
                               lr=cfg["vae"]["lr"],
                               beta_kl=cfg["vae"]["beta_kl"],
                               device=device)
    save_checkpoint(real_vae, ckpt_dir / "vae_real.pt")
    _save_recon(real_vae, real_imgs, synth_imgs, device,
                 out_dir / "real_vae_recon.png")

    hybrid_vae = copy.deepcopy(real_vae)
    real_frozen = copy.deepcopy(real_vae); real_frozen.eval()
    print("[03] training Hybrid-VAE on FacesetC ∪ FacesetB")
    res_hybrid = train_hybrid_vae(
        hybrid_vae, real_imgs, synth_imgs, real_frozen,
        epochs=cfg["vae"]["epochs_hybrid"],
        batch_size=cfg["vae"]["batch_size"],
        lr=cfg["vae"]["lr"],
        beta_kl=cfg["vae"]["beta_kl"],
        distance_weight=cfg["vae"]["hybrid_distance_weight"],
        device=device)
    save_checkpoint(hybrid_vae, ckpt_dir / "vae_hybrid.pt")
    _save_recon(hybrid_vae, real_imgs, synth_imgs, device,
                 out_dir / "hybrid_vae_recon.png")

    L_real = encode_all(hybrid_vae, real_imgs[: min(400, len(real_imgs))], device)
    L_synth = encode_all(hybrid_vae, synth_imgs[: min(400, len(synth_imgs))], device)
    Ls = np.concatenate([L_real, L_synth], axis=0)
    labs = np.concatenate([np.zeros(len(L_real)), np.ones(len(L_synth))])
    _tsne_plot(Ls, labs, out_dir / "latent_space.png")

    plt.figure(figsize=(6, 3.5))
    plt.plot(res_real.losses, label="Real-VAE", color="tab:blue")
    plt.plot(range(len(res_real.losses),
                    len(res_real.losses) + len(res_hybrid.losses)),
             res_hybrid.losses, label="Hybrid-VAE", color="tab:red")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("VAE training")
    plt.tight_layout(); plt.savefig(out_dir / "loss_curve.png", dpi=120); plt.close()

    (out_dir / "summary.json").write_text(json.dumps({
        "real_vae": {"final_loss": float(res_real.losses[-1]),
                      "val_mse": float(res_real.val_mse)},
        "hybrid_vae": {"final_loss": float(res_hybrid.losses[-1]),
                        "val_mse_synth": float(res_hybrid.val_mse)},
        "n_real": int(len(real_imgs)), "n_synth": int(len(synth_imgs)),
    }, indent=2))
    print("[03] done")


if __name__ == "__main__":
    main()
