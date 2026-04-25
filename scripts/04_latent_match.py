"""Phase 4 — Iterative latent matching (FacesetB → nearest FacesetC)."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed, ensure_dir, get_device, grid_image
from src.vae import load_checkpoint as load_vae, encode_all
from src.matching import iterative_match


def main():
    cfg = load_config(ROOT / "configs/config.yaml")
    set_seed(cfg["seed"])
    device = get_device()
    out_dir = ensure_dir(ROOT / "outputs/matching")

    C = np.load(ROOT / "outputs/facesetC/images.npz")
    B = np.load(ROOT / "outputs/facesetB/images.npz")
    real_imgs = C["images"]; real_cmds = C["commands"]
    synth_imgs = B["images"]

    vae = load_vae(ROOT / "checkpoints/vae_hybrid.pt", device)
    print(f"[04] FacesetC={len(real_imgs)}  FacesetB={len(synth_imgs)}")

    # Expansion pool = full FacesetC with commands (same generation
    # distribution). Any NN in latent space is guaranteed to have a valid
    # command because every FacesetC frame is tagged.
    final_match, pool_imgs, pool_cmds, history = iterative_match(
        real_imgs, real_cmds, synth_imgs, vae, device,
        n_iterations=cfg["matching"]["n_iterations"],
        n_extra_per_iter=cfg["matching"]["n_extra_per_iter"],
        noise_std=cfg["matching"]["noise_std"],
        image_size=cfg["simulator"]["image_size"],
        seed=cfg["seed"],
        expansion_pool_imgs=real_imgs,
        expansion_pool_cmds=real_cmds,
    )

    np.savez_compressed(out_dir / "matched.npz",
                         indices=final_match.indices,
                         distances=final_match.distances,
                         matched_cmds=final_match.matched_cmds,
                         pool_imgs=pool_imgs,
                         pool_cmds=pool_cmds)

    plt.figure(figsize=(6, 3.5))
    its = [h["iter"] for h in history]
    plt.plot(its, [h["mean_dist"] for h in history], "-o", label="mean L2")
    plt.plot(its, [h["median_dist"] for h in history], "-s", label="median L2")
    plt.xlabel("iteration"); plt.ylabel("synth↔NN distance (latent)")
    plt.title("Iterative latent matching — convergence")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "convergence.png", dpi=120); plt.close()

    # synth target vs matched C image
    ids = np.linspace(0, len(synth_imgs) - 1, 12).astype(int)
    rows = []
    for i in ids:
        rows.append(synth_imgs[i])
        rows.append(final_match.matched_imgs[i])
    Image.fromarray(grid_image(rows, n_cols=12, pad=2, bg=255)).save(
        out_dir / "synth_vs_nn.png")

    (out_dir / "summary.json").write_text(json.dumps({
        "history": history,
        "final_mean_latent_dist": history[-1]["mean_dist"],
        "final_pool_size": int(len(pool_imgs)),
    }, indent=2))
    print(f"[04] mean latent dist: {history[0]['mean_dist']:.4f} → "
          f"{history[-1]['mean_dist']:.4f}")


if __name__ == "__main__":
    main()
