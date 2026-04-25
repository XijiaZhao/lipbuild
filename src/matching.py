"""Phase 4 — Iterative latent matching (real-image version).

Same logic as before, but without the simulator: extra pool points are
constructed by sampling jittered descriptors from neighbours of matched
commands, then swapping in the pool image whose descriptor is closest
to the jittered target. The pipeline still converges because the pool
densifies around the speech trajectory in latent space.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .vae import VAE, encode_all


@dataclass
class MatchResult:
    indices: np.ndarray
    distances: np.ndarray
    matched_cmds: np.ndarray
    matched_imgs: np.ndarray


def nearest_neighbour(synth_latents: np.ndarray, real_latents: np.ndarray,
                       real_cmds: np.ndarray, real_imgs: np.ndarray) -> MatchResult:
    d = np.sqrt(((synth_latents[:, None, :] - real_latents[None, :, :]) ** 2).sum(-1))
    idx = d.argmin(axis=1)
    dist = d[np.arange(len(idx)), idx]
    return MatchResult(idx, dist, real_cmds[idx], real_imgs[idx])


def _nearest_in_descriptor_space(target_desc: np.ndarray,
                                  pool_descs: np.ndarray,
                                  pool_imgs: np.ndarray):
    d = np.linalg.norm(pool_descs - target_desc[None, :], axis=1)
    i = int(np.argmin(d))
    return pool_imgs[i].copy(), pool_descs[i].copy(), i


def expand_real_pool(matched_cmds: np.ndarray,
                     pool_imgs_all: np.ndarray, pool_descs_all: np.ndarray,
                     n_extra: int, noise_std: float, seed: int):
    """Around each matched descriptor, sample jittered descriptors and look up
    the nearest pool image — this adds speech-like samples to the working pool
    without generating new imagery (LFW is fixed)."""
    rng = np.random.default_rng(seed)
    extra_cmds, extra_imgs = [], []
    if len(matched_cmds) == 0:
        return (np.zeros((0, matched_cmds.shape[1] if matched_cmds.ndim == 2 else 10), np.float32),
                np.zeros((0, pool_imgs_all.shape[1], pool_imgs_all.shape[2]), np.uint8))
    n_per_seed = max(1, n_extra // max(1, len(matched_cmds)))
    for c in matched_cmds:
        for _ in range(n_per_seed):
            jitter = rng.normal(0, noise_std, size=len(c)).astype(np.float32)
            cand = np.clip(c + jitter, 0.0, 1.0)
            img, desc, _ = _nearest_in_descriptor_space(cand, pool_descs_all, pool_imgs_all)
            extra_cmds.append(desc); extra_imgs.append(img)
            if len(extra_cmds) >= n_extra:
                break
        if len(extra_cmds) >= n_extra:
            break
    return np.stack(extra_cmds), np.stack(extra_imgs)


def iterative_match(
    real_imgs: np.ndarray, real_cmds: np.ndarray,
    synth_imgs: np.ndarray, vae: VAE, device: torch.device,
    n_iterations: int, n_extra_per_iter: int, noise_std: float,
    image_size: int, seed: int = 0,
    expansion_pool_imgs: np.ndarray | None = None,
    expansion_pool_cmds: np.ndarray | None = None,
):
    history = []
    pool_imgs = real_imgs.copy()
    pool_cmds = real_cmds.copy()
    # Expansion pool: a larger LFW slice we can draw previously-unseen samples
    # from during iteration. If not provided, fall back to the babble pool
    # (iteration becomes a no-op but the structure is preserved).
    if expansion_pool_imgs is None:
        pool_imgs_all = real_imgs.copy()
        pool_descs_all = real_cmds.copy()
    else:
        pool_imgs_all = expansion_pool_imgs.copy()
        pool_descs_all = expansion_pool_cmds.copy()
    m: MatchResult | None = None
    for it in range(n_iterations):
        L_real = encode_all(vae, pool_imgs, device)
        L_synth = encode_all(vae, synth_imgs, device)
        m = nearest_neighbour(L_synth, L_real, pool_cmds, pool_imgs)
        mean_d = float(m.distances.mean())
        median_d = float(np.median(m.distances))
        max_d = float(m.distances.max())
        history.append({"iter": it, "n_pool": len(pool_imgs),
                        "mean_dist": mean_d, "median_dist": median_d,
                        "max_dist": max_d})
        print(f"  [match] iter {it}: pool={len(pool_imgs)}  "
              f"mean_d={mean_d:.4f} median={median_d:.4f}")
        if it < n_iterations - 1:
            extra_cmds, extra_imgs = expand_real_pool(
                m.matched_cmds, pool_imgs_all, pool_descs_all,
                n_extra_per_iter, noise_std, seed + it)
            if len(extra_imgs) > 0:
                pool_imgs = np.concatenate([pool_imgs, extra_imgs], axis=0)
                pool_cmds = np.concatenate([pool_cmds, extra_cmds], axis=0)
    return m, pool_imgs, pool_cmds, history
