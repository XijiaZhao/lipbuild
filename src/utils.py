"""Shared utilities: config loading, seeding, IO helpers, plotting."""
from __future__ import annotations

import os
import random
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor_image(arr: np.ndarray) -> torch.Tensor:
    """uint8 (H,W) or (H,W,C) -> float [0,1] tensor (C,H,W)."""
    if arr.ndim == 2:
        arr = arr[None, ...]
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr.astype(np.float32) / 255.0)


def from_tensor_image(t: torch.Tensor) -> np.ndarray:
    """float [0,1] tensor (C,H,W) -> uint8 (H,W) or (H,W,C)."""
    a = t.detach().cpu().numpy().clip(0, 1)
    if a.shape[0] == 1:
        return (a[0] * 255).astype(np.uint8)
    return (a.transpose(1, 2, 0) * 255).astype(np.uint8)


def grid_image(images: list[np.ndarray], n_cols: int = 8, pad: int = 2, bg: int = 255) -> np.ndarray:
    """Tile a list of (H,W) or (H,W,C) uint8 images into a grid."""
    n = len(images)
    n_rows = (n + n_cols - 1) // n_cols
    h, w = images[0].shape[:2]
    has_c = images[0].ndim == 3
    if has_c:
        c = images[0].shape[2]
        canvas = np.full(
            ((h + pad) * n_rows + pad, (w + pad) * n_cols + pad, c), bg, dtype=np.uint8
        )
    else:
        canvas = np.full(
            ((h + pad) * n_rows + pad, (w + pad) * n_cols + pad), bg, dtype=np.uint8
        )
    for i, img in enumerate(images):
        r, c_ = divmod(i, n_cols)
        y0 = pad + r * (h + pad)
        x0 = pad + c_ * (w + pad)
        canvas[y0 : y0 + h, x0 : x0 + w] = img
    return canvas
