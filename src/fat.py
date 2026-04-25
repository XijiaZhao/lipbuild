"""Phase 5 — Facial Action Transformer.

Encoder-decoder transformer that ingests
    encoder input :  past commands  [A_{t-K}, ..., A_{t-1}]
    decoder input :  future targets [L_t, ..., L_{t+H}]
and outputs
    decoder output:  predicted cmds [A_t, ..., A_{t+H}]

Trained on (L, A) sequences obtained from latent matching. Loss is
mean-absolute-error plus the paper's "closure loss" — an extra penalty
for incomplete lip closure on bilabial frames (i.e. frames whose target
command demands fully-closed lips).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .utils import ensure_dir

DOF = 10


# ---------------------------------------------------------------- model

class _PosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x: (B, T, D)
        return x + self.pe[:, : x.size(1)]


class FAT(nn.Module):
    def __init__(self, latent_dim: int = 16, dof: int = DOF,
                 d_model: int = 64, nhead: int = 4,
                 num_enc_layers: int = 2, num_dec_layers: int = 2,
                 dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dof = dof
        self.enc_in = nn.Linear(dof, d_model)
        self.dec_in = nn.Linear(latent_dim, d_model)
        self.pe_enc = _PosEnc(d_model)
        self.pe_dec = _PosEnc(d_model)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=num_enc_layers,
            num_decoder_layers=num_dec_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
            activation="gelu",
        )
        self.head = nn.Linear(d_model, dof)

    def forward(self, past_cmds: torch.Tensor, future_lats: torch.Tensor) -> torch.Tensor:
        # past_cmds: (B, K, dof), future_lats: (B, H, latent_dim)
        src = self.pe_enc(self.enc_in(past_cmds))
        tgt = self.pe_dec(self.dec_in(future_lats))
        out = self.transformer(src, tgt)
        return self.head(out).sigmoid()  # commands are bounded [0,1]


# ---------------------------------------------------------------- dataset

@dataclass
class Sequence:
    cmds: np.ndarray       # (T, dof)
    lats: np.ndarray       # (T, latent_dim)


class FATDataset(Dataset):
    def __init__(self, sequences: list[Sequence], past: int, future: int):
        self.samples = []
        self.past = past
        self.future = future
        for s in sequences:
            T = len(s.cmds)
            for t in range(past, T - future + 1):
                self.samples.append((s, t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s, t = self.samples[idx]
        past_c = s.cmds[t - self.past : t]
        fut_l = s.lats[t : t + self.future]
        fut_c = s.cmds[t : t + self.future]
        return (
            torch.from_numpy(past_c.astype(np.float32)),
            torch.from_numpy(fut_l.astype(np.float32)),
            torch.from_numpy(fut_c.astype(np.float32)),
        )


# ---------------------------------------------------------------- losses

def closure_loss(pred: torch.Tensor, target: torch.Tensor,
                 actuators: list[int], threshold: float = 0.75) -> torch.Tensor:
    """Penalise predictions that are LESS closed than required.

    For each closure actuator i, if target[i] >= threshold (frame demands
    closure), the pred[i] should be at least target[i]. We penalise any
    shortfall (target - pred clipped at 0).
    """
    if not actuators:
        return torch.tensor(0.0, device=pred.device)
    p = pred[..., actuators]   # (..., k)
    t = target[..., actuators]
    closure_mask = (t > threshold).float()
    shortfall = torch.relu(t - p) * closure_mask
    if closure_mask.sum() < 1:
        return torch.tensor(0.0, device=pred.device)
    return shortfall.sum() / (closure_mask.sum() + 1e-6)


# ---------------------------------------------------------------- training

def train_fat(
    sequences: list[Sequence], latent_dim: int, dof: int, *,
    d_model: int, nhead: int, num_enc_layers: int, num_dec_layers: int,
    dim_feedforward: int, dropout: float,
    past: int, future: int, batch_size: int, lr: float, epochs: int,
    closure_actuators: list[int], closure_weight: float,
    device: torch.device,
):
    # augment: reverse every sequence
    augmented = []
    for s in sequences:
        augmented.append(s)
        augmented.append(Sequence(cmds=s.cmds[::-1].copy(),
                                  lats=s.lats[::-1].copy()))
    ds = FATDataset(augmented, past=past, future=future)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
    model = FAT(latent_dim=latent_dim, dof=dof, d_model=d_model, nhead=nhead,
                num_enc_layers=num_enc_layers, num_dec_layers=num_dec_layers,
                dim_feedforward=dim_feedforward, dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for ep in range(epochs):
        model.train()
        ep_total, ep_mae, ep_clo = [], [], []
        for past_c, fut_l, fut_c in dl:
            past_c = past_c.to(device); fut_l = fut_l.to(device); fut_c = fut_c.to(device)
            pred = model(past_c, fut_l)
            mae = nn.functional.l1_loss(pred, fut_c)
            clo = closure_loss(pred, fut_c, closure_actuators)
            loss = mae + closure_weight * clo
            opt.zero_grad(); loss.backward(); opt.step()
            ep_total.append(loss.item()); ep_mae.append(mae.item()); ep_clo.append(clo.item())
        losses.append({"epoch": ep + 1, "loss": float(np.mean(ep_total)),
                       "mae": float(np.mean(ep_mae)),
                       "closure": float(np.mean(ep_clo))})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  [fat] epoch {ep + 1:3d}/{epochs}  "
                  f"loss={losses[-1]['loss']:.4f}  mae={losses[-1]['mae']:.4f}  "
                  f"closure={losses[-1]['closure']:.4f}")
    return model, losses


def predict_sequence(model: FAT, latents: np.ndarray, past: int, future: int,
                     init_cmd: np.ndarray | None, device: torch.device) -> np.ndarray:
    """Roll out the FAT autoregressively over a full latent sequence.

    `latents` : (T, latent_dim)
    Returns   : (T, dof) predicted commands.
    """
    T, ld = latents.shape
    if init_cmd is None:
        init_cmd = np.full((DOF,), 0.5, dtype=np.float32)
    history = [init_cmd.astype(np.float32) for _ in range(past)]
    out_cmds = np.zeros((T, DOF), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        t = 0
        while t < T:
            future_now = min(future, T - t)
            past_c = np.stack(history[-past:], axis=0)  # (past, dof)
            # pad future to model.future
            fut_l_arr = latents[t : t + future_now]
            if future_now < future:
                pad = np.repeat(fut_l_arr[-1:], future - future_now, axis=0)
                fut_l_arr = np.concatenate([fut_l_arr, pad], axis=0)
            past_t = torch.from_numpy(past_c).unsqueeze(0).to(device)
            fut_t = torch.from_numpy(fut_l_arr).unsqueeze(0).to(device)
            pred = model(past_t, fut_t)[0].cpu().numpy()  # (future, dof)
            for k in range(future_now):
                out_cmds[t + k] = pred[k]
                history.append(pred[k])
            t += future_now
    return out_cmds


def save_checkpoint(model: FAT, path: Path, meta: dict) -> None:
    ensure_dir(path.parent)
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[FAT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = FAT(latent_dim=ckpt["latent_dim"], dof=ckpt["dof"],
            d_model=ckpt["d_model"], nhead=ckpt["nhead"],
            num_enc_layers=ckpt["num_enc_layers"],
            num_dec_layers=ckpt["num_dec_layers"],
            dim_feedforward=ckpt["dim_feedforward"],
            dropout=ckpt.get("dropout", 0.1)).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt
