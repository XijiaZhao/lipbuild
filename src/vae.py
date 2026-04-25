"""Phase 3 — Variational Autoencoder for the shared latent space.

Two-stage protocol from the paper:
    Stage A (RealVAE) trains on babbled images only.
    Stage B (HybridVAE) starts from RealVAE weights and continues on
            babbled + synth images, with a regulariser that pulls the
            hybrid encoder towards the (frozen) real encoder on the real
            subset — preventing the latent space from drifting and
            ensuring real / synth share one geometry.

Backbone is a small CNN-VAE on 64×64 grayscale, latent dim = 16.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .utils import ensure_dir


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, down: bool):
        super().__init__()
        if down:
            self.net = nn.Sequential(
                nn.Conv2d(c_in, c_out, 4, 2, 1),
                nn.GroupNorm(8, c_out),
                nn.GELU(),
            )
        else:
            self.net = nn.Sequential(
                nn.ConvTranspose2d(c_in, c_out, 4, 2, 1),
                nn.GroupNorm(8, c_out),
                nn.GELU(),
            )

    def forward(self, x):  # noqa
        return self.net(x)


class VAE(nn.Module):
    def __init__(self, image_size: int = 64, channels: int = 1,
                 latent_dim: int = 16, base_ch: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.channels = channels

        # encoder: 64 -> 32 -> 16 -> 8 -> 4
        self.enc = nn.Sequential(
            _ConvBlock(channels, base_ch, True),       # 32
            _ConvBlock(base_ch, base_ch * 2, True),    # 16
            _ConvBlock(base_ch * 2, base_ch * 4, True),  # 8
            _ConvBlock(base_ch * 4, base_ch * 8, True),  # 4
        )
        feat_dim = base_ch * 8 * 4 * 4
        self.fc_mu = nn.Linear(feat_dim, latent_dim)
        self.fc_logvar = nn.Linear(feat_dim, latent_dim)

        # decoder: 4 -> 8 -> 16 -> 32 -> 64
        self.fc_dec = nn.Linear(latent_dim, feat_dim)
        self.dec = nn.Sequential(
            _ConvBlock(base_ch * 8, base_ch * 4, False),  # 8
            _ConvBlock(base_ch * 4, base_ch * 2, False),  # 16
            _ConvBlock(base_ch * 2, base_ch, False),      # 32
            nn.ConvTranspose2d(base_ch, channels, 4, 2, 1),  # 64
            nn.Sigmoid(),
        )
        self._base_ch = base_ch

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = self.fc_dec(z)
        h = h.view(-1, self._base_ch * 8, 4, 4)
        return self.dec(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z


class ImageDataset(Dataset):
    def __init__(self, images: np.ndarray, source: int = 0):
        # images uint8 (N, H, W)
        self.images = images
        self.source = source

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.images[idx].astype(np.float32) / 255.0)[None, ...]
        return x, self.source


@dataclass
class VAETrainResult:
    losses: list[float]
    val_mse: float


def vae_loss(x, x_hat, mu, logvar, beta_kl: float):
    rec = nn.functional.mse_loss(x_hat, x, reduction="mean")
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return rec + beta_kl * kld, rec.item(), kld.item()


def train_real_vae(model: VAE, real_imgs: np.ndarray, epochs: int,
                    batch_size: int, lr: float, beta_kl: float,
                    device: torch.device) -> VAETrainResult:
    ds = ImageDataset(real_imgs, source=0)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    model.train()
    for ep in range(epochs):
        ep_losses = []
        for x, _ in dl:
            x = x.to(device)
            x_hat, mu, lv, _ = model(x)
            loss, rec, kld = vae_loss(x, x_hat, mu, lv, beta_kl)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_losses.append(loss.item())
        losses.append(float(np.mean(ep_losses)))
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  [real-vae] epoch {ep + 1:3d}/{epochs}  loss={losses[-1]:.5f}")
    # validation reconstruction MSE
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(real_imgs[:64].astype(np.float32) / 255.0)[:, None].to(device)
        x_hat, _, _, _ = model(x)
        val_mse = float(nn.functional.mse_loss(x_hat, x).item())
    return VAETrainResult(losses=losses, val_mse=val_mse)


def train_hybrid_vae(model: VAE, real_imgs: np.ndarray, synth_imgs: np.ndarray,
                      real_encoder_frozen: VAE, epochs: int, batch_size: int,
                      lr: float, beta_kl: float, distance_weight: float,
                      device: torch.device) -> VAETrainResult:
    ds_real = ImageDataset(real_imgs, source=0)
    ds_synth = ImageDataset(synth_imgs, source=1)
    # Mix: cycle through synth alongside real
    real_dl = DataLoader(ds_real, batch_size=batch_size, shuffle=True, num_workers=0)
    synth_dl = DataLoader(ds_synth, batch_size=batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    real_encoder_frozen.eval()
    for p in real_encoder_frozen.parameters():
        p.requires_grad_(False)
    model.train()
    for ep in range(epochs):
        synth_iter = iter(synth_dl)
        ep_losses = []
        for x_real, _ in real_dl:
            x_real = x_real.to(device)
            try:
                x_synth, _ = next(synth_iter)
            except StopIteration:
                synth_iter = iter(synth_dl)
                x_synth, _ = next(synth_iter)
            x_synth = x_synth.to(device)

            x_all = torch.cat([x_real, x_synth], dim=0)
            x_hat, mu, lv, _ = model(x_all)
            loss, _, _ = vae_loss(x_all, x_hat, mu, lv, beta_kl)

            # alignment: hybrid mu(real) ≈ frozen real mu(real)
            with torch.no_grad():
                mu_ref, _ = real_encoder_frozen.encode(x_real)
            mu_h_real, _ = model.encode(x_real)
            align = nn.functional.mse_loss(mu_h_real, mu_ref)
            total = loss + distance_weight * align

            opt.zero_grad(); total.backward(); opt.step()
            ep_losses.append(total.item())
        losses.append(float(np.mean(ep_losses)))
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  [hybrid-vae] epoch {ep + 1:3d}/{epochs}  loss={losses[-1]:.5f}")
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(synth_imgs[:64].astype(np.float32) / 255.0)[:, None].to(device)
        x_hat, _, _, _ = model(x)
        val_mse = float(nn.functional.mse_loss(x_hat, x).item())
    return VAETrainResult(losses=losses, val_mse=val_mse)


def encode_all(model: VAE, images: np.ndarray, device: torch.device,
               batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.from_numpy(images[i : i + batch].astype(np.float32) / 255.0)[:, None].to(device)
            mu, _ = model.encode(x)
            out.append(mu.cpu().numpy())
    return np.concatenate(out, axis=0)


def reconstruct(model: VAE, images: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(images.astype(np.float32) / 255.0)[:, None].to(device)
        x_hat, _, _, _ = model(x)
        return (x_hat.squeeze(1).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def save_checkpoint(model: VAE, path: Path) -> None:
    ensure_dir(path.parent)
    torch.save({"state_dict": model.state_dict(),
                "image_size": model.image_size,
                "channels": model.channels,
                "latent_dim": model.latent_dim,
                "_base_ch": model._base_ch}, path)


def load_checkpoint(path: Path, device: torch.device) -> VAE:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = VAE(image_size=ckpt["image_size"], channels=ckpt["channels"],
            latent_dim=ckpt["latent_dim"], base_ch=ckpt["_base_ch"]).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m
