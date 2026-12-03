"""PyTorch Residual MLP (RustResNet) with MPS/CUDA support and pure-NumPy inference export.

Training runs on MPS/CUDA/CPU using AdamW + OneCycleLR + Huber/L1 loss and Gaussian
input-noise augmentation. Exported NumPy weights allow fast, thread-safe, zero-OpenMP-conflict
inference in FastAPI alongside GBDTs.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler

from src.nn_infer import _apply_scaler, predict_resnet_numpy


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class RustResNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 192,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _fit_scaler(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaler = RobustScaler()
    scaler.fit(X)
    center = scaler.center_.astype(np.float32)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    X_s = np.clip((X - center) / scale, -15.0, 15.0).astype(np.float32)
    return X_s, center, scale


def export_resnet_numpy(
    model: RustResNet,
    center: np.ndarray,
    scale: np.ndarray,
) -> Dict[str, object]:
    """Export trained PyTorch RustResNet + scaler parameters to pure NumPy arrays."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    return {
        "center": center,
        "scale": scale,
        "n_blocks": len(model.blocks),
        "state_dict": sd,
    }


def train_resnet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    hidden_dim: int = 192,
    n_blocks: int = 2,
    dropout: float = 0.1,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    epochs: int = 22,
    batch_size: int = 8192,
    noise_std: float = 0.015,
    huber_beta: float = 1.5,
    seed: int = 42,
) -> Tuple[Dict[str, object], float, int]:
    """Train RustResNet on GPU/CPU and return (exported_numpy_dict, best_val_mae, best_epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    X_tr_s, center, scale = _fit_scaler(X_tr.astype(np.float32, copy=False))
    X_tr_t = torch.from_numpy(X_tr_s).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32, copy=False)).to(device)

    has_val = X_va is not None and y_va is not None
    if has_val:
        X_va_s = _apply_scaler(X_va.astype(np.float32, copy=False), center, scale)
        X_va_t = torch.from_numpy(X_va_s).to(device)

    n = len(X_tr_t)
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    model = RustResNet(X_tr_s.shape[1], hidden_dim=hidden_dim, n_blocks=n_blocks, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch)
    loss_fn = nn.SmoothL1Loss(beta=huber_beta)

    best_mae = float("inf")
    best_epoch = epochs
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            bx = X_tr_t[idx]
            by = y_tr_t[idx]
            if noise_std > 0:
                bx = bx + noise_std * torch.randn_like(bx)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
            sched.step()

        if has_val:
            model.eval()
            with torch.no_grad():
                preds = [model(X_va_t[i : i + 32768]).cpu().numpy() for i in range(0, len(X_va_t), 32768)]
                p_va = np.clip(np.concatenate(preds), 0.0, 100.0)
                mae = float(np.abs(p_va - y_va).mean())
                if mae < best_mae:
                    best_mae = mae
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if has_val and best_state is not None:
        model.load_state_dict(best_state)

    exported = export_resnet_numpy(model, center, scale)
    return exported, best_mae, best_epoch
