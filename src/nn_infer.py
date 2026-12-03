"""Pure-NumPy inference for exported RustResNet models (zero PyTorch import needed at serving time)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def _apply_scaler(X: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip((X - center) / scale, -15.0, 15.0).astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return x * (1.0 / (1.0 + np.exp(-x_clip)))


def _layernorm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def predict_resnet_numpy(exported: Dict[str, object], X: np.ndarray) -> np.ndarray:
    """Pure NumPy forward pass matching RustResNet.eval() identically."""
    sd = exported["state_dict"]
    center = exported["center"]
    scale = exported["scale"]
    n_blocks = int(exported["n_blocks"])

    h = _apply_scaler(X.astype(np.float32, copy=False), center, scale)
    h = h @ sd["stem.0.weight"].T + sd["stem.0.bias"]
    h = _layernorm_np(h, sd["stem.1.weight"], sd["stem.1.bias"])
    h = _silu_np(h)

    for i in range(n_blocks):
        p = f"blocks.{i}.block"
        r = _layernorm_np(h, sd[f"{p}.0.weight"], sd[f"{p}.0.bias"])
        r = _silu_np(r)
        r = r @ sd[f"{p}.3.weight"].T + sd[f"{p}.3.bias"]
        r = _layernorm_np(r, sd[f"{p}.4.weight"], sd[f"{p}.4.bias"])
        r = _silu_np(r)
        r = r @ sd[f"{p}.7.weight"].T + sd[f"{p}.7.bias"]
        h = h + r

    h = _layernorm_np(h, sd["head.0.weight"], sd["head.0.bias"])
    h = _silu_np(h)
    out = (h @ sd["head.2.weight"].T + sd["head.2.bias"]).squeeze(-1)
    return np.clip(out, 0.0, 100.0).astype(np.float32)
