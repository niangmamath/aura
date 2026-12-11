"""Évaluation.

Trois modes distincts (cahier §7 étape E) :
1. One-step teacher forcing : MSE/MAE sur le loader entier.
2. Prévision autonome multi-horizon : réinjection des prédictions comme entrées.
3. Tâche de mémoire par délai : erreur en fonction du délai cible — H3.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .models import Persistence


@torch.no_grad()
def one_step_metrics(model: nn.Module, loader: DataLoader, device: str) -> dict:
    model.eval()
    total_sq = 0.0
    total_abs = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        diff = pred - yb
        total_sq += (diff ** 2).sum().item()
        total_abs += diff.abs().sum().item()
        n += yb.numel()
    mse = total_sq / max(n, 1)
    mae = total_abs / max(n, 1)
    return {"mse": mse, "mae": mae, "rmse": mse ** 0.5, "n": n}


@torch.no_grad()
def autonomous_forecast(
    model: nn.Module,
    primer: torch.Tensor,  # [B, T_prime, 1] — contexte observé
    horizon: int,
    device: str,
) -> torch.Tensor:
    """Prévision récursive : on amorce avec `primer`, puis on ré-injecte les prédictions.

    Compatible avec AURA, RNN, GRU, ESN, MLPWindow. Persistence est traitée à part.
    Renvoie un tenseur [B, horizon, 1].
    """
    model.eval()
    primer = primer.to(device)
    b, t_prime, d = primer.shape

    if isinstance(model, Persistence):
        last = primer[:, -1:, :]
        return last.expand(b, horizon, d).clone()

    # On alimente le modèle avec la fenêtre observée puis on glisse.
    window = primer.clone()
    outputs = []
    for _ in range(horizon):
        pred_seq = model(window)        # [B, T_prime, D]
        next_val = pred_seq[:, -1:, :]  # dernier pas prédit
        outputs.append(next_val)
        window = torch.cat([window[:, 1:, :], next_val], dim=1)
    return torch.cat(outputs, dim=1)


@torch.no_grad()
def multi_horizon_curve(
    model: nn.Module,
    series: np.ndarray,       # série de test normalisée (1-D)
    window: int,
    horizon: int,
    device: str,
    n_starts: int = 64,
    rng: np.random.Generator | None = None,
) -> dict:
    """Pour `n_starts` points de départ tirés dans la série, mesure l'erreur
    de prévision autonome à chaque horizon h=1..H. Retourne la courbe moyenne."""
    rng = rng or np.random.default_rng(0)
    series = np.asarray(series, dtype=np.float32)
    assert len(series) >= window + horizon, "série trop courte pour l'évaluation autonome"
    max_start = len(series) - window - horizon
    starts = rng.integers(0, max_start + 1, size=n_starts)

    primers = np.stack([series[s : s + window] for s in starts])            # [B, W]
    targets = np.stack([series[s + window : s + window + horizon] for s in starts])  # [B, H]
    primer_t = torch.from_numpy(primers).unsqueeze(-1)
    target_t = torch.from_numpy(targets).unsqueeze(-1)

    forecast = autonomous_forecast(model, primer_t, horizon, device).cpu()
    sq = (forecast - target_t) ** 2
    per_horizon_mse = sq.mean(dim=(0, 2)).numpy()  # [H]
    return {
        "per_horizon_mse": per_horizon_mse,
        "per_horizon_rmse": np.sqrt(per_horizon_mse),
        "horizon": np.arange(1, horizon + 1),
        "n_starts": n_starts,
    }


# ----------------------------------------------------------------------
# Tâche de mémoire par délai (H3) — "delayed recall"
# ----------------------------------------------------------------------

def make_delayed_recall_task(
    n_samples: int = 2000,
    window: int = 64,
    delay: int = 20,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x[t] ~ U(-1,1) i.i.d. Cible y[t] = x[t - delay] (zéro avant que le délai soit atteint).
    L'erreur en fonction de `delay` mesure la mémoire effective du modèle."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n_samples, window)).astype(np.float32)
    y = np.zeros_like(x)
    if delay < window:
        y[:, delay:] = x[:, : window - delay]
    X = torch.from_numpy(x).unsqueeze(-1)
    Y = torch.from_numpy(y).unsqueeze(-1)
    return X, Y
