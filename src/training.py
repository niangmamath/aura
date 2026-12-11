"""Boucle d'entraînement standard avec :
- seed reset AVANT instanciation du modèle (R2),
- gradient clipping,
- MSE agrégée sur le DataLoader ENTIER (B3),
- early stopping sur val,
- sauvegarde optionnelle des meilleurs poids.

Persistence est non entraînable : on la court-circuite proprement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import Config
from .models import Persistence, AURAv2


def _jacobian_log_norm(model: nn.Module) -> torch.Tensor | None:
    """Pour Gradient Flossing : log de la norme operateur de g*W (en espérance).

    AURAv2.h_t = tanh(gain * W * h + U*x [+ V*m]).
    Approx linéaire locale : jacobian ≈ diag(1-tanh^2) * gain * W.
    On régularise log(||gain * W||_2) vers 0 (bord du chaos).
    Si un slow-memory est présent, on y ajoute log(||V||_2) pondéré par beta pour
    saisir la contribution de la mémoire lente.
    Renvoie None pour les modèles non concernés.
    """
    if not isinstance(model, AURAv2):
        return None
    W = model.recurrent_projection.weight
    # power iteration différentiable pour approx ||W||_2
    with torch.no_grad():
        v = torch.randn(W.shape[1], device=W.device)
        for _ in range(10):
            v = W.T @ (W @ v)
            v = v / (v.norm() + 1e-12)
    sigma = (W @ v).norm()
    log_sigma_W = torch.log(sigma + 1e-12)
    # gain moyen approché par initial_gain (le gain est détaché donc pas gradient)
    log_g = torch.log(torch.tensor(model.initial_gain, device=W.device) + 1e-12)
    return log_sigma_W + log_g


@dataclass
class History:
    train: list[float] = field(default_factory=list)
    val: list[float] = field(default_factory=list)
    best_val: float = float("inf")
    best_epoch: int = -1


def _full_loader_mse(model: nn.Module, loader: DataLoader, device: str) -> float:
    """MSE pondérée par taille de batch sur TOUT le loader (corrige B3)."""
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total_sq = 0.0
    total_n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            total_sq += loss_fn(pred, yb).item()
            total_n += yb.numel()
    return total_sq / max(total_n, 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    name: str = "",
    verbose: bool = True,
    floss_weight: float = 0.0,
) -> tuple[nn.Module, History]:
    """Entraîne le modèle. Retourne (modèle avec meilleurs poids, historique)."""
    device = cfg.device
    model = model.to(device)

    # Persistence est non-apprenante : on renvoie directement ses scores
    if isinstance(model, Persistence):
        hist = History()
        val = _full_loader_mse(model, val_loader, device)
        tr = _full_loader_mse(model, train_loader, device)
        hist.train = [tr]
        hist.val = [val]
        hist.best_val = val
        hist.best_epoch = 0
        if verbose:
            print(f"{name:>12s} | persistence | train={tr:.6f} | val={val:.6f}")
        return model, hist

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()
    probabilistic = isinstance(model, AURAv2) and getattr(model, "probabilistic", False)

    history = History()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    epochs_since_improvement = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if probabilistic:
                pred, log_sigma = model(xb, return_log_sigma=True)
                # NLL gaussienne (dim scalaire par pas) : 0.5*(log 2pi + 2*log_sigma + (y-mu)^2/sigma^2)
                inv_var = torch.exp(-2.0 * log_sigma)
                loss = (log_sigma + 0.5 * (yb - pred) ** 2 * inv_var).mean()
            else:
                pred = model(xb)
                loss = loss_fn(pred, yb)
            if floss_weight > 0.0:
                reg = _jacobian_log_norm(model)
                if reg is not None:
                    loss = loss + floss_weight * (reg - cfg.floss_target) ** 2
            loss.backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            losses.append(loss.item())
        train_mean = float(np.mean(losses))
        val_mean = _full_loader_mse(model, val_loader, device)
        history.train.append(train_mean)
        history.val.append(val_mean)

        if val_mean < history.best_val - 1e-8:
            history.best_val = val_mean
            history.best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if verbose:
            print(
                f"{name:>12s} | ép {epoch:02d}/{cfg.epochs} "
                f"| train={train_mean:.6f} | val={val_mean:.6f} "
                f"| best={history.best_val:.6f} (ép {history.best_epoch})"
            )

        if epochs_since_improvement >= cfg.patience:
            if verbose:
                print(f"{name:>12s} | early stop à l'époque {epoch} (patience={cfg.patience})")
            break

    model.load_state_dict(best_state)
    return model, history
