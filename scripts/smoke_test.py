"""Smoke test : vérifie que tout importe et qu'un micro-run complet s'exécute."""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace
import numpy as np
import torch

from src.config import Config
from src.seeding import set_seed, pick_device
from src.data import get_series, chronological_split, make_loaders
from src.models import build_model, count_parameters
from src.training import train_model
from src.evaluation import one_step_metrics, multi_horizon_curve
from src.dynamics import state_statistics, lyapunov_two_trajectory


def main():
    cfg = Config(
        device=pick_device(),
        epochs=2,
        n_points=2000,
        burn_in=200,
        window=32,
        batch_size=64,
        autonomous_horizon=30,
        patience=3,
    )
    print("device =", cfg.device)

    series = get_series(cfg)
    assert series.ndim == 1 and len(series) == cfg.n_points, (series.shape,)
    splits = chronological_split(series, cfg)
    assert len(splits.train) + len(splits.val) + len(splits.test) == cfg.n_points
    tr, va, te = make_loaders(splits, cfg)
    print("loaders OK :", len(tr), len(va), len(te), "batches")

    for name in ("persistence", "mlp", "rnn", "gru", "esn", "aura"):
        set_seed(cfg.seed)
        model = build_model(name, cfg)
        params = count_parameters(model)
        model, hist = train_model(model, tr, va, cfg, name=name, verbose=False)
        test = one_step_metrics(model, te, cfg.device)
        print(f"{name:>11s} | params={params:>6d} | best_val={hist.best_val:.4e} | test_mse={test['mse']:.4e}")

    # Diagnostics dynamiques sur AURA
    set_seed(cfg.seed)
    aura = build_model("aura", cfg)
    aura, _ = train_model(aura, tr, va, cfg, name="aura", verbose=False)
    sample = torch.from_numpy(splits.test[: cfg.window * 2]).unsqueeze(0).unsqueeze(-1)
    stats = state_statistics(aura, sample, cfg.device)
    print("state stats:", {k: round(v, 4) for k, v in stats.items()})
    lam = lyapunov_two_trajectory(aura, sample, epsilon=1e-6, renorm_every=10, device=cfg.device)
    print(f"lambda_max (par pas) ~ {lam:+.4f}")

    # Autonomous forecast
    curve = multi_horizon_curve(aura, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=8, rng=np.random.default_rng(0))
    print("autonomous rmse h=1..H:", np.round(curve["per_horizon_rmse"][:5], 4),
          "...", round(curve["per_horizon_rmse"][-1], 4))

    print("\nSMOKE TEST OK")


if __name__ == "__main__":
    main()
