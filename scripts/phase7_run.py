"""Phase 7 — Deep dive sur R3 : W recurrent gele + sweep controleur x spectral.

Design : regime_switch, AURAv2, W_rec gele a son init (orthogonal + rescale vers rho cible).
Croisement :
  controleurs    : fixed, novelty, hybrid, entropy
  spectral_scale : 0.9, 1.1, 1.3, 1.5
  seeds          : 1, 2, 3
Total : 4 x 4 x 3 = 48 runs. Budget estime ~2h30 CPU.

Objectif : isoler la contribution du controleur quand BPTT ne peut pas compenser via W.
Si un controleur bat 'fixed' uniformement, c'est la premiere preuve propre que
l'adaptation de gain apporte quelque chose de mesurable.
"""
from __future__ import annotations

import sys, pathlib, time, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace

import numpy as np
import torch

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model
from src.training import train_model


BASE = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=100,
              task="regime_switch")
SEEDS = (1, 2, 3)
CONTROLLERS = ("fixed", "novelty", "hybrid", "entropy")
RHOS = (0.9, 1.1, 1.3, 1.5)
OUT = pathlib.Path("results/phase7")
OUT.mkdir(parents=True, exist_ok=True)


def run_one(controller: str, rho: float, seed: int) -> dict:
    t0 = time.time()
    cfg = replace(BASE, controller=controller, v2_spectral_scale=rho)
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed)
    model = build_model("aura_v2", cfg)
    # freeze W_rec (coeur de R3)
    model.recurrent_projection.weight.requires_grad = False
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model, hist = train_model(model, tr, va, cfg, verbose=False)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(
        model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
        n_starts=32, rng=np.random.default_rng(seed),
    )
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = lyapunov_v2(model, sample, device=cfg.device)
    return {
        "controller": controller,
        "rho": rho,
        "seed": seed,
        "n_params": n_params,
        "best_val": hist.best_val,
        "test_mse": one_step["mse"],
        "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
        "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
        "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
        "lambda_max": float(lam),
        "wall_s": round(time.time() - t0, 1),
    }


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows, key_fields):
    groups = {}
    for r in rows:
        k = tuple(r[f] for f in key_fields)
        groups.setdefault(k, []).append(r)
    out = []
    for k, subset in groups.items():
        agg = {f: v for f, v in zip(key_fields, k)}
        for field in subset[0]:
            if field in key_fields:
                continue
            vals = [r[field] for r in subset]
            if not vals or not isinstance(vals[0], (int, float)):
                continue
            arr = np.array(vals, dtype=np.float64)
            agg[f"{field}_mean"] = float(arr.mean())
            agg[f"{field}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        agg["n_seeds"] = len(subset)
        out.append(agg)
    return out


def main():
    print(f"device={BASE.device} | seeds={SEEDS} | controllers={CONTROLLERS} | rhos={RHOS}")
    t_start = time.time()
    rows = []
    for ctrl in CONTROLLERS:
        for rho in RHOS:
            for seed in SEEDS:
                r = run_one(ctrl, rho, seed)
                print(f"  {ctrl:>8s} rho={rho:.1f} s{seed} | mse={r['test_mse']:.3e} "
                      f"| h50={r['auto_rmse_h50']:.3f} | h100={r['auto_rmse_h100']:.3f} "
                      f"| lambda={r['lambda_max']:+.4f} | {r['wall_s']}s")
                rows.append(r)
    save(rows, "phase7_raw")
    save(aggregate(rows, ("controller", "rho")), "phase7_agg")
    BASE.save(OUT / "config_base.json")
    print(f"\nTOTAL : {time.time() - t_start:.0f}s. Resultats : {OUT}/")


if __name__ == "__main__":
    main()
