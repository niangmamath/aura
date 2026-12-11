"""Phase 12 - W entrainable, rho_init=1.3, n=20 seeds, fixed vs entropy.

Confirmation statistique de l'effet entropy > fixed quand W est libre (Phase 11
donnait d=1.11 a n=3, p=0.087 - sous-power).
Budget : 40 runs x ~170s = ~1h55.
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
              task="regime_switch", v2_spectral_scale=1.3)
SEEDS = tuple(range(1, 21))
CONTROLLERS = ("fixed", "entropy")
OUT = pathlib.Path("results/phase12")
OUT.mkdir(parents=True, exist_ok=True)


def run_one(controller, seed):
    t0 = time.time()
    cfg = replace(BASE, controller=controller)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    assert model.recurrent_projection.weight.requires_grad is True
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = lyapunov_v2(model, sample, device=cfg.device)
    with torch.no_grad():
        W = model.recurrent_projection.weight.data
        v = torch.randn(W.shape[0], device=W.device)
        for _ in range(60):
            v = W @ v; v = v / (v.norm() + 1e-12)
        rho_final = float((W @ v).norm() / (v.norm() + 1e-12))
    return {"controller": controller, "seed": seed, "best_val": hist.best_val,
            "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
            "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": float(lam), "rho_final": rho_final,
            "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def welch(a, b):
    from math import sqrt, erf
    a, b = np.array(a), np.array(b)
    mdiff = a.mean() - b.mean()
    se = sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    t = mdiff / se
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1))/2)
    d = mdiff / sp
    df = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2 / \
         ((a.var(ddof=1)/len(a))**2/(len(a)-1) + (b.var(ddof=1)/len(b))**2/(len(b)-1))
    p = 0.5 * (1 - erf(abs(t) / sqrt(2)))
    return mdiff, t, d, df, p


def main():
    t0 = time.time(); rows = []
    for ctrl in CONTROLLERS:
        for seed in SEEDS:
            r = run_one(ctrl, seed)
            print(f"  {ctrl:>8s} s{seed:>2d} | mse={r['test_mse']:.3e} | h100={r['auto_rmse_h100']:.3f} "
                  f"| rho_f={r['rho_final']:.2f} | lambda={r['lambda_max']:+.4f} | {r['wall_s']}s",
                  flush=True)
            rows.append(r)
    save(rows, "phase12_raw")

    agg = []
    for ctrl in CONTROLLERS:
        sub = [r for r in rows if r['controller'] == ctrl]
        row = {"controller": ctrl, "n_seeds": len(sub)}
        for f in ("test_mse", "auto_rmse_h100", "lambda_max", "rho_final"):
            arr = np.array([r[f] for r in sub])
            row[f"{f}_mean"] = float(arr.mean())
            row[f"{f}_std"] = float(arr.std(ddof=1))
        agg.append(row)
    save(agg, "phase12_agg")

    a = [r['auto_rmse_h100'] for r in rows if r['controller'] == 'fixed']
    b = [r['auto_rmse_h100'] for r in rows if r['controller'] == 'entropy']
    md, t, d, df, p = welch(a, b)
    print(f"\n=== Welch (unilateral, fixed - entropy) sur h100, rho_init=1.3, W entrainable ===")
    print(f"  n=20 | Delta={md:+.3f} | t={t:+.2f} | Cohen d={d:+.2f} | df~{df:.1f} | p~{p:.4f}")

    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
