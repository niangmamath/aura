"""Phase 10b - ETTh1 Oil Temperature (benchmark forecasting standard, Zhou 2021).

17420 points horaires, 2 ans. Series reelle, non-stationnaire, saisonnalite + trend lent.
W_rec LIBRE (comme Phase 8b/9). Compare AURAv2{fixed, hybrid, entropy} vs GRU vs RNN.
3 seeds (n=3 pour commencer, extensible).

Window=96 (4 jours horaires). Horizon autonome 96 (4 jours).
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


BASE = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=96,
              task="etth1", v2_spectral_scale=0.9, window=96)
SEEDS = (1, 2, 3)
OUT = pathlib.Path("results/phase10b")
OUT.mkdir(parents=True, exist_ok=True)


def run_one(model_name, controller, seed):
    t0 = time.time()
    cfg = replace(BASE, controller=controller)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model(model_name, cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=32, rng=np.random.default_rng(seed))
    lam = float("nan")
    if model_name == "aura_v2":
        sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
        lam = float(lyapunov_v2(model, sample, device=cfg.device))
    return {"model": model_name, "controller": controller, "seed": seed,
            "n_params": n_params, "best_val": hist.best_val,
            "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
            "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
            "auto_rmse_h100": float(curve["per_horizon_rmse"][min(95, len(curve["per_horizon_rmse"])-1)]),
            "lambda_max": lam, "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time(); rows = []
    variants = [("aura_v2", "fixed"), ("aura_v2", "hybrid"), ("aura_v2", "entropy"),
                ("gru", "fixed"), ("rnn", "fixed")]
    for mn, ctrl in variants:
        for seed in SEEDS:
            r = run_one(mn, ctrl, seed)
            print(f"  {mn:>8s}/{ctrl:>7s} s{seed} | mse={r['test_mse']:.3e} "
                  f"| h10={r['auto_rmse_h10']:.3f} | h50={r['auto_rmse_h50']:.3f} "
                  f"| h100={r['auto_rmse_h100']:.3f} | lambda={r['lambda_max']} | {r['wall_s']}s")
            rows.append(r)
    save(rows, "phase10b_raw")
    agg = []
    for mn, ctrl in variants:
        sub = [r for r in rows if r['model'] == mn and r['controller'] == ctrl]
        row = {"model": mn, "controller": ctrl, "n_seeds": len(sub), "n_params": sub[0]['n_params']}
        for f in ("test_mse", "auto_rmse_h10", "auto_rmse_h50", "auto_rmse_h100"):
            arr = np.array([r[f] for r in sub])
            row[f"{f}_mean"] = float(arr.mean())
            row[f"{f}_std"] = float(arr.std(ddof=1))
        agg.append(row)
    save(agg, "phase10b_agg")
    BASE.save(OUT / "config_base.json")
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
