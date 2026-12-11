"""Phase 8a — Validation du sweet spot Phase 7 a n=10.

3 controleurs (fixed, hybrid, entropy) a rho=0.9, W_rec gele, regime_switch, 10 seeds.
Total : 30 runs. Teste si le gap hybrid/entropy vs fixed tient a n=10.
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
              task="regime_switch", v2_spectral_scale=0.9)
SEEDS = tuple(range(1, 11))
CONTROLLERS = ("fixed", "hybrid", "entropy")
OUT = pathlib.Path("results/phase8a")
OUT.mkdir(parents=True, exist_ok=True)


def run_one(controller, seed):
    t0 = time.time()
    cfg = replace(BASE, controller=controller)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model.recurrent_projection.weight.requires_grad = False
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = lyapunov_v2(model, sample, device=cfg.device)
    return {"controller": controller, "seed": seed, "best_val": hist.best_val,
            "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
            "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": float(lam), "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    print(f"device={BASE.device} | seeds={SEEDS} | controllers={CONTROLLERS}")
    t0 = time.time(); rows = []
    for ctrl in CONTROLLERS:
        for seed in SEEDS:
            r = run_one(ctrl, seed)
            print(f"  {ctrl:>8s} s{seed:>2d} | mse={r['test_mse']:.3e} | h50={r['auto_rmse_h50']:.3f} "
                  f"| h100={r['auto_rmse_h100']:.3f} | lambda={r['lambda_max']:+.4f} | {r['wall_s']}s")
            rows.append(r)
    save(rows, "phase8a_raw")
    # Agregation par controleur
    import numpy as np
    agg = []
    for ctrl in CONTROLLERS:
        sub = [r for r in rows if r['controller'] == ctrl]
        row = {"controller": ctrl, "n_seeds": len(sub)}
        for f in ("test_mse", "auto_rmse_h10", "auto_rmse_h50", "auto_rmse_h100", "lambda_max"):
            arr = np.array([r[f] for r in sub])
            row[f"{f}_mean"] = float(arr.mean())
            row[f"{f}_std"] = float(arr.std(ddof=1))
        agg.append(row)
    save(agg, "phase8a_agg")
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
