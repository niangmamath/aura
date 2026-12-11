"""Phase 13 - Sweep sur 3 datasets reels pour caracteriser le scope AURAv2.

Dataset   | Regime attendu                        | Window / Horizon
----------|---------------------------------------|-----------------
etth2     | Quasi-periodique (soeur ETTh1)        | 96 / 96
ettm1     | Periodique minute-level, plus volatile| 96 / 96
sunspots  | Quasi-periodique + chaotique          | 48 / 48 (n=3335)

Modeles : aura_v2 (fixed, entropy) + rnn + gru. 3 seeds chacun.
Total : 3 datasets x 4 variantes x 3 seeds = 36 runs. Budget ~1h30 CPU.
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

OUT = pathlib.Path("results/phase13")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    # (task, window, horizon)
    ("etth2",    96, 96),
    ("ettm1",    96, 96),
    ("sunspots", 48, 48),
]
VARIANTS = [
    # (model_name, controller)
    ("aura_v2", "fixed"),
    ("aura_v2", "entropy"),
    ("gru",     "fixed"),
    ("rnn",     "fixed"),
]
SEEDS = (1, 2, 3)


def run_one(task, window, horizon, model_name, controller, seed):
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 task=task, window=window, autonomous_horizon=horizon,
                 controller=controller)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model(model_name, cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window, horizon,
                                cfg.device, n_starts=min(32, (len(splits.test) - window - horizon) // 4),
                                rng=np.random.default_rng(seed))
    lam_val = float("nan")
    if model_name == "aura_v2":
        sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
        lam_val = float(lyapunov_v2(model, sample, device=cfg.device))
    return {"dataset": task, "model": model_name, "controller": controller, "seed": seed,
            "n_params": n_params, "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][min(9, horizon - 1)]),
            "auto_rmse_hmid": float(curve["per_horizon_rmse"][horizon // 2 - 1]),
            "auto_rmse_hend": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam_val, "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time(); rows = []
    for (task, w, h) in DATASETS:
        for (mname, ctrl) in VARIANTS:
            for seed in SEEDS:
                r = run_one(task, w, h, mname, ctrl, seed)
                print(f"  {task:>8s} | {mname:>7s}/{ctrl:>7s} s{seed} | "
                      f"mse={r['test_mse']:.3e} | h_end={r['auto_rmse_hend']:.3f} | "
                      f"lam={r['lambda_max']:+.4f} | {r['wall_s']}s", flush=True)
                rows.append(r)
    save(rows, "phase13_raw")

    # Agregats
    agg = []
    for (task, _, _) in DATASETS:
        for (mname, ctrl) in VARIANTS:
            sub = [r for r in rows if r['dataset'] == task and r['model'] == mname
                   and r['controller'] == ctrl]
            row = {"dataset": task, "model": mname, "controller": ctrl, "n": len(sub)}
            for f in ("test_mse", "auto_rmse_hend", "lambda_max"):
                arr = np.array([r[f] for r in sub])
                row[f"{f}_mean"] = float(np.nanmean(arr))
                row[f"{f}_std"] = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
            agg.append(row)
    save(agg, "phase13_agg")

    print("\n=== Verdict par dataset (fixed - entropy sur h_end, et vs baselines) ===")
    for (task, _, _) in DATASETS:
        f = [r['auto_rmse_hend'] for r in rows
             if r['dataset'] == task and r['model'] == 'aura_v2' and r['controller'] == 'fixed']
        e = [r['auto_rmse_hend'] for r in rows
             if r['dataset'] == task and r['model'] == 'aura_v2' and r['controller'] == 'entropy']
        g = [r['auto_rmse_hend'] for r in rows
             if r['dataset'] == task and r['model'] == 'gru']
        r_ = [r['auto_rmse_hend'] for r in rows
              if r['dataset'] == task and r['model'] == 'rnn']
        lam_e = [r['lambda_max'] for r in rows
                 if r['dataset'] == task and r['model'] == 'aura_v2' and r['controller'] == 'entropy']
        print(f"  {task:>9s}: fixed={np.mean(f):.3f} entropy={np.mean(e):.3f} "
              f"gru={np.mean(g):.3f} rnn={np.mean(r_):.3f} | "
              f"entropy lambda={np.mean(lam_e):+.4f} ({sum(1 for x in lam_e if x>0)}/3 lam>0)")

    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
