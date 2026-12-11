"""Phase 14 - Test du ratio_controller (autoregule) sur 4 datasets.

Contre-propose a entropy qui ne sait pas se desactiver sur donnees periodiques :
  signal = ratio_ref - out_vol / (in_vol + eps)
  -> baisse gain quand out_vol > in_vol (sur-chaos)
  -> monte gain quand out_vol < in_vol (sous-signal)

Datasets : regime_switch (sanity check), etth2, ettm1, sunspots.
Variantes : aura_v2 fixed vs ratio. 3 seeds chacun. Total : 4 x 2 x 3 = 24 runs.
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

OUT = pathlib.Path("results/phase14")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("regime_switch", 64, 100),  # sanity : ratio devrait au moins matcher fixed ici
    ("etth2",         96,  96),
    ("ettm1",         96,  96),
    ("sunspots",      48,  48),
]
CONTROLLERS = ("fixed", "ratio")
SEEDS = (1, 2, 3)


def run_one(task, window, horizon, controller, seed):
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 task=task, window=window, autonomous_horizon=horizon,
                 controller=controller)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    n_starts = max(4, min(32, (len(splits.test) - window - horizon) // 4))
    curve = multi_horizon_curve(model, splits.test, cfg.window, horizon,
                                cfg.device, n_starts=n_starts,
                                rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    # Mesure gain moyen pour comprendre comportement du ratio
    with torch.no_grad():
        warm = torch.from_numpy(splits.test[:window*4].astype(np.float32)).unsqueeze(0).unsqueeze(-1)
        _, diag = model(warm, return_dynamics=True)
        g_mean = float(diag["gain"].mean())
        g_std = float(diag["gain"].std())
    return {"dataset": task, "controller": controller, "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][min(9, horizon - 1)]),
            "auto_rmse_hend": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam,
            "gain_mean": g_mean, "gain_std": g_std,
            "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time(); rows = []
    for (task, w, h) in DATASETS:
        for ctrl in CONTROLLERS:
            for seed in SEEDS:
                r = run_one(task, w, h, ctrl, seed)
                print(f"  {task:>13s} | {ctrl:>5s} s{seed} | mse={r['test_mse']:.3e} "
                      f"| h_end={r['auto_rmse_hend']:.3f} | lam={r['lambda_max']:+.4f} "
                      f"| gain={r['gain_mean']:.2f}+/-{r['gain_std']:.2f} | {r['wall_s']}s",
                      flush=True)
                rows.append(r)
    save(rows, "phase14_raw")

    print("\n=== Verdict (fixed vs ratio) sur h_end ===")
    for (task, _, _) in DATASETS:
        f = [r['auto_rmse_hend'] for r in rows if r['dataset'] == task and r['controller'] == 'fixed']
        rr = [r['auto_rmse_hend'] for r in rows if r['dataset'] == task and r['controller'] == 'ratio']
        gm_r = [r['gain_mean'] for r in rows if r['dataset'] == task and r['controller'] == 'ratio']
        gm_f = [r['gain_mean'] for r in rows if r['dataset'] == task and r['controller'] == 'fixed']
        lam_r = [r['lambda_max'] for r in rows if r['dataset'] == task and r['controller'] == 'ratio']
        verdict = "ratio WINS" if np.mean(rr) < np.mean(f) else "ratio loses"
        print(f"  {task:>13s}: fixed={np.mean(f):.3f} ratio={np.mean(rr):.3f} "
              f"| gain: f={np.mean(gm_f):.2f} r={np.mean(gm_r):.2f} "
              f"| ratio_lam={np.mean(lam_r):+.4f} | {verdict}")

    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
