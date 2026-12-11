"""Phase 18 - Donnees reelles non-stationnaires (Axe 2 roadmap).

Objectif : tester si l'avantage d'entropy observe sur regime_switch + Phase 16
generalise a des donnees REELLES explicitement non-stationnaires (vs les ETT
quasi-periodiques testes en Phase 13/14 qui n'ont pas donne de benefice).

Datasets (tous NAB, Numenta Anomaly Benchmark, licence libre, documentes) :
- nyc_taxi : comptages toutes les 30 min, 10320 pts, events connus (marathon,
  Thanksgiving, blizzard, nouvel an).
- nab_ambient_temp : capteur HVAC avec panne documentee, 7267 pts horaires.
- nab_machine_temp : moteur industriel avec drift de panne, 22695 pts a 5-min.

Setup : rho_init=1.3, W entrainable, hidden=64, horizon=100, window=64,
epochs=20, patience=5. Meme protocole que Phase 16.

Budget : 3 x 2 x 10 = 60 runs x ~250s = ~4h. Reduire SEEDS pour un test rapide.
"""
from __future__ import annotations
import sys, pathlib, time, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model
from src.training import train_model

OUT = pathlib.Path("results/phase18")
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ("nyc_taxi", "nab_ambient_temp", "nab_machine_temp")
CONTROLLERS = ("fixed", "entropy")
SEEDS = tuple(range(1, 11))


def run_one(task, controller, seed):
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=100,
                 task=task, controller=controller, v2_spectral_scale=1.3)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    return {"task": task, "controller": controller, "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam,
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
    p = 0.5 * (1 - erf(abs(t) / sqrt(2)))
    return mdiff, t, d, p


def main():
    t0 = time.time(); rows = []
    for task in TASKS:
        for ctrl in CONTROLLERS:
            for seed in SEEDS:
                r = run_one(task, ctrl, seed)
                print(f"  {task:>18s} | {ctrl:>7s} s{seed:>2d} | mse={r['test_mse']:.3e} "
                      f"| h100={r['auto_rmse_h100']:.3f} | lam={r['lambda_max']:+.4f} | {r['wall_s']}s",
                      flush=True)
                rows.append(r)
                save(rows, "phase18_raw")
    print("\n=== Welch (unilateral, fixed - entropy) sur h100, par tache ===")
    for task in TASKS:
        a = [r['auto_rmse_h100'] for r in rows if r['task'] == task and r['controller'] == 'fixed']
        b = [r['auto_rmse_h100'] for r in rows if r['task'] == task and r['controller'] == 'entropy']
        md, t, d, p = welch(a, b)
        verdict = "entropy WINS" if md > 0 and p < 0.05 else ("entropy trend" if md > 0 else "fixed better")
        print(f"  {task:>18s} | fixed={np.mean(a):.3f} entropy={np.mean(b):.3f} "
              f"| Delta={md:+.3f} d={d:+.2f} p={p:.4f} | {verdict}")
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
