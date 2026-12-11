"""Phase 17 - Adaptation online sans retrain : train stable, test drift.

Question : AURAv2 reduit-il le cout de reentrainement face a une derive de
distribution ? Mecaniquement oui (controleur detache), experimentalement ?

Design :
  - Tache regime_switch_late : switch de frequence f1 -> f2 a 85% de la serie.
    Train (0-70%) + val (70-85%) sont dans le regime f1 PUR.
    Test (85-100%) est dans le regime f2 PUR : le modele n'a JAMAIS vu f2.
  - Si entropy degrade MOINS que fixed sur test -> adaptation online demontree.

  - Controle sinusoids : train, val et test sont dans le MEME regime f1.
    Si entropy ne gagne pas ici (pas de drift) mais gagne sur regime_switch_late
    (drift) -> l'effet est bien lie a la non-stationnarite, pas un artefact.

Setup : rho_init=1.3, W entrainable, n=10 seeds. 2 taches x 2 controleurs x 10 = 40 runs.
Budget : ~2h.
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

OUT = pathlib.Path("results/phase17")
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ("regime_switch_late", "sinusoids")  # drift vs controle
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
    # Mesure du gain pendant une passe sur la test (pour verifier adaptation)
    with torch.no_grad():
        warm = torch.from_numpy(splits.test[:min(cfg.window*4, len(splits.test))].astype(np.float32)).unsqueeze(0).unsqueeze(-1)
        _, diag = model(warm, return_dynamics=True)
        g_mean = float(diag["gain"].mean())
        g_std = float(diag["gain"].std())
    return {"task": task, "controller": controller, "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
            "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam, "gain_mean": g_mean, "gain_std": g_std,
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
    t = mdiff / se if se > 0 else 0
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1))/2)
    d = mdiff / sp if sp > 0 else 0
    p = 0.5 * (1 - erf(abs(t)/sqrt(2)))
    return mdiff, t, d, p


def main():
    t0 = time.time(); rows = []
    for task in TASKS:
        for ctrl in CONTROLLERS:
            for seed in SEEDS:
                r = run_one(task, ctrl, seed)
                print(f"  {task:>20s} | {ctrl:>7s} s{seed:>2d} | mse={r['test_mse']:.3e} "
                      f"| h100={r['auto_rmse_h100']:.3f} | lam={r['lambda_max']:+.4f} "
                      f"| gain={r['gain_mean']:.2f}+/-{r['gain_std']:.2f} | {r['wall_s']}s",
                      flush=True)
                rows.append(r)
                save(rows, "phase17_raw")
    print("\n=== Phase 17 verdict (unilateral fixed - entropy) ===")
    for task in TASKS:
        af = [r['auto_rmse_h100'] for r in rows if r['task'] == task and r['controller'] == 'fixed']
        ae = [r['auto_rmse_h100'] for r in rows if r['task'] == task and r['controller'] == 'entropy']
        md, t, d, p = welch(af, ae)
        label = "DRIFT " if task == "regime_switch_late" else "CTRL  "
        print(f"  {label} {task:>22s} | fixed={np.mean(af):.3f} entropy={np.mean(ae):.3f} "
              f"| Delta={md:+.3f} d={d:+.2f} p={p:.4f}")
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
