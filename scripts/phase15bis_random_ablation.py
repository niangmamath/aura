"""Phase 15 bis - Ablation causale : entropy vs random vs fixed.

Question : le benefice de Phase 12 (entropy > fixed, d=0.62, p=0.024, n=20)
vient-il du SIGNAL d'entropie, ou juste du fait que le gain BOUGE ?

Si random >= entropy : effet trivial (regularisation stochastique).
Si entropy > random : le signal informatif compte -> validation causale.

Setup identique a Phase 12 : regime_switch, rho_init=1.3, W entrainable, n=20.
Budget : 60 runs x ~190s = ~3h.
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
CONTROLLERS = ("fixed", "entropy", "random")
OUT = pathlib.Path("results/phase15bis")
OUT.mkdir(parents=True, exist_ok=True)


def run_one(controller, seed):
    t0 = time.time()
    cfg = replace(BASE, controller=controller)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model, hist = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    with torch.no_grad():
        warm = torch.from_numpy(splits.test[:cfg.window*4].astype(np.float32)).unsqueeze(0).unsqueeze(-1)
        _, diag = model(warm, return_dynamics=True)
        g_mean = float(diag["gain"].mean())
        g_std = float(diag["gain"].std())
    return {"controller": controller, "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam,
            "gain_mean": g_mean, "gain_std": g_std,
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
                  f"| lam={r['lambda_max']:+.4f} | gain={r['gain_mean']:.2f}+/-{r['gain_std']:.2f} "
                  f"| {r['wall_s']}s", flush=True)
            rows.append(r)
            save(rows, "phase15bis_raw")

    print("\n=== Welch tests (unilateral, lower h100 is better) ===")
    for (a_name, b_name) in [("fixed","entropy"), ("fixed","random"), ("random","entropy")]:
        a = [r['auto_rmse_h100'] for r in rows if r['controller'] == a_name]
        b = [r['auto_rmse_h100'] for r in rows if r['controller'] == b_name]
        md, t, d, df, p = welch(a, b)
        print(f"  {a_name:>7s} - {b_name:<7s} | Delta={md:+.3f} | t={t:+.2f} | d={d:+.2f} | p~{p:.4f}")

    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
