"""Phase 11 - Replique de phase 7 mais avec W_rec ENTRAINABLE.

Design identique a phase 7 (regime_switch, AURAv2) sauf qu'on ne gele plus W_rec.
Croisement :
  controleurs    : fixed, novelty, hybrid, entropy
  spectral_scale : 0.9, 1.1, 1.3, 1.5  (init uniquement, W evolue librement)
  seeds          : 1, 2, 3
Total : 48 runs. Budget estime ~2h30 CPU.

Objectif : verifier si l'avantage entropy > fixed survit quand BPTT peut absorber
le gain via W. Reponse attendue (vue Phase 7) : effet attenue mais present.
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
OUT = pathlib.Path("results/phase11")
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
    # W_rec ENTRAINABLE (difference clef avec phase 7)
    assert model.recurrent_projection.weight.requires_grad is True
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model, hist = train_model(model, tr, va, cfg, verbose=False)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(
        model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
        n_starts=32, rng=np.random.default_rng(seed),
    )
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = lyapunov_v2(model, sample, device=cfg.device)
    # rho final de W apres entrainement
    with torch.no_grad():
        W = model.recurrent_projection.weight.data
        v = torch.randn(W.shape[0], device=W.device)
        for _ in range(60):
            v = W @ v; v = v / (v.norm() + 1e-12)
        rho_final = float((W @ v).norm() / (v.norm() + 1e-12))
    return {
        "controller": controller, "rho_init": rho, "rho_final": rho_final,
        "seed": seed, "n_params": n_params, "best_val": hist.best_val,
        "test_mse": one_step["mse"],
        "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
        "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
        "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
        "lambda_max": float(lam), "wall_s": round(time.time() - t0, 1),
    }


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def welch(a, b):
    from math import sqrt
    a, b = np.array(a), np.array(b)
    mdiff = a.mean() - b.mean()
    se = sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    t = mdiff / se
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1))/2)
    d = mdiff / sp
    df = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2 / \
         ((a.var(ddof=1)/len(a))**2/(len(a)-1) + (b.var(ddof=1)/len(b))**2/(len(b)-1))
    from math import erf
    p = 0.5 * (1 - erf(abs(t) / sqrt(2)))
    return mdiff, t, d, df, p


def main():
    t0 = time.time(); rows = []
    for rho in RHOS:
        for ctrl in CONTROLLERS:
            for seed in SEEDS:
                r = run_one(ctrl, rho, seed)
                print(f"  rho={rho:.1f} | {ctrl:>8s} s{seed} | mse={r['test_mse']:.3e} "
                      f"| h100={r['auto_rmse_h100']:.3f} | rho_f={r['rho_final']:.2f} "
                      f"| lambda={r['lambda_max']:+.4f} | {r['wall_s']}s", flush=True)
                rows.append(r)
    save(rows, "phase11_raw")

    # Agregats par (controleur, rho_init)
    agg = []
    for rho in RHOS:
        for ctrl in CONTROLLERS:
            sub = [r for r in rows if r['controller'] == ctrl and r['rho_init'] == rho]
            row = {"controller": ctrl, "rho_init": rho, "n_seeds": len(sub)}
            for f in ("test_mse", "auto_rmse_h100", "lambda_max", "rho_final"):
                arr = np.array([r[f] for r in sub])
                row[f"{f}_mean"] = float(arr.mean())
                row[f"{f}_std"] = float(arr.std(ddof=1))
            agg.append(row)
    save(agg, "phase11_agg")

    # Tests Welch par rho : fixed vs entropy
    print("\n=== Tests Welch (unilateral, fixed - entropy) sur h100, par rho ===")
    for rho in RHOS:
        a = [r['auto_rmse_h100'] for r in rows
             if r['controller'] == 'fixed' and r['rho_init'] == rho]
        b = [r['auto_rmse_h100'] for r in rows
             if r['controller'] == 'entropy' and r['rho_init'] == rho]
        md, t, d, df, p = welch(a, b)
        print(f"  rho={rho:.1f} : Delta={md:+.3f}, t={t:+.2f}, d={d:+.2f}, p~{p:.3f}")

    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
