"""Phase 5 B.2 — AURA v0.2 (lambda_max > 0 autorise) vs 3 baselines.

Compare sur regime_switch ET lorenz les variantes suivantes, toutes construites
sur AURAv2 (alpha=1, g_max=4, rho=1.1 par defaut) pour comparer a architecture
egale :

- aura_v2_novelty      : signal novelty (AURA historique)
- aura_v2_error        : signal erreur online
- aura_v2_hybrid       : combinaison erreur + novelty (coeur de B.2)
- floss                : fixed gain + Gradient Flossing (reg Jacobienne)
- entropy_gain         : gain pilote par volatilite sortie (Noradrenergic-style)
- uncertainty_gain     : gain pilote par log-sigma predit (eLife-style)

Trois seeds, λ_max mesure post-entrainement, exports CSV + JSON agreges.
"""
from __future__ import annotations

import sys, pathlib, time, csv, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace

import numpy as np
import torch

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model, count_parameters
from src.training import train_model


BASE = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=100)
SEEDS = (1, 2, 3)
OUT = pathlib.Path("results/phase5")
OUT.mkdir(parents=True, exist_ok=True)


VARIANTS = [
    # label, controller, floss_weight, extra_overrides
    ("aura_v2_novelty",   "novelty",     0.0,   {}),
    ("aura_v2_error",     "error",       0.0,   {}),
    ("aura_v2_hybrid",    "hybrid",      0.0,   {}),
    ("floss",             "fixed",       0.01,  {"v2_initial_gain": 1.2}),
    ("entropy_gain",      "entropy",     0.0,   {}),
    ("uncertainty_gain",  "uncertainty", 0.0,   {}),
]


def run_one(task: str, label: str, controller: str, floss_w: float, extra: dict, seed: int) -> dict:
    t0 = time.time()
    cfg = replace(BASE, task=task, controller=controller, **extra)
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed)
    model = build_model("aura_v2", cfg)
    n_params = count_parameters(model)
    model, hist = train_model(model, tr, va, cfg, name="", verbose=False, floss_weight=floss_w)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(
        model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
        n_starts=32, rng=np.random.default_rng(seed),
    )
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = lyapunov_v2(model, sample, epsilon=1e-6, renorm_every=20, device=cfg.device)

    return {
        "task": task,
        "variant": label,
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


def save_rows(rows, name):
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
    print(f"device={BASE.device} | seeds={SEEDS} | variants={[v[0] for v in VARIANTS]}")
    t_start = time.time()
    raw = []
    for task in ("regime_switch", "lorenz"):
        print(f"\n=== Task : {task} ===")
        for label, ctrl, fw, extra in VARIANTS:
            for seed in SEEDS:
                r = run_one(task, label, ctrl, fw, extra, seed)
                raw.append(r)
                print(f"[{task[:3]}] {label:>20s} s{seed} | mse={r['test_mse']:.3e} "
                      f"| h50={r['auto_rmse_h50']:.3f} | h100={r['auto_rmse_h100']:.3f} "
                      f"| lambda={r['lambda_max']:+.4f} | {r['wall_s']}s")
    save_rows(raw, "phase5_raw")
    agg = aggregate(raw, ("task", "variant"))
    save_rows(agg, "phase5_agg")
    BASE.save(OUT / "config_base.json")
    print(f"\nTOTAL : {time.time() - t_start:.0f}s. Resultats : {OUT}/")


if __name__ == "__main__":
    main()
