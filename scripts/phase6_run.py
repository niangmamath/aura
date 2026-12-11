"""Phase 6 — Rule-breaking experiments.

Quatre regles cassees, mesurees sur AURAv2 (hybrid par defaut sauf indication).

R1. Cible lambda > 0 : Flossing target in {+0.3, +0.6, +1.0} sur regime_switch.
R2. Gain extreme + pas de grad clip : g in [0.1, 10], grad_clip=None, hybrid.
R3. Reservoir freeze : W_rec non entraine, seuls input/readout/controller apprennent.
R4. Cross-task : train lorenz -> eval regime_switch, et inverse. Zero-shot.
"""
from __future__ import annotations

import sys, pathlib, time, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace
import math

import numpy as np
import torch

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model, count_parameters, AURAv2
from src.training import train_model


BASE = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=100)
SEEDS = (1, 2, 3)
OUT = pathlib.Path("results/phase6")
OUT.mkdir(parents=True, exist_ok=True)


def _safe(x):
    """Serialise NaN/inf to strings pour CSV."""
    if isinstance(x, float):
        if math.isnan(x): return "nan"
        if math.isinf(x): return "inf" if x > 0 else "-inf"
    return x


def train_and_eval(cfg: Config, label: str, seed: int, floss_w: float = 0.0,
                   freeze_w_rec: bool = False) -> dict:
    t0 = time.time()
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed)
    model = build_model("aura_v2", cfg)
    if freeze_w_rec:
        model.recurrent_projection.weight.requires_grad = False
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    try:
        model, hist = train_model(model, tr, va, cfg, verbose=False, floss_weight=floss_w)
        best_val = hist.best_val
    except Exception as e:
        print(f"  [EXC] {e}")
        best_val = float("nan")

    try:
        one_step = one_step_metrics(model, te, cfg.device)
        curve = multi_horizon_curve(
            model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
            n_starts=32, rng=np.random.default_rng(seed),
        )
        test_mse = one_step["mse"]
        h10 = float(curve["per_horizon_rmse"][9])
        h50 = float(curve["per_horizon_rmse"][49])
        h100 = float(curve["per_horizon_rmse"][-1])
    except Exception as e:
        print(f"  [EXC eval] {e}")
        test_mse = h10 = h50 = h100 = float("nan")

    try:
        sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
        lam = lyapunov_v2(model, sample, device=cfg.device)
    except Exception:
        lam = float("nan")

    return {
        "experiment": label,
        "task": cfg.task,
        "seed": seed,
        "n_params": n_params,
        "best_val": best_val,
        "test_mse": test_mse,
        "auto_rmse_h10": h10,
        "auto_rmse_h50": h50,
        "auto_rmse_h100": h100,
        "lambda_max": float(lam),
        "wall_s": round(time.time() - t0, 1),
    }, model, splits


def run_R1():
    """Flossing target lambda > 0 sur regime_switch."""
    print("\n=== R1 : Flossing cible lambda > 0 (regime_switch) ===")
    rows = []
    for target in (0.3, 0.6, 1.0):
        cfg = replace(BASE, task="regime_switch", controller="fixed",
                      floss_target=target, v2_initial_gain=1.2)
        for seed in SEEDS:
            r, _, _ = train_and_eval(cfg, f"R1_floss_tau={target}", seed, floss_w=0.05)
            print(f"  tau={target:.1f} s{seed} | mse={r['test_mse']:.3e} | h50={r['auto_rmse_h50']:.3f} "
                  f"| h100={r['auto_rmse_h100']:.3f} | lambda={r['lambda_max']:+.4f} | {r['wall_s']}s")
            rows.append(r)
    return rows


def run_R2():
    """Gain extreme + pas de grad clip sur regime_switch et lorenz."""
    print("\n=== R2 : gain [0.1, 10] + grad_clip=None ===")
    rows = []
    for task in ("regime_switch", "lorenz"):
        cfg = replace(BASE, task=task, controller="hybrid",
                      v2_gain_min=0.1, v2_gain_max=10.0, v2_initial_gain=1.5,
                      v2_controller_rate=0.05, grad_clip=None)
        for seed in SEEDS:
            r, _, _ = train_and_eval(cfg, "R2_extreme_gain", seed)
            print(f"  [{task[:3]}] s{seed} | mse={r['test_mse']} | h50={r['auto_rmse_h50']} "
                  f"| h100={r['auto_rmse_h100']} | lambda={r['lambda_max']} | {r['wall_s']}s")
            rows.append(r)
    return rows


def run_R3():
    """W recurrent frozen, hybrid controller."""
    print("\n=== R3 : reservoir freeze (W_rec frozen) ===")
    rows = []
    for task in ("regime_switch", "lorenz"):
        cfg = replace(BASE, task=task, controller="hybrid")
        for seed in SEEDS:
            r, _, _ = train_and_eval(cfg, "R3_freeze_W", seed, freeze_w_rec=True)
            print(f"  [{task[:3]}] s{seed} | mse={r['test_mse']:.3e} | h50={r['auto_rmse_h50']:.3f} "
                  f"| h100={r['auto_rmse_h100']:.3f} | lambda={r['lambda_max']:+.4f} "
                  f"| params={r['n_params']} | {r['wall_s']}s")
            rows.append(r)
    return rows


def run_R4():
    """Train sur task A, eval zero-shot sur task B. Hybrid controller."""
    print("\n=== R4 : cross-task zero-shot transfer ===")
    rows = []
    pairs = [("lorenz", "regime_switch"), ("regime_switch", "lorenz")]
    for train_task, eval_task in pairs:
        for seed in SEEDS:
            t0 = time.time()
            cfg_tr = replace(BASE, task=train_task, controller="hybrid")
            set_seed(seed)
            series_tr = get_series(cfg_tr)
            splits_tr = chronological_split(series_tr, cfg_tr)
            tr, va, _ = make_loaders(splits_tr, cfg_tr)
            set_seed(seed)
            model = build_model("aura_v2", cfg_tr)
            model, _ = train_model(model, tr, va, cfg_tr, verbose=False)
            # Eval on target task with ITS OWN normalizer (chronological_split normalizes)
            cfg_ev = replace(BASE, task=eval_task, controller="hybrid")
            set_seed(seed + 1000)
            series_ev = get_series(cfg_ev)
            splits_ev = chronological_split(series_ev, cfg_ev)
            _, _, te = make_loaders(splits_ev, cfg_ev)
            one_step = one_step_metrics(model, te, cfg_ev.device)
            curve = multi_horizon_curve(
                model, splits_ev.test, cfg_ev.window, cfg_ev.autonomous_horizon,
                cfg_ev.device, n_starts=32, rng=np.random.default_rng(seed),
            )
            sample = torch.from_numpy(splits_ev.test[: cfg_ev.window * 4]).unsqueeze(0).unsqueeze(-1)
            lam = lyapunov_v2(model, sample, device=cfg_ev.device)
            row = {
                "experiment": f"R4_{train_task}_to_{eval_task}",
                "task": f"{train_task}->{eval_task}",
                "seed": seed,
                "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "best_val": float("nan"),
                "test_mse": one_step["mse"],
                "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
                "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
                "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
                "lambda_max": float(lam),
                "wall_s": round(time.time() - t0, 1),
            }
            print(f"  {train_task[:3]}->{eval_task[:3]} s{seed} | mse={row['test_mse']:.3e} "
                  f"| h50={row['auto_rmse_h50']:.3f} | h100={row['auto_rmse_h100']:.3f} "
                  f"| lambda={row['lambda_max']:+.4f} | {row['wall_s']}s")
            rows.append(row)
    return rows


def save_rows(rows, name):
    rows = [{k: _safe(v) for k, v in r.items()} for r in rows]
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    print(f"device={BASE.device} | seeds={SEEDS}")
    t_start = time.time()
    all_rows = []
    for runner in (run_R1, run_R2, run_R3, run_R4):
        rows = runner()
        all_rows.extend(rows)
        save_rows(rows, runner.__name__.replace("run_", ""))
    save_rows(all_rows, "phase6_all")
    BASE.save(OUT / "config_base.json")
    print(f"\nTOTAL : {time.time() - t_start:.0f}s. Resultats : {OUT}/")


if __name__ == "__main__":
    main()
