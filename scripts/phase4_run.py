"""Phase 4 — Ablations, sweep contrôleur, sweep rayon spectral + λ_max.

Trois expériences successives :
A) Ablations sur regime_switch : aura(novelty) vs aura(fixed) vs aura(no_slow_memory).
B) Sweep contrôleur sur regime_switch : {fixed, novelty, error, hybrid}.
C) Sweep spectral_scale ∈ {0.8, 0.95, 1.0, 1.05, 1.2} sur Lorenz, avec λ_max estimé
   sur la dynamique interne APRÈS entraînement.

Tout dans results/phase4/.
"""
from __future__ import annotations

import sys, pathlib, time, json, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace

import numpy as np
import torch

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_two_trajectory, state_statistics
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.experiments import aggregate
from src.models import build_model, count_parameters
from src.training import train_model


BASE = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=100)
SEEDS = (1, 2, 3)
OUT = pathlib.Path("results/phase4")
OUT.mkdir(parents=True, exist_ok=True)


def train_and_eval(cfg: Config, seed: int, lyapunov: bool = False) -> dict:
    t0 = time.time()
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)

    set_seed(seed)
    model = build_model("aura", cfg)
    n_params = count_parameters(model)
    model, hist = train_model(model, tr, va, cfg, name="", verbose=False)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(
        model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
        n_starts=32, rng=np.random.default_rng(seed),
    )

    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    stats = state_statistics(model, sample, cfg.device)

    row = {
        "task": cfg.task,
        "controller": cfg.controller,
        "use_slow_memory": cfg.use_slow_memory,
        "spectral_scale": cfg.spectral_scale,
        "seed": seed,
        "n_params": n_params,
        "best_val": hist.best_val,
        "test_mse": one_step["mse"],
        "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
        "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
        "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
        **{f"diag_{k}": v for k, v in stats.items()},
        "wall_s": round(time.time() - t0, 1),
    }
    if lyapunov:
        row["lambda_max"] = lyapunov_two_trajectory(
            model, sample, epsilon=1e-6, renorm_every=20, device=cfg.device
        )
    return row


def save_rows(rows: list[dict], name: str) -> None:
    (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8").write("")
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def aggregate_by(rows: list[dict], key_fields: tuple[str, ...]) -> list[dict]:
    """Agrège moyenne/std des champs numériques en groupant par (key_fields)."""
    groups: dict[tuple, list[dict]] = {}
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


# ----------------------------------------------------------------------
# A) Ablations sur regime_switch
# ----------------------------------------------------------------------

def run_ablations() -> list[dict]:
    rows = []
    variants = [
        ("aura_novelty_mem",   replace(BASE, task="regime_switch", controller="novelty", use_slow_memory=True)),
        ("aura_fixed_mem",     replace(BASE, task="regime_switch", controller="fixed",   use_slow_memory=True)),
        ("aura_novelty_nomem", replace(BASE, task="regime_switch", controller="novelty", use_slow_memory=False)),
    ]
    for label, cfg in variants:
        for seed in SEEDS:
            r = train_and_eval(cfg, seed)
            r["variant"] = label
            print(f"[ABL] {label:>22s} s{seed} | mse={r['test_mse']:.3e} | h10={r['auto_rmse_h10']:.3f} "
                  f"| h50={r['auto_rmse_h50']:.3f} | gain_mean={r['diag_gain_mean']:.3f} | {r['wall_s']}s")
            rows.append(r)
    return rows


# ----------------------------------------------------------------------
# B) Sweep contrôleur sur regime_switch
# ----------------------------------------------------------------------

def run_controller_sweep() -> list[dict]:
    rows = []
    for ctrl in ("fixed", "novelty", "error", "hybrid"):
        cfg = replace(BASE, task="regime_switch", controller=ctrl)
        for seed in SEEDS:
            r = train_and_eval(cfg, seed)
            print(f"[CTRL] {ctrl:>8s} s{seed} | mse={r['test_mse']:.3e} | h10={r['auto_rmse_h10']:.3f} "
                  f"| h50={r['auto_rmse_h50']:.3f} | gain_mean={r['diag_gain_mean']:.3f} | {r['wall_s']}s")
            rows.append(r)
    return rows


# ----------------------------------------------------------------------
# C) Sweep rayon spectral + λ_max sur Lorenz
# ----------------------------------------------------------------------

def run_spectral_sweep() -> list[dict]:
    rows = []
    for rho in (0.80, 0.95, 1.00, 1.05, 1.20):
        cfg = replace(BASE, task="lorenz", controller="fixed", spectral_scale=rho)
        for seed in SEEDS:
            r = train_and_eval(cfg, seed, lyapunov=True)
            print(f"[RHO]  rho={rho:.2f} s{seed} | mse={r['test_mse']:.3e} | h10={r['auto_rmse_h10']:.3f} "
                  f"| h50={r['auto_rmse_h50']:.3f} | lambda={r['lambda_max']:+.4f} | {r['wall_s']}s")
            rows.append(r)
    return rows


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    print(f"device={BASE.device} | seeds={SEEDS}")
    t0 = time.time()

    print("\n=== A) Ablations sur regime_switch ===")
    ablations = run_ablations()
    save_rows(ablations, "ablations_raw")
    save_rows(aggregate_by(ablations, ("variant",)), "ablations_agg")

    print("\n=== B) Sweep contrôleur sur regime_switch ===")
    ctrl = run_controller_sweep()
    save_rows(ctrl, "controller_raw")
    save_rows(aggregate_by(ctrl, ("controller",)), "controller_agg")

    print("\n=== C) Sweep rayon spectral + lambda_max sur Lorenz ===")
    rho = run_spectral_sweep()
    save_rows(rho, "spectral_raw")
    save_rows(aggregate_by(rho, ("spectral_scale",)), "spectral_agg")

    BASE.save(OUT / "config_base.json")
    print(f"\nTOTAL : {time.time() - t0:.0f}s. Résultats dans {OUT}/")


if __name__ == "__main__":
    main()
