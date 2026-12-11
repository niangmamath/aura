"""Runner multi-graines : lance le même modèle sur plusieurs seeds et agrège
moyenne ± écart-type. Corrige R2 (set_seed avant chaque instanciation) et R6
(un seul seed dans le script original).

Exporte aussi :
- `run_baselines_vs_aura`  : tableau comparatif pour une tâche donnée.
- `run_ablations`          : AURA plein vs sans contrôleur (fixed) vs sans mémoire lente.
- `run_controller_sweep`   : variantes {fixed, novelty, error, hybrid}.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np

from .config import Config
from .data import chronological_split, get_series, make_loaders
from .evaluation import multi_horizon_curve, one_step_metrics
from .models import build_model, count_parameters
from .seeding import set_seed
from .training import train_model


def _run_one(cfg: Config, model_name: str, seed: int, verbose: bool) -> dict:
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)

    set_seed(seed)  # juste avant instanciation (R2)
    model = build_model(model_name, cfg)
    n_params = count_parameters(model)

    model, history = train_model(model, tr, va, cfg, name=f"{model_name}/s{seed}", verbose=verbose)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(
        model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
        n_starts=32, rng=np.random.default_rng(seed),
    )
    return {
        "model": model_name,
        "seed": seed,
        "n_params": n_params,
        "best_val": history.best_val,
        "test_mse": one_step["mse"],
        "test_mae": one_step["mae"],
        "test_rmse": one_step["rmse"],
        "auto_mse_h10": float(curve["per_horizon_mse"][min(9, len(curve["per_horizon_mse"]) - 1)]),
        "auto_mse_h50": float(curve["per_horizon_mse"][min(49, len(curve["per_horizon_mse"]) - 1)]),
        "auto_mse_hmax": float(curve["per_horizon_mse"][-1]),
    }


def run_multi_seed(
    cfg: Config, model_name: str, seeds: Iterable[int], verbose: bool = False
) -> list[dict]:
    return [_run_one(cfg, model_name, s, verbose) for s in seeds]


def aggregate(rows: list[dict]) -> dict:
    """Moyenne ± écart-type sur les colonnes numériques."""
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    out = {"model": rows[0]["model"], "n_seeds": len(rows)}
    for k in keys:
        if k == "seed":
            continue
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def run_baselines_vs_aura(cfg: Config, seeds: Iterable[int]) -> list[dict]:
    names = ["persistence", "mlp", "rnn", "gru", "esn", "aura"]
    return [aggregate(run_multi_seed(cfg, n, seeds)) for n in names]


def run_ablations(cfg: Config, seeds: Iterable[int]) -> list[dict]:
    results = []
    # AURA plein (contrôleur = novelty, mémoire lente ON)
    results.append(aggregate(run_multi_seed(cfg, "aura", seeds)))
    # Sans contrôleur
    cfg_fixed = replace(cfg, controller="fixed")
    results.append({**aggregate(run_multi_seed(cfg_fixed, "aura", seeds)), "model": "aura_fixed_gain"})
    # Sans mémoire lente
    cfg_nomem = replace(cfg, use_slow_memory=False)
    results.append({**aggregate(run_multi_seed(cfg_nomem, "aura", seeds)), "model": "aura_no_slow_memory"})
    return results


def run_controller_sweep(cfg: Config, seeds: Iterable[int]) -> list[dict]:
    results = []
    for ctrl in ("fixed", "novelty", "error", "hybrid"):
        cfg_c = replace(cfg, controller=ctrl)
        agg = aggregate(run_multi_seed(cfg_c, "aura", seeds))
        agg["model"] = f"aura_{ctrl}"
        results.append(agg)
    return results
