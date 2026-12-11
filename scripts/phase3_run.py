"""Phase 3 — Référence sérieuse.

6 modèles × 3 seeds × 3 tâches. Pour chaque combinaison : entraînement avec
early stopping, MSE one-step sur loader test entier, courbe RMSE autonome
multi-horizon. Résultats exportés en CSV + JSON agrégé dans results/phase3/.

Paramètres choisis pour rester < 1 h sur CPU. Augmenter n_seeds et epochs
une fois confirmé que les tendances sont stables.
"""
from __future__ import annotations

import sys, pathlib, time, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace
import csv

import numpy as np

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.experiments import aggregate
from src.models import build_model, count_parameters
from src.training import train_model


BASE_CFG = Config(
    device=pick_device(),
    epochs=20,
    patience=5,
    autonomous_horizon=100,
)
TASKS = ("lorenz", "sinusoids", "regime_switch")
MODELS = ("persistence", "mlp", "rnn", "gru", "esn", "aura")
SEEDS = (1, 2, 3)

OUT = pathlib.Path("results/phase3")
OUT.mkdir(parents=True, exist_ok=True)


def run_one(cfg: Config, model_name: str, seed: int) -> dict:
    t0 = time.time()
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)

    set_seed(seed)
    model = build_model(model_name, cfg)
    n_params = count_parameters(model)
    model, hist = train_model(model, tr, va, cfg, name=f"{model_name}/s{seed}", verbose=False)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(
        model, splits.test, cfg.window, cfg.autonomous_horizon, cfg.device,
        n_starts=32, rng=np.random.default_rng(seed),
    )
    return {
        "task": cfg.task,
        "model": model_name,
        "seed": seed,
        "n_params": n_params,
        "best_val": hist.best_val,
        "best_epoch": hist.best_epoch,
        "test_mse": one_step["mse"],
        "test_mae": one_step["mae"],
        "auto_rmse_h1": float(curve["per_horizon_rmse"][0]),
        "auto_rmse_h10": float(curve["per_horizon_rmse"][min(9, len(curve["per_horizon_rmse"]) - 1)]),
        "auto_rmse_h50": float(curve["per_horizon_rmse"][min(49, len(curve["per_horizon_rmse"]) - 1)]),
        "auto_rmse_hmax": float(curve["per_horizon_rmse"][-1]),
        "wall_s": round(time.time() - t0, 1),
        "auto_rmse_curve": [float(v) for v in curve["per_horizon_rmse"]],
    }


def main():
    print(f"device={BASE_CFG.device} | tasks={TASKS} | models={MODELS} | seeds={SEEDS}")
    all_rows: list[dict] = []
    t_global = time.time()
    for task in TASKS:
        cfg_t = replace(BASE_CFG, task=task)
        for mdl in MODELS:
            for seed in SEEDS:
                row = run_one(cfg_t, mdl, seed)
                elapsed = time.time() - t_global
                print(
                    f"[{elapsed:6.0f}s] {task:>14s} | {mdl:>11s} s{seed} "
                    f"| params={row['n_params']:>6d} "
                    f"| test_mse={row['test_mse']:.4e} "
                    f"| auto_h10={row['auto_rmse_h10']:.3f} "
                    f"| auto_hmax={row['auto_rmse_hmax']:.3f} "
                    f"| {row['wall_s']}s"
                )
                all_rows.append(row)

    # Sauvegarde brute (sans la courbe)
    flat_rows = [{k: v for k, v in r.items() if k != "auto_rmse_curve"} for r in all_rows]
    with (OUT / "raw.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader(); writer.writerows(flat_rows)

    # Courbes séparées
    curves = {
        f"{r['task']}__{r['model']}__s{r['seed']}": r["auto_rmse_curve"] for r in all_rows
    }
    (OUT / "curves.json").write_text(json.dumps(curves), encoding="utf-8")

    # Agrégation moyenne ± std par (task, model)
    agg_rows = []
    for task in TASKS:
        for mdl in MODELS:
            subset = [r for r in all_rows if r["task"] == task and r["model"] == mdl]
            if not subset:
                continue
            agg = aggregate(subset)
            agg["task"] = task
            agg["model"] = mdl
            agg_rows.append(agg)
    with (OUT / "aggregated.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader(); writer.writerows(agg_rows)

    BASE_CFG.save(OUT / "config.json")
    print(f"\nTOTAL : {time.time() - t_global:.0f}s. Résultats dans {OUT}/")


if __name__ == "__main__":
    main()
