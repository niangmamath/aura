"""Phase 8c — Comparaison a budget parametres egal (12545) sur regime_switch.

AURAv2 freeze W a hidden=64 = 12545 params entrainables.
GRU a hidden=63 : 3*(1*63 + 63*63 + 63) + 63 + 1 = 12032 + 64 = 12096. Trop peu.
GRU a hidden=64 : 3*(1*64 + 64*64 + 64) + 64 + 1 = 12672 + 65 = 12737. Un peu plus.
ESN a hidden=256 : readout 257, reservoir fixe donc non compte. Pas directement comparable.

Compare :
- AURAv2 fixed/hybrid/entropy, W_rec gele, hidden=64, rho=0.9     (12545 params)
- GRU hidden=64                                                    (12737 params)
- Vanilla RNN hidden=110 (3*(1+110)*110+110+1 ~= 12321 approx)     (environ 12500)
5 seeds. Total : 5 * 5 = 25 runs.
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
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model, VanillaRNN, GRUBaseline
from src.training import train_model


BASE = Config(device=pick_device(), epochs=20, patience=5, autonomous_horizon=100,
              task="regime_switch", v2_spectral_scale=0.9)
SEEDS = (1, 2, 3, 4, 5)
OUT = pathlib.Path("results/phase8c")
OUT.mkdir(parents=True, exist_ok=True)


def build_variant(label, cfg, seed):
    set_seed(seed)
    if label == "aura_v2_fixed":
        m = build_model("aura_v2", replace(cfg, controller="fixed"))
        m.recurrent_projection.weight.requires_grad = False
    elif label == "aura_v2_hybrid":
        m = build_model("aura_v2", replace(cfg, controller="hybrid"))
        m.recurrent_projection.weight.requires_grad = False
    elif label == "aura_v2_entropy":
        m = build_model("aura_v2", replace(cfg, controller="entropy"))
        m.recurrent_projection.weight.requires_grad = False
    elif label == "gru_h64":
        m = GRUBaseline(input_size=1, hidden_size=64)
    elif label == "rnn_h110":
        m = VanillaRNN(input_size=1, hidden_size=110)
    else:
        raise ValueError(label)
    return m


def run_one(label, seed):
    t0 = time.time()
    cfg = BASE
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    m = build_variant(label, cfg, seed)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    m, hist = train_model(m, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(m, te, cfg.device)
    curve = multi_horizon_curve(m, splits.test, cfg.window, cfg.autonomous_horizon,
                                cfg.device, n_starts=32, rng=np.random.default_rng(seed))
    return {"variant": label, "seed": seed, "n_params": n_params, "best_val": hist.best_val,
            "test_mse": one_step["mse"],
            "auto_rmse_h10": float(curve["per_horizon_rmse"][9]),
            "auto_rmse_h50": float(curve["per_horizon_rmse"][49]),
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time(); rows = []
    variants = ("aura_v2_fixed", "aura_v2_hybrid", "aura_v2_entropy", "gru_h64", "rnn_h110")
    for v in variants:
        for seed in SEEDS:
            r = run_one(v, seed)
            print(f"  {v:>20s} s{seed} | n_params={r['n_params']} | mse={r['test_mse']:.3e} "
                  f"| h50={r['auto_rmse_h50']:.3f} | h100={r['auto_rmse_h100']:.3f} | {r['wall_s']}s")
            rows.append(r)
    save(rows, "phase8c_raw")
    agg = []
    for v in variants:
        sub = [r for r in rows if r['variant'] == v]
        row = {"variant": v, "n_seeds": len(sub),
               "n_params": sub[0]['n_params']}
        for f in ("test_mse", "auto_rmse_h10", "auto_rmse_h50", "auto_rmse_h100"):
            arr = np.array([r[f] for r in sub])
            row[f"{f}_mean"] = float(arr.mean())
            row[f"{f}_std"] = float(arr.std(ddof=1))
        agg.append(row)
    save(agg, "phase8c_agg")
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
