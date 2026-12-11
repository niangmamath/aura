"""Phase 15 - Tune ratio_reference sur ETTm1, n=6 seeds.

ETTm1 est le meilleur candidat de Phase 14 : ratio=fixed a +1.3% (bruit n=3),
gain moyen 1.14 (vs 1.20 fixed) -> marge pour que tuning fasse basculer.

Design : 1 dataset (ettm1, horizon 96) x 4 variantes x 6 seeds = 24 runs.
Variantes : fixed (baseline) + ratio avec ref in {0.5, 1.0, 1.5}.
Estimation : 24 x ~2000s = ~13h.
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

OUT = pathlib.Path("results/phase15")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "ettm1"
WINDOW = 96
HORIZON = 96
VARIANTS = [
    ("fixed", None),
    ("ratio", 0.5),
    ("ratio", 1.0),
    ("ratio", 1.5),
]
SEEDS = (1, 2, 3, 4, 5, 6)


def run_one(controller, ref, seed):
    t0 = time.time()
    cfg_kwargs = dict(device=pick_device(), epochs=20, patience=5,
                      task=TASK, window=WINDOW, autonomous_horizon=HORIZON,
                      controller=controller)
    if ref is not None:
        cfg_kwargs["v2_ratio_reference"] = ref
    cfg = Config(**cfg_kwargs)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model, _ = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    n_starts = max(4, min(32, (len(splits.test) - WINDOW - HORIZON) // 4))
    curve = multi_horizon_curve(model, splits.test, cfg.window, HORIZON,
                                cfg.device, n_starts=n_starts,
                                rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    with torch.no_grad():
        warm = torch.from_numpy(splits.test[:WINDOW*4].astype(np.float32)).unsqueeze(0).unsqueeze(-1)
        _, diag = model(warm, return_dynamics=True)
        g_mean = float(diag["gain"].mean())
        g_std = float(diag["gain"].std())
    label = controller if ref is None else f"ratio_r{ref}"
    return {"variant": label, "controller": controller, "ref": ref if ref is not None else 0.0,
            "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_hend": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam, "gain_mean": g_mean, "gain_std": g_std,
            "wall_s": round(time.time() - t0, 1)}


def save(rows, name):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time(); rows = []
    for (ctrl, ref) in VARIANTS:
        for seed in SEEDS:
            r = run_one(ctrl, ref, seed)
            print(f"  {r['variant']:>10s} s{seed} | mse={r['test_mse']:.3e} "
                  f"| h_end={r['auto_rmse_hend']:.3f} | lam={r['lambda_max']:+.4f} "
                  f"| gain={r['gain_mean']:.2f}+/-{r['gain_std']:.2f} | {r['wall_s']}s",
                  flush=True)
            rows.append(r)
            save(rows, "phase15_raw")  # save incremental
    print("\n=== Final (mean MSE +/- std, n=6) ===")
    for (ctrl, ref) in VARIANTS:
        label = ctrl if ref is None else f"ratio_r{ref}"
        sub = [r for r in rows if r["variant"] == label]
        mses = [r["test_mse"] for r in sub]
        gains = [r["gain_mean"] for r in sub]
        lams = [r["lambda_max"] for r in sub]
        print(f"  {label:>10s}: mse={np.mean(mses):.3e}+/-{np.std(mses):.3e} "
              f"| gain={np.mean(gains):.2f} | lam={np.mean(lams):+.4f}")
    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
