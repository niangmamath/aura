"""Phase 24 - 2x2 ablation: controller (off/on) x GTF (off/on) on Phase 22 data.

Phase 22 showed AURA on multi-pathology ECG is BIMODAL (3/5 seeds crash,
2/5 converge to h100=0.78, beating PatchTST 0.98). Phase 23 confirmed the
baseline config is the right basin and that reducing rho stabilizes at
the cost of the AURA advantage. Hypothesis for Phase 24: Generalized
Teacher Forcing (Hess 2023, arXiv 2306.04406) anchors the chaotic
trajectory to a basin coherent with labels, turning the 3 crashes into
5 stable runs at ~0.78, without sacrificing the AURA advantage.

2x2 design, 5 seeds per cell = 20 runs total on the Phase 22 baseline
config (rho=1.30, g0=1.2, lr=1e-3, clip=1.0, 20 epochs):
  (fixed,     gtf=0.0)  - pure AURA baseline, replicates Phase 22
  (fixed,     gtf=0.3)  - GTF anchor only, no adaptive gain
  (novelty,   gtf=0.0)  - adaptive gain only, standard AURA
  (novelty,   gtf=0.3)  - full AURA + GTF

Primary metric: crash_rate = fraction of seeds with h100 > 1.5.
Secondary:     median(h100) among non-crashed seeds, lambda_max.

Runtime: 20 runs * ~780s = ~4.3h on T4.
"""
from __future__ import annotations
import os, sys, pathlib, time, csv, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import torch

ON_KAGGLE = pathlib.Path("/kaggle/working").exists()
HAS_GPU = torch.cuda.is_available()

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model
from src.training import train_model

OUT = pathlib.Path("/kaggle/working/phase24") if ON_KAGGLE else pathlib.Path("results/phase24")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "ecg_multipatho"
SEEDS = tuple(range(1, 6))
CRASH_THRESHOLD = 1.5

# Baseline Phase 22 config (the basin where AURA can beat PatchTST)
BASE = dict(v2_spectral_scale=1.30, v2_initial_gain=1.2,
            learning_rate=1e-3, grad_clip=1.0)

# 2x2 ablation grid
CELLS = [
    # (name,                        controller, gtf_alpha)
    ("ctrl_off_gtf_off",            "fixed",    0.0),
    ("ctrl_off_gtf_on",             "fixed",    0.3),
    ("ctrl_on_gtf_off",             "novelty",  0.0),
    ("ctrl_on_gtf_on",              "novelty",  0.3),
]


def ensure_data() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "ecg_multipatho.csv"
    if csv_path.exists():
        return
    print(f"[data] {csv_path} missing, downloading multi-patho ECG...", flush=True)
    sys.path.insert(0, str(root / "scripts"))
    import download_ecg_multipatho as dl
    dl.DATA = root / "data"
    dl.DATA.mkdir(exist_ok=True)
    dl.main()


ensure_data()


def run_one(name: str, controller: str, gtf_alpha: float, seed: int) -> dict:
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=TASK,
                 controller=controller, **BASE)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model, _ = train_model(model, tr, va, cfg, verbose=False, gtf_alpha=gtf_alpha)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window,
                                cfg.autonomous_horizon, cfg.device,
                                n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    h100 = float(curve["per_horizon_rmse"][-1])
    return {
        "cell": name, "controller": controller, "gtf_alpha": gtf_alpha, "seed": seed,
        "test_mse": one_step["mse"],
        "auto_rmse_h100": h100,
        "lambda_max": lam,
        "crashed": int(h100 > CRASH_THRESHOLD),
        "wall_s": time.time() - t0,
    }


def main() -> None:
    t_all = time.time()
    rows: list[dict] = []
    log_path = OUT / "run.log"
    with open(log_path, "w") as log:
        def tee(msg: str) -> None:
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()

        for name, controller, gtf in CELLS:
            tee(f"\n--- cell {name} (controller={controller}, gtf_alpha={gtf}) ---")
            for seed in SEEDS:
                try:
                    r = run_one(name, controller, gtf, seed)
                except Exception as e:
                    r = {"cell": name, "controller": controller, "gtf_alpha": gtf,
                         "seed": seed, "auto_rmse_h100": float("nan"),
                         "lambda_max": float("nan"),
                         "crashed": 1, "error": str(e), "wall_s": 0.0}
                rows.append(r)
                tee(f"  {name:>20s} s{seed:2d} | h100={r.get('auto_rmse_h100', float('nan')):.3f} "
                    f"| lam={r.get('lambda_max', float('nan')):+.4f} "
                    f"| crashed={r.get('crashed', 1)} | {r.get('wall_s', 0.0):.1f}s")

        csv_path = OUT / "phase24_raw.csv"
        cols = ["cell","controller","gtf_alpha","seed",
                "test_mse","auto_rmse_h100","lambda_max","crashed","wall_s"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        tee(f"\nwrote {csv_path}")

        tee("\n=== SUMMARY per cell (lower h100 = better; crash_rate 0 = stable) ===")
        for name, controller, gtf in CELLS:
            vs = [r for r in rows if r["cell"] == name]
            h100s = [r["auto_rmse_h100"] for r in vs
                     if not np.isnan(r.get("auto_rmse_h100", float("nan")))]
            crashes = sum(r.get("crashed", 1) for r in vs)
            good = [h for h in h100s if h <= CRASH_THRESHOLD]
            all_median = float(np.median(h100s)) if h100s else float("nan")
            good_median = float(np.median(good)) if good else float("nan")
            tee(f"  {name:>20s} | crashed {crashes}/{len(vs)} "
                f"| median(all)={all_median:.3f} | median(non-crashed)={good_median:.3f}")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
