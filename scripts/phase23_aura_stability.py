"""Phase 23 - AURA stability sweep on Phase 22 data (multi-pathology ECG).

Phase 22 showed AURA-fixed is BIMODAL on this dataset:
  seed 1: h100=2.21   seed 2: h100=2.19   seed 3: h100=0.78  (!)
  seed 4: h100=2.11   seed 5: h100=0.78  (!)
When it converges, 0.78 BEATS PatchTST (0.98). Phase 22 config used
rho=1.3, g0=1.2, alpha=1 => effective recurrent gain ~1.56. Too aggressive.

Phase 23 sweeps 5 configs x 5 seeds to find the stability knee:
  - baseline:   phase22 defaults (rho=1.3, g0=1.2, lr=1e-3, clip=1.0)
  - rho_low:    spectral_scale=1.05 (still unstable, mildly)
  - rho_mid:    spectral_scale=1.15
  - lr_low:     learning_rate=3e-4 (slower descent in unstable basin)
  - combo:      rho=1.1, g0=1.0, lr=3e-4, clip=0.5 (full stabilization)

Only AURA-fixed (skip entropy, skip Transformers - we know those from Phase 22).
Metric: crash_rate = fraction seeds with h100 > 1.5, plus median h100 among
non-crashed. Best config minimizes crash_rate and keeps median h100 low.

Runtime: 5 configs * 5 seeds * ~900s = ~6h on T4. Fits one Kaggle session.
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

OUT = pathlib.Path("/kaggle/working/phase23") if ON_KAGGLE else pathlib.Path("results/phase23")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "ecg_multipatho"
SEEDS = tuple(range(1, 6))
CRASH_THRESHOLD = 1.5  # h100 above this = failed training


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


# Variant specs: name -> dict of Config overrides
VARIANTS = {
    "baseline":   dict(v2_spectral_scale=1.30, v2_initial_gain=1.2, learning_rate=1e-3, grad_clip=1.0),
    "rho_low":    dict(v2_spectral_scale=1.05, v2_initial_gain=1.2, learning_rate=1e-3, grad_clip=1.0),
    "rho_mid":    dict(v2_spectral_scale=1.15, v2_initial_gain=1.2, learning_rate=1e-3, grad_clip=1.0),
    "lr_low":     dict(v2_spectral_scale=1.30, v2_initial_gain=1.2, learning_rate=3e-4, grad_clip=1.0),
    "combo":      dict(v2_spectral_scale=1.10, v2_initial_gain=1.0, learning_rate=3e-4, grad_clip=0.5),
}


def run_one(variant: str, seed: int) -> dict:
    t0 = time.time()
    overrides = VARIANTS[variant]
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=TASK, controller="fixed",
                 **overrides)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg)
    model, _ = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window,
                                cfg.autonomous_horizon, cfg.device,
                                n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    h100 = float(curve["per_horizon_rmse"][-1])
    return {
        "variant": variant, "seed": seed,
        "spectral_scale": overrides["v2_spectral_scale"],
        "initial_gain": overrides["v2_initial_gain"],
        "learning_rate": overrides["learning_rate"],
        "grad_clip": overrides["grad_clip"],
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

        for variant in VARIANTS:
            tee(f"\n--- variant {variant} ---")
            for seed in SEEDS:
                try:
                    r = run_one(variant, seed)
                except Exception as e:
                    r = {"variant": variant, "seed": seed, "auto_rmse_h100": float("nan"),
                         "crashed": 1, "error": str(e), "wall_s": 0.0}
                rows.append(r)
                tee(f"  {variant:>10s} s{seed:2d} | h100={r.get('auto_rmse_h100', float('nan')):.3f} "
                    f"| lam={r.get('lambda_max', float('nan')):+.4f} "
                    f"| crashed={r.get('crashed', 1)} | {r.get('wall_s', 0.0):.1f}s")

        # Write CSV
        csv_path = OUT / "phase23_raw.csv"
        cols = ["variant","seed","spectral_scale","initial_gain","learning_rate",
                "grad_clip","test_mse","auto_rmse_h100","lambda_max","crashed","wall_s"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        tee(f"\nwrote {csv_path}")

        # Summary per variant
        tee("\n=== SUMMARY per variant (lower h100 = better; crash_rate 0 = stable) ===")
        for variant in VARIANTS:
            vs = [r for r in rows if r["variant"] == variant]
            h100s = [r["auto_rmse_h100"] for r in vs if not np.isnan(r.get("auto_rmse_h100", float("nan")))]
            crashes = sum(r.get("crashed", 1) for r in vs)
            good = [h for h in h100s if h <= CRASH_THRESHOLD]
            all_median = float(np.median(h100s)) if h100s else float("nan")
            good_median = float(np.median(good)) if good else float("nan")
            tee(f"  {variant:>10s} | crashed {crashes}/{len(vs)} "
                f"| median(all)={all_median:.3f} | median(non-crashed)={good_median:.3f}")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
