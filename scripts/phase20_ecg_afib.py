"""Phase 20 - ECG AFib niche (Axe 4 roadmap).

Hypothese : AURA echoue sur NAB (ruptures sparses, Phase 18) et sur ETT
(quasi-periodique, Phase 13), mais devrait briller sur une non-stat
STRUCTUREE et RECURRENTE reelle. MIT-BIH AFib record 04015 (10 min @ 100 Hz,
60000 pts) contient 6 transitions naturelles N <-> AFib : exactement le profil
du regime_switch synthetique, mais sur signal physiologique.

Protocole miroir de Phase 18 (AURA fixed vs entropy) + Phase 19bis
(PatchTST, Informer, Autoformer, meme setup auto-regressif).

Budget : 2 AURA + 3 Transformers x 5 seeds = 25 runs, estime ~2h CPU.
Si signal favorable : extension n=10 (Phase 20bis).
"""
from __future__ import annotations
import os, sys, pathlib, time, csv, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import torch

# Kaggle: /kaggle/working is the only persisted writable dir.
ON_KAGGLE = pathlib.Path("/kaggle/working").exists()
HAS_GPU = torch.cuda.is_available()
NF_ACCEL = "gpu" if HAS_GPU else "cpu"

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model
from src.training import train_model

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import PatchTST, Informer, Autoformer
    import pandas as pd
    HAVE_NF = True
except Exception:
    HAVE_NF = False

OUT = pathlib.Path("/kaggle/working/phase20") if ON_KAGGLE else pathlib.Path("results/phase20")
OUT.mkdir(parents=True, exist_ok=True)


def ensure_ecg_data() -> None:
    """Auto-download MIT-BIH afdb record 04015 if missing (needed on Kaggle)."""
    root = pathlib.Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "ecg_afib_04015.csv"
    if csv_path.exists():
        return
    print(f"[data] {csv_path} missing, downloading via wfdb...", flush=True)
    sys.path.insert(0, str(root / "scripts"))
    import download_physionet_afib as dl
    dl.DATA = root / "data"
    dl.DATA.mkdir(exist_ok=True)
    dl.main()


ensure_ecg_data()

TASK = "ecg_afib"
AURA_CONTROLLERS = ("fixed", "entropy")
TRANSFORMERS = ("PatchTST", "Informer", "Autoformer")
SEEDS = tuple(range(1, 6))  # n=5 initial
INPUT = 64
H = 100


# ---------- AURA ----------
def run_aura(controller: str, seed: int) -> dict:
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=TASK, controller=controller,
                 v2_spectral_scale=1.3)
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
    return {"task": TASK, "model": f"AURA-{controller}", "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h100": float(curve["per_horizon_rmse"][-1]),
            "lambda_max": lam,
            "wall_s": round(time.time() - t0, 1)}


# ---------- Transformers ----------
def build_nf_model(name: str, seed: int):
    # devices=1 forces single-GPU (avoids NCCL DDP timeout on Kaggle T4x2).
    common = dict(h=H, input_size=INPUT, max_steps=200,
                  scaler_type="standard", random_seed=seed,
                  accelerator=NF_ACCEL, devices=1,
                  enable_progress_bar=False,
                  logger=False, enable_model_summary=False)
    if name == "PatchTST":
        return PatchTST(**common, hidden_size=16, patch_len=16, stride=8,
                        n_heads=4, encoder_layers=2)
    if name == "Informer":
        return Informer(**common, hidden_size=16, n_head=2,
                        encoder_layers=2, decoder_layers=1)
    if name == "Autoformer":
        return Autoformer(**common, hidden_size=16, n_head=2,
                          encoder_layers=2, decoder_layers=1)
    raise ValueError(name)


def to_nf_frame(series: np.ndarray, uid: str):
    import pandas as pd
    return pd.DataFrame({
        "unique_id": uid,
        "ds": pd.date_range("2020-01-01", periods=len(series), freq="h"),
        "y": series.astype(np.float32),
    })


def run_transformer(name: str, seed: int) -> dict:
    if not HAVE_NF:
        raise RuntimeError("neuralforecast not installed")
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = Config(task=TASK)
    series = get_series(cfg); splits = chronological_split(series, cfg)
    train = np.concatenate([splits.train, splits.val]).astype(np.float32)
    df = to_nf_frame(train, uid="series")

    model = build_nf_model(name, seed=seed)
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=df)

    test = splits.test.astype(np.float32)
    if len(test) < INPUT + H:
        raise RuntimeError(f"test too short: {len(test)}")
    starts = np.linspace(0, len(test) - INPUT - H, 32, dtype=int)
    errs = []
    for s in starts:
        ctx = test[s : s + INPUT]
        tgt = test[s + INPUT : s + INPUT + H]
        hist = to_nf_frame(np.concatenate([train, ctx]), uid="series")
        pred = nf.predict(df=hist)[name].to_numpy()
        errs.append(float(np.sqrt(np.mean((pred - tgt) ** 2))))
    rmse100 = float(np.mean(errs))
    return {"task": TASK, "model": name, "seed": seed,
            "test_mse": float("nan"),
            "auto_rmse_h100": rmse100,
            "lambda_max": float("nan"),
            "wall_s": round(time.time() - t0, 1)}


FIELDS = ["task", "model", "seed", "test_mse", "auto_rmse_h100",
          "lambda_max", "wall_s", "error"]


def save(rows):
    with (OUT / "phase20_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def welch(a, b):
    from math import sqrt, erf
    a, b = np.array(a), np.array(b)
    mdiff = a.mean() - b.mean()
    if len(a) < 2 or len(b) < 2:
        return mdiff, float("nan"), float("nan"), float("nan")
    se = sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    t = mdiff / (se + 1e-12)
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1))/2 + 1e-12)
    d = mdiff / sp
    p = 0.5 * (1 - erf(abs(t) / sqrt(2)))
    return mdiff, t, d, p


def main() -> None:
    t0 = time.time(); rows = []

    # AURA
    for ctrl in AURA_CONTROLLERS:
        for seed in SEEDS:
            try:
                r = run_aura(ctrl, seed)
            except Exception as e:
                r = {"task": TASK, "model": f"AURA-{ctrl}", "seed": seed,
                     "auto_rmse_h100": float("nan"),
                     "wall_s": round(time.time() - t0, 1),
                     "error": f"{type(e).__name__}: {e}"[:200]}
            err = r.get("error", "")
            print(f"  AURA-{ctrl:>7s} s{seed:2d} | h100={r['auto_rmse_h100']:.3f} "
                  f"| lam={r.get('lambda_max', float('nan')):+.4f} | {r['wall_s']}s"
                  f"{' | ERR: ' + err if err else ''}", flush=True)
            rows.append(r); save(rows)

    # Transformers
    if HAVE_NF:
        for name in TRANSFORMERS:
            for seed in SEEDS:
                try:
                    r = run_transformer(name, seed)
                except Exception as e:
                    r = {"task": TASK, "model": name, "seed": seed,
                         "auto_rmse_h100": float("nan"),
                         "wall_s": round(time.time() - t0, 1),
                         "error": f"{type(e).__name__}: {e}"[:200]}
                err = r.get("error", "")
                print(f"  {name:>11s} s{seed:2d} | h100={r['auto_rmse_h100']:.3f} "
                      f"| {r['wall_s']}s"
                      f"{' | ERR: ' + err if err else ''}", flush=True)
                rows.append(r); save(rows)
    else:
        print("[skip] neuralforecast unavailable, Transformers not run", flush=True)

    # Welch tests
    print("\n=== Welch (one-sided, X > AURA-entropy, lower RMSE wins) ===")
    aura_ent = [r["auto_rmse_h100"] for r in rows
                if r["model"] == "AURA-entropy" and not np.isnan(r["auto_rmse_h100"])]
    for name in ["AURA-fixed"] + list(TRANSFORMERS):
        xs = [r["auto_rmse_h100"] for r in rows
              if r["model"] == name and not np.isnan(r["auto_rmse_h100"])]
        if not xs or not aura_ent:
            continue
        md, t, d, p = welch(xs, aura_ent)
        verdict = "AURA-entropy WINS" if md > 0 and p < 0.05 else (
            "AURA-entropy trend" if md > 0 else "X better")
        print(f"  {name:>11s}: mean={np.mean(xs):.3f}  vs  AURA-ent={np.mean(aura_ent):.3f}  "
              f"Delta={md:+.3f} d={d:+.2f} p={p:.4f} | {verdict}")

    print(f"\nTOTAL : {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
