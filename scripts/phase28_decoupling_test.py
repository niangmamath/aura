"""Phase 28 - Test the decoupling hypothesis: is Spearman(test_mse, h100) really
different for AURA vs Transformer and classical RNN baselines?

PHASE 27 FINDING (20 AURA seeds). Spearman(test_mse, h100) = -0.32 for AURA
on multi-pathology ECG. One-step MSE is a NEGATIVE predictor of autonomous
h100. We hypothesize this is distinctive to AURA's chaotic regime (rho>1)
and that classical baselines (Transformers, GRU) have positive and much
higher correlations - their one-step and long-horizon errors covary.

PHASE 28 GOAL. Validate (or kill) the decoupling claim by measuring
Spearman(test_mse, h100) across baselines under the SAME data pipeline.

DESIGN. On ecg_multipatho, 10 seeds per model:
  - PatchTST, Informer, Autoformer   (Transformer family, via neuralforecast)
  - GRU, VanillaRNN                    (classical recurrent)
  - ESN                                 (chaotic reservoir baseline)
For each seed, compute test_mse (one-step first-horizon MSE across 32
rolling starts) and h100 (autonomous rollout RMSE at horizon 100).
Then Spearman(test_mse, h100) per model.

If AURA's -0.32 is distinctive (other models have |rho| > 0.6 and positive),
the decoupling is real and is a paper-level finding.

BUDGET. ~2.5h on T4.
"""
from __future__ import annotations
import os, sys, pathlib, time, csv, math, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import torch

ON_KAGGLE = pathlib.Path("/kaggle/working").exists()
HAS_GPU = torch.cuda.is_available()
NF_ACCEL = "gpu" if HAS_GPU else "cpu"

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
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

OUT = pathlib.Path("/kaggle/working/phase28") if ON_KAGGLE else pathlib.Path("results/phase28")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "ecg_multipatho"
SEEDS = tuple(range(1, 11))   # 10 seeds per model
INPUT = 64
H = 100

LOCAL_MODELS = ("gru", "rnn", "esn")
NF_MODELS = ("PatchTST", "Informer", "Autoformer")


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


# ---------------------------------------------------------------------------
# Local recurrent / reservoir baselines (GRU, RNN, ESN) via src/models.py
# ---------------------------------------------------------------------------

def run_local(model_name: str, seed: int) -> dict:
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=TASK)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model(model_name, cfg)
    model, _ = train_model(model, tr, va, cfg, verbose=False)
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window,
                                cfg.autonomous_horizon, cfg.device,
                                n_starts=32, rng=np.random.default_rng(seed))
    h100 = float(curve["per_horizon_rmse"][-1])
    return {"model": model_name.upper(), "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h100": h100,
            "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Transformer baselines via neuralforecast
# ---------------------------------------------------------------------------

def _to_nf_frame(series: np.ndarray, uid: str):
    return pd.DataFrame({
        "unique_id": uid,
        "ds": pd.date_range("2020-01-01", periods=len(series), freq="h"),
        "y": series.astype(np.float32),
    })


def build_nf_model(name: str, seed: int):
    common = dict(h=H, input_size=INPUT, max_steps=200,
                  scaler_type="standard", random_seed=seed,
                  accelerator=NF_ACCEL, devices=1,
                  enable_progress_bar=False, logger=False,
                  enable_model_summary=False)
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


def run_transformer(name: str, seed: int) -> dict:
    """Train an NF transformer and compute BOTH test_mse (1-step) and h100.

    test_mse definition : across 32 rolling test starts, take pred[:, 0] -
    target[0] residuals, average squared. This is apples-to-apples with
    one_step_metrics for local models.
    """
    if not HAVE_NF:
        raise RuntimeError("neuralforecast unavailable")
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = Config(task=TASK)
    series = get_series(cfg); splits = chronological_split(series, cfg)
    train = np.concatenate([splits.train, splits.val]).astype(np.float32)
    df = _to_nf_frame(train, uid="series")

    model = build_nf_model(name, seed=seed)
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=df)

    test = splits.test.astype(np.float32)
    if len(test) < INPUT + H:
        raise RuntimeError(f"test too short: {len(test)}")
    starts = np.linspace(0, len(test) - INPUT - H, 32, dtype=int)
    horizon_errs = []
    one_step_errs = []
    for s in starts:
        ctx = test[s : s + INPUT]
        tgt = test[s + INPUT : s + INPUT + H]
        hist = _to_nf_frame(np.concatenate([train, ctx]), uid="series")
        pred = nf.predict(df=hist)[name].to_numpy()
        horizon_errs.append(float(np.sqrt(np.mean((pred - tgt) ** 2))))
        one_step_errs.append(float((pred[0] - tgt[0]) ** 2))

    return {"model": name, "seed": seed,
            "test_mse": float(np.mean(one_step_errs)),
            "auto_rmse_h100": float(np.mean(horizon_errs)),
            "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Spearman (no scipy dependency)
# ---------------------------------------------------------------------------

def _rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x)
    rk = np.empty_like(order, dtype=float)
    rk[order] = np.arange(len(x), dtype=float)
    # average ties
    vals, idx, inv, cnt = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
    for v, c in zip(vals, cnt):
        if c > 1:
            mask = x == v
            rk[mask] = rk[mask].mean()
    return rk


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3: return float("nan"), 0
    rx, ry = _rank(x), _rank(y)
    rxm, rym = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((rxm**2).sum()) * float((rym**2).sum()) + 1e-12)
    rho = float((rxm * rym).sum() / den) if den > 0 else 0.0
    return rho, len(x)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.time()
    rows: list[dict] = []
    log_path = OUT / "run.log"
    with open(log_path, "w") as log:
        def tee(msg: str) -> None:
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()

        tee(f"=== Phase 28 — decoupling test ({len(SEEDS)} seeds per model) ===")
        tee(f"  local  : {LOCAL_MODELS}")
        tee(f"  NF     : {NF_MODELS if HAVE_NF else '(unavailable)'}\n")

        for m in LOCAL_MODELS:
            tee(f"--- {m.upper()} ---")
            for s in SEEDS:
                try:
                    r = run_local(m, s)
                except Exception as e:
                    r = {"model": m.upper(), "seed": s,
                         "test_mse": float("nan"),
                         "auto_rmse_h100": float("nan"),
                         "error": str(e), "wall_s": 0.0}
                rows.append(r)
                tee(f"  {r['model']:>11s} s{s:2d} | test_mse={r['test_mse']:.4f} "
                    f"| h100={r['auto_rmse_h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        if HAVE_NF:
            for m in NF_MODELS:
                tee(f"\n--- {m} ---")
                for s in SEEDS:
                    try:
                        r = run_transformer(m, s)
                    except Exception as e:
                        r = {"model": m, "seed": s,
                             "test_mse": float("nan"),
                             "auto_rmse_h100": float("nan"),
                             "error": str(e), "wall_s": 0.0}
                    rows.append(r)
                    tee(f"  {r['model']:>11s} s{s:2d} | test_mse={r['test_mse']:.4f} "
                        f"| h100={r['auto_rmse_h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        # ---- write per-seed CSV ----
        cols = ["model","seed","test_mse","auto_rmse_h100","wall_s","error"]
        with open(OUT / "phase28_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        tee(f"\nwrote {OUT/'phase28_per_seed.csv'}")

        # ---- Spearman per model + AURA reference ----
        tee("\n" + "=" * 70)
        tee("Spearman(test_mse, h100) per model  — AURA ref = -0.32 (from Phase 27)")
        tee("=" * 70)
        tee(f"{'model':>11s} | {'n':>3s} | {'rho':>7s} | "
            f"{'mean(test_mse)':>14s} | {'mean(h100)':>11s}")
        all_models = list(LOCAL_MODELS) + (list(NF_MODELS) if HAVE_NF else [])
        summary_rows = []
        for m in all_models:
            name = m.upper() if m in LOCAL_MODELS else m
            vs = [r for r in rows if r["model"] == name]
            ms = np.array([r["test_mse"] for r in vs], float)
            hs = np.array([r["auto_rmse_h100"] for r in vs], float)
            rho, n = spearman(ms, hs)
            mean_mse = float(np.nanmean(ms)) if len(ms) else float("nan")
            mean_h100 = float(np.nanmean(hs)) if len(hs) else float("nan")
            tee(f"{name:>11s} | {n:>3d} | {rho:+7.3f} | "
                f"{mean_mse:14.4f} | {mean_h100:11.3f}")
            summary_rows.append({"model": name, "n": n, "spearman_mse_h100": rho,
                                 "mean_test_mse": mean_mse, "mean_h100": mean_h100})

        # pull AURA from Phase 26
        p26_path = pathlib.Path(__file__).resolve().parents[1] / "results" / "phase26" / "phase26_per_seed.csv"
        if p26_path.exists():
            p26 = list(csv.DictReader(open(p26_path)))
            ms = np.array([float(r["test_mse"]) for r in p26], float)
            hs = np.array([float(r["auto_rmse_h100"]) for r in p26], float)
            rho, n = spearman(ms, hs)
            tee(f"{'AURA(P26)':>11s} | {n:>3d} | {rho:+7.3f} | "
                f"{float(np.nanmean(ms)):14.4f} | {float(np.nanmean(hs)):11.3f}  (from Phase 26)")
            summary_rows.append({"model": "AURA", "n": n, "spearman_mse_h100": rho,
                                 "mean_test_mse": float(np.nanmean(ms)),
                                 "mean_h100": float(np.nanmean(hs))})

        with open(OUT / "phase28_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model","n","spearman_mse_h100","mean_test_mse","mean_h100"])
            w.writeheader(); w.writerows(summary_rows)
        tee(f"\nwrote {OUT/'phase28_summary.csv'}")

        # ---- Verdict ----
        tee("\n" + "=" * 70)
        tee("Decoupling verdict")
        tee("=" * 70)
        aura_rho = next((r["spearman_mse_h100"] for r in summary_rows if r["model"]=="AURA"), None)
        if aura_rho is None:
            tee("  AURA Phase 26 data missing — cannot compare")
        else:
            others = [r for r in summary_rows if r["model"] != "AURA"]
            higher_than_aura = [r for r in others if r["spearman_mse_h100"] > aura_rho + 0.5]
            tee(f"  AURA Spearman = {aura_rho:+.3f}")
            for r in others:
                diff = r["spearman_mse_h100"] - aura_rho
                tee(f"  {r['model']:>11s} = {r['spearman_mse_h100']:+.3f}  (AURA {diff:+.3f})")
            if len(higher_than_aura) >= len(others) - 1:
                tee("\n  VERDICT: AURA's low/negative test_mse<->h100 correlation IS distinctive.")
                tee("           Decoupling hypothesis CONFIRMED.")
            elif len(higher_than_aura) == 0:
                tee("\n  VERDICT: all models have similar low correlation. NO decoupling story.")
                tee("           This is a property of the DATA, not of AURA.")
            else:
                tee("\n  VERDICT: partial separation. Report case-by-case.")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
