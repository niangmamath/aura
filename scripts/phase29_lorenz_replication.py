"""Phase 29 - Replicate the AURA left-tail-heavy h100 finding on Lorenz-63.

PHASE 28 REANALYSIS (ecg_multipatho).
  AURA  (n=20): h100 min=0.461, median=1.36, std=0.58, skew~0, 35% beat PatchTST.
  GRU   (n=10): h100 min=1.04,  median=1.41, std=0.42, skew=+1.6, 0%  beat PatchTST.
  Medians indistinguishable (MW p=0.58) but AURA's left tail is significantly
  lower (MW bot-5 one-sided p=0.004) and variance is significantly higher
  (Levene p=0.047). AURA converts high inter-seed variance into globally-best
  solutions a stable recurrent cannot reach.

PHASE 29 GOAL. Test whether this "left-heavy h100 distribution" replicates on
a second chaotic benchmark (Lorenz-63 x-coordinate). If it does, the finding
is an architectural property of AURA, not a quirk of ecg_multipatho.

DESIGN.
  Task:   lorenz (built-in chaotic generator, autonomous_horizon=100)
  Models: AURA v2 (15 seeds), GRU (20 seeds), PatchTST (10 seeds anchor)
  Metric: h100 = autonomous rollout RMSE at horizon 100, mean over 32 starts
  + test_mse (one-step first-horizon MSE) for consistency with Phase 28.

ANALYSIS. For AURA vs GRU on Lorenz, compute:
  min / p10 / median / p90 / max / mean / std / skew / kurtosis
  Mann-Whitney (median), Levene (variance), KS (distribution)
  one-sided MW on best-5 seeds
  P(min of K seeds < PatchTST) for K in {1,3,5,10}

VERDICT.
  REPLICATED : AURA best-5 < GRU best-5 (MW one-sided p<0.05) AND AURA var > GRU var
  PARTIAL    : one of the two but not both
  FAILED     : neither

BUDGET. ~3.5h on T4 (AURA ~800s/seed x 15 + GRU 33s x 20 + PatchTST 4s x 10).
"""
from __future__ import annotations
import os, sys, pathlib, time, csv, math, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch import nn

ON_KAGGLE = pathlib.Path("/kaggle/working").exists()
HAS_GPU = torch.cuda.is_available()
NF_ACCEL = "gpu" if HAS_GPU else "cpu"

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import PatchTST
    import pandas as pd
    HAVE_NF = True
except Exception:
    HAVE_NF = False

OUT = pathlib.Path("/kaggle/working/phase29") if ON_KAGGLE else pathlib.Path("results/phase29")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "lorenz"
AURA_SEEDS     = tuple(range(1, 16))   # 15 seeds
GRU_SEEDS      = tuple(range(1, 21))   # 20 seeds
PATCHTST_SEEDS = tuple(range(1, 11))   # 10 seeds anchor
INPUT = 64
H = 100

AURA_BASE = dict(v2_spectral_scale=1.30, v2_initial_gain=1.2,
                 learning_rate=1e-3, grad_clip=1.0)


# ---------------------------------------------------------------------------
# Local recurrent training (AURA v2, GRU)
# ---------------------------------------------------------------------------

def _full_mse(model, loader, device):
    model.eval(); total_sq = 0.0; total_n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            total_sq += float(((pred - yb) ** 2).sum().item())
            total_n  += int(yb.numel())
    return total_sq / max(1, total_n)


def train_local(model_name: str, seed: int, cfg: Config) -> dict:
    t0 = time.time()
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model(model_name, cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()
    best_val = float("inf"); best_state = None; patience = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, yb in tr:
            xb = xb.to(cfg.device); yb = yb.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb); loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        val_mean = _full_mse(model, va, cfg.device)
        if val_mean < best_val - 1e-8:
            best_val = val_mean
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window,
                                cfg.autonomous_horizon, cfg.device,
                                n_starts=32, rng=np.random.default_rng(seed))
    h100 = float(curve["per_horizon_rmse"][-1])
    return {"seed": seed, "test_mse": one_step["mse"],
            "auto_rmse_h100": h100, "wall_s": round(time.time() - t0, 1)}


def run_aura(seed: int) -> dict:
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=TASK,
                 controller="fixed", **AURA_BASE)
    r = train_local("aura_v2", seed, cfg)
    r["model"] = "AURA"; return r


def run_gru(seed: int) -> dict:
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=TASK)
    r = train_local("gru", seed, cfg)
    r["model"] = "GRU"; return r


# ---------------------------------------------------------------------------
# PatchTST anchor via neuralforecast
# ---------------------------------------------------------------------------

def _to_nf_frame(series: np.ndarray, uid: str):
    return pd.DataFrame({
        "unique_id": uid,
        "ds": pd.date_range("2020-01-01", periods=len(series), freq="h"),
        "y": series.astype(np.float32),
    })


def run_patchtst(seed: int) -> dict:
    if not HAVE_NF:
        raise RuntimeError("neuralforecast unavailable")
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = Config(task=TASK)
    series = get_series(cfg); splits = chronological_split(series, cfg)
    train = np.concatenate([splits.train, splits.val]).astype(np.float32)
    df = _to_nf_frame(train, uid="series")

    model = PatchTST(h=H, input_size=INPUT, max_steps=200,
                     scaler_type="standard", random_seed=seed,
                     accelerator=NF_ACCEL, devices=1,
                     enable_progress_bar=False, logger=False,
                     enable_model_summary=False,
                     hidden_size=16, patch_len=16, stride=8,
                     n_heads=4, encoder_layers=2)
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=df)

    test = splits.test.astype(np.float32)
    if len(test) < INPUT + H:
        raise RuntimeError(f"test too short: {len(test)}")
    starts = np.linspace(0, len(test) - INPUT - H, 32, dtype=int)
    horizon_errs = []; one_step_errs = []
    for s in starts:
        ctx = test[s : s + INPUT]
        tgt = test[s + INPUT : s + INPUT + H]
        hist = _to_nf_frame(np.concatenate([train, ctx]), uid="series")
        pred = nf.predict(df=hist)["PatchTST"].to_numpy()
        horizon_errs.append(float(np.sqrt(np.mean((pred - tgt) ** 2))))
        one_step_errs.append(float((pred[0] - tgt[0]) ** 2))

    return {"model": "PatchTST", "seed": seed,
            "test_mse": float(np.mean(one_step_errs)),
            "auto_rmse_h100": float(np.mean(horizon_errs)),
            "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Lightweight stats (no scipy)
# ---------------------------------------------------------------------------

def _rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    rk = np.empty_like(order, dtype=float)
    rk[order] = np.arange(1, len(x) + 1, dtype=float)
    # average ties
    vals, cnt = np.unique(x, return_counts=True)
    for v, c in zip(vals, cnt):
        if c > 1:
            mask = x == v
            rk[mask] = rk[mask].mean()
    return rk


def mann_whitney_one_sided_less(a, b):
    """H1: a tends to be smaller than b. Returns U-statistic and normal-approx p."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    combined = np.concatenate([a, b])
    rk = _rank(combined)
    R1 = float(rk[:n1].sum())
    U1 = R1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = (U1 - mu) / sigma if sigma > 0 else 0.0
    # one-sided less: smaller U => smaller a => reject
    from math import erf
    p = 0.5 * (1 + erf(z / math.sqrt(2)))
    return U1, p


def levene_test(a, b):
    """Brown-Forsythe variant (median-centered). Returns W and approx p via F-dist."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    za = np.abs(a - np.median(a)); zb = np.abs(b - np.median(b))
    z_all = np.concatenate([za, zb])
    k = 2; n = len(z_all); ni = np.array([len(a), len(b)], float)
    z_bar = z_all.mean()
    z_group_means = np.array([za.mean(), zb.mean()])
    num = ((n - k) / (k - 1)) * float(np.sum(ni * (z_group_means - z_bar) ** 2))
    denom = float(np.sum((za - z_group_means[0]) ** 2) + np.sum((zb - z_group_means[1]) ** 2))
    W = num / denom if denom > 0 else float("nan")
    return W


def ks_two_sample(a, b):
    a = np.sort(np.asarray(a, float)); b = np.sort(np.asarray(b, float))
    all_vals = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, all_vals, side="right") / len(a)
    cdf_b = np.searchsorted(b, all_vals, side="right") / len(b)
    D = float(np.max(np.abs(cdf_a - cdf_b)))
    n1, n2 = len(a), len(b)
    en = math.sqrt(n1 * n2 / (n1 + n2))
    # Kolmogorov distribution tail approximation
    lam = (en + 0.12 + 0.11 / en) * D
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * (lam * j) ** 2) for j in range(1, 100))
    return D, max(0.0, min(1.0, p))


def skew_kurt(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); s = x.std(ddof=0)
    if s <= 0: return 0.0, -3.0
    skew = float(np.mean(((x - m) / s) ** 3))
    kurt = float(np.mean(((x - m) / s) ** 4) - 3.0)
    return skew, kurt


def summary(h):
    h = np.asarray(h, float)
    q = np.quantile(h, [0, .1, .25, .5, .75, .9, 1])
    sk, kt = skew_kurt(h)
    return dict(n=len(h), min=q[0], p10=q[1], p25=q[2], med=q[3],
                p75=q[4], p90=q[5], max=q[6],
                mean=float(h.mean()), std=float(h.std(ddof=1)),
                cv=float(h.std(ddof=1) / h.mean()) if h.mean() > 0 else float("nan"),
                skew=sk, kurt=kt)


def p_beat(x, K, thr, n_boot=10000, rng=None):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    hits = 0
    for _ in range(n_boot):
        if rng.choice(x, size=K, replace=True).min() < thr:
            hits += 1
    return hits / n_boot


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

        tee(f"=== Phase 29 — Lorenz replication ===")
        tee(f"  task = {TASK}")
        tee(f"  AURA seeds     = {len(AURA_SEEDS)}")
        tee(f"  GRU seeds      = {len(GRU_SEEDS)}")
        tee(f"  PatchTST seeds = {len(PATCHTST_SEEDS) if HAVE_NF else 0}")
        tee("")

        tee("--- AURA v2 ---")
        for s in AURA_SEEDS:
            try:
                r = run_aura(s)
            except Exception as e:
                r = {"model": "AURA", "seed": s, "test_mse": float("nan"),
                     "auto_rmse_h100": float("nan"), "error": str(e), "wall_s": 0.0}
            rows.append(r)
            tee(f"       AURA s{s:2d} | test_mse={r['test_mse']:.4f} | "
                f"h100={r['auto_rmse_h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        tee("\n--- GRU ---")
        for s in GRU_SEEDS:
            try:
                r = run_gru(s)
            except Exception as e:
                r = {"model": "GRU", "seed": s, "test_mse": float("nan"),
                     "auto_rmse_h100": float("nan"), "error": str(e), "wall_s": 0.0}
            rows.append(r)
            tee(f"        GRU s{s:2d} | test_mse={r['test_mse']:.4f} | "
                f"h100={r['auto_rmse_h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        if HAVE_NF:
            tee("\n--- PatchTST (anchor) ---")
            for s in PATCHTST_SEEDS:
                try:
                    r = run_patchtst(s)
                except Exception as e:
                    r = {"model": "PatchTST", "seed": s, "test_mse": float("nan"),
                         "auto_rmse_h100": float("nan"), "error": str(e), "wall_s": 0.0}
                rows.append(r)
                tee(f"   PatchTST s{s:2d} | test_mse={r['test_mse']:.4f} | "
                    f"h100={r['auto_rmse_h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        # ---- write per-seed CSV ----
        cols = ["model","seed","test_mse","auto_rmse_h100","wall_s","error"]
        with open(OUT / "phase29_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        tee(f"\nwrote {OUT/'phase29_per_seed.csv'}")

        # ---- Distribution analysis AURA vs GRU ----
        tee("\n" + "=" * 70)
        tee("h100 DISTRIBUTION — AURA vs GRU on Lorenz")
        tee("=" * 70)

        def _hs(name):
            return np.array([r["auto_rmse_h100"] for r in rows
                             if r["model"] == name and np.isfinite(r["auto_rmse_h100"])], float)
        aura_h = _hs("AURA"); gru_h = _hs("GRU"); pts_h = _hs("PatchTST") if HAVE_NF else np.array([])

        sA = summary(aura_h); sG = summary(gru_h)
        tee(f"{'stat':>8s} | {'AURA':>10s} | {'GRU':>10s}")
        for k in ["n","min","p10","p25","med","p75","p90","max","mean","std","cv","skew","kurt"]:
            tee(f"{k:>8s} | {sA[k]:>10.3f} | {sG[k]:>10.3f}")

        pt_thr = float(pts_h.mean()) if len(pts_h) else float("nan")
        tee(f"\nPatchTST reference: mean h100 = {pt_thr:.3f} (n={len(pts_h)})")

        # fraction beating PatchTST
        if np.isfinite(pt_thr):
            tee(f"P(h100 < PatchTST_mean): AURA={np.mean(aura_h < pt_thr):.2f}  "
                f"GRU={np.mean(gru_h < pt_thr):.2f}")

        # stat tests
        tee("\n--- statistical tests ---")
        Umed, pmed = mann_whitney_one_sided_less(aura_h, gru_h)
        tee(f"MW one-sided (AURA<GRU full)      : U={Umed:.1f} p={pmed:.4f}")
        bot_k = min(5, len(aura_h) // 2, len(gru_h) // 2)
        a_bot = np.sort(aura_h)[:bot_k]; g_bot = np.sort(gru_h)[:bot_k]
        Ub, pb = mann_whitney_one_sided_less(a_bot, g_bot)
        tee(f"MW one-sided bot-{bot_k} (AURA<GRU tail): U={Ub:.1f} p={pb:.4f}")
        tee(f"  AURA bot-{bot_k} mean = {a_bot.mean():.3f} vs GRU bot-{bot_k} mean = {g_bot.mean():.3f}")
        W = levene_test(aura_h, gru_h)
        tee(f"Levene (variance equality)        : W={W:.3f}")
        D, pks = ks_two_sample(aura_h, gru_h)
        tee(f"KS 2-sample                       : D={D:.3f} p={pks:.4f}")

        # best-K practical
        tee("\n--- P(min of K seeds < PatchTST) ---")
        rng = np.random.default_rng(42)
        if np.isfinite(pt_thr):
            for K in [1, 3, 5, 10]:
                pA = p_beat(aura_h, K, pt_thr, rng=rng)
                pG = p_beat(gru_h,  K, pt_thr, rng=rng)
                tee(f"  K={K:2d} | AURA={pA:.2f}  GRU={pG:.2f}")

        # ---- summary CSV ----
        summary_rows = []
        for name, h in [("AURA", aura_h), ("GRU", gru_h), ("PatchTST", pts_h)]:
            if len(h) == 0: continue
            st = summary(h)
            summary_rows.append({"model": name, **st})
        with open(OUT / "phase29_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model","n","min","p10","p25","med","p75","p90","max","mean","std","cv","skew","kurt"])
            w.writeheader(); w.writerows(summary_rows)
        tee(f"\nwrote {OUT/'phase29_summary.csv'}")

        # ---- Verdict ----
        tee("\n" + "=" * 70)
        tee("REPLICATION VERDICT (AURA left-heavy h100 on Lorenz)")
        tee("=" * 70)
        tail_ok = pb < 0.05 and a_bot.mean() < g_bot.mean()
        var_ok = (sA["std"] > sG["std"])
        if tail_ok and var_ok:
            tee("  REPLICATED : AURA bot-5 < GRU bot-5 (p<0.05) AND AURA std > GRU std.")
            tee("               Left-heavy h100 is an architectural property, not dataset.")
        elif tail_ok or var_ok:
            tee(f"  PARTIAL    : tail_ok={tail_ok}, var_ok={var_ok}")
        else:
            tee("  FAILED     : AURA's advantage does NOT replicate on Lorenz.")
            tee("               Finding is dataset-specific (ecg_multipatho).")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
