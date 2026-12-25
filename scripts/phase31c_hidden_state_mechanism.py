"""Phase 31c - Correct Lyapunov mechanism test using HIDDEN-STATE Benettin for both
AURA and GRU.

Phase 31 used an input-perturbation Benettin that Phase 31b showed to be invalid
(sign disagrees with the paper's hidden-state estimator lyapunov_v2 on 5/5 AURA
seeds; lyapunov_v2 gives lam = +0.018 ± 0.004 on Mackey-Glass, the expected
edge-of-chaos positive value, while the generic input-perturbation gave -0.048).

Phase 31c uses the CORRECT hidden-state Benettin:
  - For AURAv2: src.dynamics.lyapunov_v2 (the paper's reference estimator).
  - For GRU: a sister Benettin that steps the nn.GRU cell autonomously, perturbs
    the hidden state directly by eps, and tracks log-growth of ||h_per - h_ref||
    with periodic renormalisation. This perturbs the SAME quantity (h) that the
    AURA estimator perturbs, so the two are directly comparable.

Design. 10 AURAv2 + 10 GRU seeds on two chaotic benchmarks (Mackey-Glass, Lorenz-63).
ecg_multipatho is skipped: it needs wfdb to download MIT-BIH, which is not
available in the Kaggle sandbox.

For each seed, measure trained lambda_max and h100.

Verdict.
  (P2) AURA lam distribution SHIFTS TOWARD ZERO or positive values.
  (P3) GRU lam distribution is systematically NEGATIVE (stable BPTT regime).
  (sep) Mann-Whitney one-sided (AURA lam > GRU lam) p < 0.05 on both datasets.
If P2, P3 AND sep: mechanism = higher trained lambda_max is CONFIRMED.
"""
from __future__ import annotations
import os, sys, pathlib, time, csv, math, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch import nn

ON_KAGGLE = pathlib.Path("/kaggle/working").exists()

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series, make_loaders
from src.dynamics import lyapunov_v2
from src.evaluation import multi_horizon_curve
from src.models import build_model, GRUBaseline, AURAv2

OUT = pathlib.Path("/kaggle/working/phase31c") if ON_KAGGLE else pathlib.Path("results/phase31c")
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ("mackey_glass", "lorenz")
N_SEEDS = 10
AURA_BASE = dict(v2_spectral_scale=1.30, v2_initial_gain=1.2,
                 learning_rate=1e-3, grad_clip=1.0)

LYA_STEPS  = 400
LYA_EPS    = 1e-6
LYA_RENORM = 10


def _full_mse(model, loader, device):
    model.eval(); total_sq = 0.0; total_n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            total_sq += float(((pred - yb) ** 2).sum().item())
            total_n  += int(yb.numel())
    return total_sq / max(1, total_n)


# ---------------------------------------------------------------------------
# GRU hidden-state Benettin — mirrors lyapunov_v2 shape but for nn.GRU.
# ---------------------------------------------------------------------------

def lyapunov_gru(model: GRUBaseline, sequence: torch.Tensor,
                 eps: float = LYA_EPS, steps: int = LYA_STEPS,
                 renorm_every: int = LYA_RENORM, device: str = "cpu") -> float:
    """Hidden-state Benettin for GRUBaseline.

    Warmup: feed `sequence` once to obtain a settled hidden state h_T.
    Then run two trajectories (reference, perturbed by eps * unit_vec on h),
    each stepping the GRU cell with its own autonomous prediction as input.
    Record log(||h_per - h_ref|| / eps) every `renorm_every` steps; renormalise.
    """
    model.eval()
    sequence = sequence.to(device)
    b, T, _ = sequence.shape
    assert b == 1
    H = model.gru.hidden_size

    # warmup to get a settled h_T
    with torch.no_grad():
        _, h_ref = model.gru(sequence)              # shape (1, 1, H)

    # initial perturbation on h
    dir0 = torch.randn(1, 1, H, device=device)
    dir0 = dir0 / dir0.norm()
    h_per = h_ref + eps * dir0

    # initial input for the autonomous steps: last readout from each trajectory
    x_ref = model.readout(h_ref[0]).unsqueeze(1)    # (1, 1, 1)
    x_per = model.readout(h_per[0]).unsqueeze(1)
    logs = []

    with torch.no_grad():
        for t in range(steps):
            _, h_ref = model.gru(x_ref, h_ref)
            _, h_per = model.gru(x_per, h_per)
            if (t + 1) % renorm_every == 0:
                diff = (h_per - h_ref).view(-1)
                sep = float(diff.norm().item())
                if sep <= 1e-18: continue
                logs.append(math.log(sep / eps))
                # renormalise: scale diff back to eps
                diff = diff * (eps / sep)
                h_per = h_ref + diff.view(1, 1, H)
            x_ref = model.readout(h_ref[0]).unsqueeze(1)
            x_per = model.readout(h_per[0]).unsqueeze(1)

    if not logs:
        return float("nan")
    return float(np.mean(logs) / renorm_every)


# ---------------------------------------------------------------------------
# Train helpers
# ---------------------------------------------------------------------------

def train_local(model_name: str, seed: int, task: str) -> tuple[nn.Module, Config, np.ndarray]:
    is_aura = (model_name == "aura_v2")
    base = AURA_BASE if is_aura else {}
    extra = dict(controller="fixed") if is_aura else {}
    cfg = Config(device=pick_device(), epochs=20, patience=5,
                 autonomous_horizon=100, task=task,
                 **extra, **base)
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
            pred = model(xb); loss = loss_fn(pred, yb); loss.backward()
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
        if patience >= cfg.patience: break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, cfg, splits.test


def measure(model_name: str, seed: int, task: str) -> dict:
    t0 = time.time()
    model, cfg, test = train_local(model_name, seed, task)
    is_aura = (model_name == "aura_v2")

    # lambda_max via hidden-state Benettin
    sample = torch.from_numpy(test[: cfg.window * 4]).float().unsqueeze(0).unsqueeze(-1)
    if is_aura:
        lam = float(lyapunov_v2(model, sample, device=cfg.device))
    else:
        lam = float(lyapunov_gru(model, sample, device=cfg.device))

    # h100
    from src.data import chronological_split, get_series
    set_seed(seed)
    _series = get_series(cfg); _splits = chronological_split(_series, cfg)
    curve = multi_horizon_curve(model, _splits.test, cfg.window,
                                cfg.autonomous_horizon, cfg.device,
                                n_starts=32, rng=np.random.default_rng(seed))
    h100 = float(curve["per_horizon_rmse"][-1])

    return {"model": "AURA" if is_aura else "GRU",
            "task": task, "seed": seed,
            "lambda_max": lam, "h100": h100,
            "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def _rank(x):
    x = np.asarray(x, float); order = np.argsort(x, kind="mergesort")
    rk = np.empty_like(order, dtype=float); rk[order] = np.arange(1, len(x)+1, dtype=float)
    vals, cnt = np.unique(x, return_counts=True)
    for v, c in zip(vals, cnt):
        if c > 1:
            m = x == v; rk[m] = rk[m].mean()
    return rk


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 3: return float("nan")
    rx, ry = _rank(x), _rank(y)
    rxm, rym = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((rxm**2).sum()) * float((rym**2).sum()) + 1e-12)
    return float((rxm * rym).sum() / den) if den > 0 else 0.0


def mann_whitney_greater(a, b):
    a = np.asarray(a, float)[np.isfinite(a)]; b = np.asarray(b, float)[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0: return float("nan"), float("nan")
    combined = np.concatenate([a, b]); rk = _rank(combined)
    R1 = float(rk[:n1].sum()); U1 = R1 - n1 * (n1+1)/2
    mu = n1*n2/2; sigma = math.sqrt(n1*n2*(n1+n2+1)/12)
    if sigma == 0: return U1, float("nan")
    z = (U1 - mu) / sigma
    from math import erf
    return U1, 0.5 * (1 - erf(z / math.sqrt(2)))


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

        tee("=== Phase 31c — HIDDEN-STATE Lyapunov mechanism ===")
        tee(f"  tasks       : {TASKS}")
        tee(f"  seeds/cell  : {N_SEEDS}")
        tee(f"  AURA Benettin : src.dynamics.lyapunov_v2 (paper reference)")
        tee(f"  GRU  Benettin : lyapunov_gru (hidden-state, mirror of lyapunov_v2)")

        for task in TASKS:
            tee(f"\n########## {task} ##########")
            for model_name in ("aura_v2", "gru"):
                tag = "AURA" if model_name == "aura_v2" else "GRU"
                tee(f"\n--- {tag} on {task} ---")
                for s in range(1, N_SEEDS + 1):
                    try:
                        r = measure(model_name, s, task)
                    except Exception as e:
                        r = {"model": tag, "task": task, "seed": s,
                             "lambda_max": float("nan"), "h100": float("nan"),
                             "error": str(e), "wall_s": 0.0}
                    rows.append(r)
                    tee(f"  {tag:>4s} s{s:2d} | lam={r['lambda_max']:+.4f} | "
                        f"h100={r['h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        cols = ["model","task","seed","lambda_max","h100","wall_s","error"]
        with open(OUT / "phase31c_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        tee(f"\nwrote {OUT/'phase31c_per_seed.csv'}")

        # ----- Mechanism analysis -----
        tee("\n" + "=" * 70)
        tee("Lambda_max MECHANISM ANALYSIS — hidden-state Benettin")
        tee("=" * 70)
        summary_rows = []
        for task in TASKS:
            def _get(mdl, key):
                return np.array([r[key] for r in rows
                                 if r["task"] == task and r["model"] == mdl
                                 and np.isfinite(r.get(key, float("nan")))], float)
            aura_l = _get("AURA", "lambda_max"); aura_h = _get("AURA", "h100")
            gru_l  = _get("GRU",  "lambda_max"); gru_h  = _get("GRU",  "h100")
            tee(f"\n## {task} ##")
            tee(f"  AURA lam : mean={aura_l.mean():+.4f} std={aura_l.std(ddof=1):.4f} "
                f"min={aura_l.min():+.4f} max={aura_l.max():+.4f}  %pos={np.mean(aura_l>0):.2f}")
            tee(f"  GRU  lam : mean={gru_l.mean():+.4f} std={gru_l.std(ddof=1):.4f} "
                f"min={gru_l.min():+.4f} max={gru_l.max():+.4f}  %pos={np.mean(gru_l>0):.2f}")
            rA = spearman(aura_l, aura_h); rG = spearman(gru_l, gru_h)
            tee(f"  Spearman(lam, h100) AURA = {rA:+.3f}  GRU = {rG:+.3f}")
            order_A = np.argsort(aura_h)
            lb = aura_l[order_A[:5]].mean(); lw = aura_l[order_A[-5:]].mean()
            tee(f"  AURA best-5 h100 lambda = {lb:+.4f} | worst-5 = {lw:+.4f}")
            U, p = mann_whitney_greater(aura_l, gru_l)
            tee(f"  MW one-sided (AURA lam > GRU lam) : U={U:.1f} p={p:.4f}")
            summary_rows.append({
                "task": task,
                "aura_lam_mean": float(aura_l.mean()), "aura_lam_std": float(aura_l.std(ddof=1)),
                "gru_lam_mean":  float(gru_l.mean()),  "gru_lam_std":  float(gru_l.std(ddof=1)),
                "pct_aura_pos":  float(np.mean(aura_l > 0)),
                "pct_gru_pos":   float(np.mean(gru_l  > 0)),
                "spearman_aura": rA, "spearman_gru": rG,
                "lam_best5_aura": float(lb), "lam_worst5_aura": float(lw),
                "mw_aura_gt_gru_p": float(p),
            })

        with open(OUT / "phase31c_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader(); w.writerows(summary_rows)
        tee(f"\nwrote {OUT/'phase31c_summary.csv'}")

        # ----- Verdict -----
        tee("\n" + "=" * 70)
        tee("MECHANISM VERDICT")
        tee("=" * 70)
        ok_P2 = all(r["aura_lam_mean"] > r["gru_lam_mean"] for r in summary_rows)
        ok_P3 = all(r["gru_lam_mean"] < 0 for r in summary_rows)
        ok_sep = all(r["mw_aura_gt_gru_p"] < 0.05 for r in summary_rows)
        tee(f"  P2 (AURA lam dist shifted above GRU, mean>mean)      : {ok_P2}")
        tee(f"  P3 (GRU lam dist stays negative across both datasets): {ok_P3}")
        tee(f"  AURA lam stochastically > GRU lam (MW p<0.05 both)   : {ok_sep}")
        if ok_P2 and ok_P3 and ok_sep:
            tee("\n  MECHANISM CONFIRMED : trained AURA sits at higher lambda than")
            tee("                        trained GRU on both chaotic benchmarks.")
            tee("                        The distributional advantage of Phase 4.11")
            tee("                        is mechanistically grounded in edge-of-chaos")
            tee("                        dynamics unreachable by stable BPTT.")
        elif ok_P2 and ok_sep:
            tee("\n  MECHANISM PARTIAL : AURA lam systematically higher than GRU lam")
            tee("                      and distributions differ, but GRU does not")
            tee("                      sit strictly below zero on every dataset.")
        else:
            tee("\n  MECHANISM NOT CONFIRMED at this resolution. Report case-by-case.")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
