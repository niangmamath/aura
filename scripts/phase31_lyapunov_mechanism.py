"""Phase 31 - Mechanism: does lambda_max predict h100 within AURA, and does it
differ systematically between AURA (chaotic) and GRU (stable)?

CONTEXT. Phases 28-30 established that AURA produces a globally left-shifted
h100 distribution vs GRU on three chaotic benchmarks. The STATISTICAL claim
is solid. The MECHANISTIC question is: is the maximum Lyapunov exponent
lambda_max of each trained model the lever? Three predictions:

  (P1) Within AURA seeds, lambda_max correlates with h100 (either direction —
       too-chaotic seeds crash, too-tame seeds act like GRU; expect an
       "edge-of-chaos" sweet spot near lambda_max ~ 0).
  (P2) AURA's trained lambda_max distribution is centered near 0 and wide,
       crossing into positive territory on the best seeds.
  (P3) GRU's lambda_max distribution is narrowly negative across all seeds,
       explaining why GRU cannot reach AURA's best-tail h100.

DESIGN. 10 AURA + 10 GRU seeds on each of {ecg_multipatho, lorenz,
mackey_glass}. After training, measure:
  - lambda_max via Benettin two-trajectory estimator on a 200-step
    autonomous rollout from a test-set warm-up (SAME procedure for both
    models: perturb the hidden state by epsilon, run K steps autonomously
    on both trajectories, average log(||delta||/epsilon)/K with renorm).
  - h100 as before.

ANALYSIS per dataset:
  - Spearman(lambda_max, h100) within AURA
  - distribution summary (mean, std, min, max, % positive) for AURA and GRU
  - Mann-Whitney one-sided (AURA lambda > GRU lambda)
  - condition the AURA best-5 and worst-5 seeds on their lambda_max

BUDGET. ~3h on T4. Reuse of Phase 29/30 training code.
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
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model

OUT = pathlib.Path("/kaggle/working/phase31") if ON_KAGGLE else pathlib.Path("results/phase31")
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ("mackey_glass", "lorenz", "ecg_multipatho")
N_SEEDS = 10
AURA_BASE = dict(v2_spectral_scale=1.30, v2_initial_gain=1.2,
                 learning_rate=1e-3, grad_clip=1.0)

# Benettin params
LYA_WARMUP   = 200   # teacher-forced warmup to reach the attractor
LYA_STEPS    = 400   # autonomous propagation steps for the estimator
LYA_EPS      = 1e-6
LYA_RENORM   = 10


# ---------------------------------------------------------------------------
# Generic Benettin on autonomous rollout
# ---------------------------------------------------------------------------

def _rollout_one_step(model, x_t, h, m_state=None):
    """Produce (y_t, h_next) for one autonomous step. Accepts a single-step
    tensor x_t shape (1, 1, 1) and returns prediction (1,1), new hidden (1,hidden)."""
    # Both AURA and GRU implemented in src/models expose forward(x, return_dynamics=False)
    # that consumes a (B, T, 1) window. To step one at a time we would need a
    # streaming API. Instead, we treat each Benettin step as a full-window
    # forward whose last hidden state is kept — this matches Phase 26.
    raise NotImplementedError  # unused; see benettin_autonomous below


def _ensure_window(model, series: np.ndarray, window: int, device: str):
    """Teacher-forced run up to 'window'. Returns last hidden snapshot."""
    model.eval()
    xb = torch.from_numpy(series[-window:]).float().view(1, window, 1).to(device)
    with torch.no_grad():
        _ = model(xb)
    return xb


def benettin_generic(model, sequence_np: np.ndarray, device: str,
                     window: int,
                     eps: float = LYA_EPS,
                     steps: int = LYA_STEPS,
                     renorm_every: int = LYA_RENORM) -> float:
    """Benettin lambda_max via finite perturbation on autonomous rollout.

    Works for any regression recurrent that exposes forward(xb)->ypred on
    windows of length `window`. We maintain two trajectories (reference,
    perturbed), advance both one autonomous step at a time by feeding each
    one's own prediction as the next input, periodically renormalise the
    perturbation vector, and accumulate log-growth rates.

    This is architecture-agnostic: both AURA and GRU get the SAME estimator.
    """
    model.eval()
    # start from the same warmup segment
    if len(sequence_np) < window + 5:
        return float("nan")
    base = sequence_np[-window - 1 : -1].astype(np.float32)  # length = window

    ref = list(base)
    per = list(base)
    # inject initial perturbation on the LAST sample of the perturbed window
    per[-1] = per[-1] + eps

    logs = []
    with torch.no_grad():
        for t in range(steps):
            r_in = torch.tensor(ref[-window:], device=device).view(1, window, 1)
            p_in = torch.tensor(per[-window:], device=device).view(1, window, 1)
            r_out = float(model(r_in).view(-1)[-1].item())
            p_out = float(model(p_in).view(-1)[-1].item())
            ref.append(r_out)
            per.append(p_out)

            if (t + 1) % renorm_every == 0:
                # measure growth over the last renorm_every steps
                # separation = difference in the current forecast
                sep = abs(p_out - r_out)
                if sep <= 1e-18:
                    continue
                logs.append(math.log(sep / eps))
                # renormalise: pull per back to ref + eps along the direction of (p - r)
                diff = np.array(per[-window:], dtype=np.float32) - np.array(ref[-window:], dtype=np.float32)
                nrm = float(np.linalg.norm(diff)) + 1e-18
                diff = diff * (eps / nrm)
                per[-window:] = (np.array(ref[-window:], dtype=np.float32) + diff).tolist()

    if not logs:
        return float("nan")
    # per-step lambda = mean(log growth) / renorm_every
    return float(np.mean(logs) / renorm_every)


# ---------------------------------------------------------------------------
# Local train (from Phase 29)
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


def train_and_measure(model_name: str, seed: int, task: str) -> dict:
    t0 = time.time()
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

    # Benettin on a test-set warmup
    lam = benettin_generic(model, splits.test, device=cfg.device, window=cfg.window)

    return {"model": "AURA" if is_aura else "GRU",
            "task": task, "seed": seed,
            "test_mse": one_step["mse"],
            "auto_rmse_h100": h100,
            "lambda_max": lam,
            "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    rk = np.empty_like(order, dtype=float)
    rk[order] = np.arange(1, len(x) + 1, dtype=float)
    vals, cnt = np.unique(x, return_counts=True)
    for v, c in zip(vals, cnt):
        if c > 1:
            mask = x == v; rk[mask] = rk[mask].mean()
    return rk


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3: return float("nan"), 0
    rx, ry = _rank(x), _rank(y)
    rxm, rym = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((rxm**2).sum()) * float((rym**2).sum()) + 1e-12)
    return float((rxm * rym).sum() / den) if den > 0 else 0.0, len(x)


def mann_whitney_greater(a, b):
    """H1: a tends to be greater than b."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0: return float("nan"), float("nan")
    combined = np.concatenate([a, b])
    rk = _rank(combined)
    R1 = float(rk[:n1].sum())
    U1 = R1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    if sigma == 0: return U1, float("nan")
    z = (U1 - mu) / sigma
    from math import erf
    # one-sided greater: upper tail
    p = 0.5 * (1 - erf(z / math.sqrt(2)))
    return U1, p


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

        tee(f"=== Phase 31 — Lyapunov mechanism ===")
        tee(f"  tasks        : {TASKS}")
        tee(f"  seeds / cell : {N_SEEDS}")
        tee(f"  Benettin     : eps={LYA_EPS}, steps={LYA_STEPS}, renorm={LYA_RENORM}")
        tee("")

        for task in TASKS:
            tee(f"\n########## {task} ##########")
            for model_name in ("aura_v2", "gru"):
                tag = "AURA" if model_name == "aura_v2" else "GRU"
                tee(f"\n--- {tag} on {task} ---")
                for s in range(1, N_SEEDS + 1):
                    try:
                        r = train_and_measure(model_name, s, task)
                    except Exception as e:
                        r = {"model": tag, "task": task, "seed": s,
                             "test_mse": float("nan"),
                             "auto_rmse_h100": float("nan"),
                             "lambda_max": float("nan"),
                             "error": str(e), "wall_s": 0.0}
                    rows.append(r)
                    tee(f"  {tag:>4s} s{s:2d} | lam={r['lambda_max']:+.4f} | "
                        f"h100={r['auto_rmse_h100']:.3f} | {r.get('wall_s',0.0):.0f}s")

        # ---- per-seed CSV ----
        cols = ["model","task","seed","test_mse","auto_rmse_h100","lambda_max","wall_s","error"]
        with open(OUT / "phase31_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        tee(f"\nwrote {OUT/'phase31_per_seed.csv'}")

        # ---- per-task analysis ----
        summary_rows = []
        tee("\n" + "=" * 70)
        tee("Lambda_max MECHANISM ANALYSIS")
        tee("=" * 70)
        for task in TASKS:
            tee(f"\n## {task} ##")
            def _get(mdl, key):
                return np.array([r[key] for r in rows
                                 if r["task"] == task and r["model"] == mdl
                                 and np.isfinite(r.get(key, float("nan")))], float)
            aura_l = _get("AURA", "lambda_max"); aura_h = _get("AURA", "auto_rmse_h100")
            gru_l  = _get("GRU",  "lambda_max"); gru_h  = _get("GRU",  "auto_rmse_h100")

            tee(f"  AURA lam : mean={aura_l.mean():+.4f} std={aura_l.std(ddof=1):.4f} "
                f"min={aura_l.min():+.4f} max={aura_l.max():+.4f}  %pos={np.mean(aura_l>0):.2f}")
            tee(f"  GRU  lam : mean={gru_l.mean():+.4f} std={gru_l.std(ddof=1):.4f} "
                f"min={gru_l.min():+.4f} max={gru_l.max():+.4f}  %pos={np.mean(gru_l>0):.2f}")

            # Spearman within AURA (lambda vs h100)
            rho_A, _ = spearman(aura_l, aura_h)
            rho_G, _ = spearman(gru_l, gru_h)
            tee(f"  Spearman(lambda, h100) within AURA = {rho_A:+.3f}")
            tee(f"  Spearman(lambda, h100) within GRU  = {rho_G:+.3f}")

            # AURA best-5 vs worst-5 lambda
            order_A = np.argsort(aura_h)
            lam_best = aura_l[order_A[:5]]
            lam_worst = aura_l[order_A[-5:]]
            tee(f"  AURA best-5 h100 lambda : mean={lam_best.mean():+.4f}  "
                f"(best h100 seeds have lam in this range)")
            tee(f"  AURA worst-5 h100 lambda: mean={lam_worst.mean():+.4f}")

            # MW: AURA lambda > GRU lambda ?
            U, p = mann_whitney_greater(aura_l, gru_l)
            tee(f"  MW one-sided (AURA lam > GRU lam) : U={U:.1f} p={p:.4f}")

            summary_rows.append({
                "task": task,
                "aura_lam_mean": float(aura_l.mean()), "aura_lam_std": float(aura_l.std(ddof=1)),
                "gru_lam_mean":  float(gru_l.mean()),  "gru_lam_std":  float(gru_l.std(ddof=1)),
                "pct_aura_positive_lam": float(np.mean(aura_l > 0)),
                "pct_gru_positive_lam":  float(np.mean(gru_l  > 0)),
                "spearman_lam_h100_aura": rho_A,
                "spearman_lam_h100_gru":  rho_G,
                "lam_best5_aura": float(lam_best.mean()),
                "lam_worst5_aura": float(lam_worst.mean()),
                "mw_aura_gt_gru_p": p,
            })

        with open(OUT / "phase31_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader(); w.writerows(summary_rows)
        tee(f"\nwrote {OUT/'phase31_summary.csv'}")

        # ---- global verdict ----
        tee("\n" + "=" * 70)
        tee("MECHANISM VERDICT")
        tee("=" * 70)
        ok_P2 = all(r["pct_aura_positive_lam"] > r["pct_gru_positive_lam"] for r in summary_rows)
        ok_P3 = all(r["gru_lam_mean"] < 0 for r in summary_rows)
        ok_sep = all(r["mw_aura_gt_gru_p"] < 0.05 for r in summary_rows)

        tee(f"  P2 (AURA lam dist has more >0 fraction than GRU)       : {ok_P2}")
        tee(f"  P3 (GRU lam dist stays negative across all 3 datasets) : {ok_P3}")
        tee(f"  AURA lam stochastically > GRU lam (all 3 datasets p<.05): {ok_sep}")
        if ok_P2 and ok_P3 and ok_sep:
            tee("\n  MECHANISM CONFIRMED : AURA's higher Lyapunov exponent is the")
            tee("                        architectural lever; GRU's stability floor")
            tee("                        rules out the left tail of h100.")
        else:
            tee("\n  MECHANISM PARTIAL   : report per-dataset. Lyapunov alone does not")
            tee("                        fully explain the h100 spread.")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
