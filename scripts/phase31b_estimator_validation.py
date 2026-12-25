"""Phase 31b - Validate the generic input-perturbation Benettin estimator used in
Phase 31 against the paper's reference hidden-state estimator (lyapunov_v2).

Context. Phase 31 reported AURA lambda_max NEGATIVE and GRU lambda_max POSITIVE
on Mackey-Glass and Lorenz, which is the OPPOSITE of our mechanism prediction.
Before concluding that the mechanism is refuted, we must rule out that the
generic Benettin estimator (input-perturbation on forecast) measures a different
quantity than the hidden-state Jacobian product lambda (what lyapunov_v2 does).

Design. 5 AURAv2 seeds on Mackey-Glass, same config as Phase 31. For each seed,
compute THREE quantities:
  (a) lambda_v2  : the paper's hidden-state Benettin (src/dynamics/lyapunov_v2),
                   reference, AURA-only.
  (b) lambda_gen : the generic input-perturbation Benettin from Phase 31.
  (c) h100       : final auto-regressive RMSE at horizon 100.

Interpretation.
  - If lambda_v2 and lambda_gen correlate strongly (Spearman > 0.8) and have
    similar magnitudes, the generic estimator is a valid proxy and Phase 31's
    negative result stands: we have refuted the "mechanism = higher trained
    lambda" hypothesis.
  - If they diverge, the generic estimator measures output-forecast sensitivity
    rather than architectural lambda. Phase 31 must be rerun with a hidden-state
    estimator that also works for GRU (next step).

Budget. ~12 min (5 seeds * 140s train + ~5s lambda each).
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
from src.models import build_model

OUT = pathlib.Path("/kaggle/working/phase31b") if ON_KAGGLE else pathlib.Path("results/phase31b")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "mackey_glass"
SEEDS = tuple(range(1, 6))
AURA_BASE = dict(v2_spectral_scale=1.30, v2_initial_gain=1.2,
                 learning_rate=1e-3, grad_clip=1.0)

# Generic estimator params (same as Phase 31)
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


def benettin_generic(model, sequence_np: np.ndarray, device: str,
                     window: int,
                     eps: float = LYA_EPS,
                     steps: int = LYA_STEPS,
                     renorm_every: int = LYA_RENORM) -> float:
    """Same estimator as Phase 31 — input-perturbation on autonomous rollout."""
    model.eval()
    if len(sequence_np) < window + 5:
        return float("nan")
    base = sequence_np[-window - 1 : -1].astype(np.float32)
    ref = list(base); per = list(base)
    per[-1] = per[-1] + eps
    logs = []
    with torch.no_grad():
        for t in range(steps):
            r_in = torch.tensor(ref[-window:], device=device).view(1, window, 1)
            p_in = torch.tensor(per[-window:], device=device).view(1, window, 1)
            r_out = float(model(r_in).view(-1)[-1].item())
            p_out = float(model(p_in).view(-1)[-1].item())
            ref.append(r_out); per.append(p_out)
            if (t + 1) % renorm_every == 0:
                sep = abs(p_out - r_out)
                if sep <= 1e-18: continue
                logs.append(math.log(sep / eps))
                diff = np.array(per[-window:], dtype=np.float32) - np.array(ref[-window:], dtype=np.float32)
                nrm = float(np.linalg.norm(diff)) + 1e-18
                diff = diff * (eps / nrm)
                per[-window:] = (np.array(ref[-window:], dtype=np.float32) + diff).tolist()
    if not logs:
        return float("nan")
    return float(np.mean(logs) / renorm_every)


def main() -> None:
    t_all = time.time()
    rows: list[dict] = []
    log_path = OUT / "run.log"
    with open(log_path, "w") as log:
        def tee(msg: str) -> None:
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()

        tee(f"=== Phase 31b — estimator validation on {TASK} ===")
        tee(f"  seeds={len(SEEDS)}")
        tee(f"  reference  : lyapunov_v2 (paper's hidden-state Benettin, AURA-only)")
        tee(f"  candidate  : benettin_generic (Phase 31 input-perturbation)")

        for s in SEEDS:
            t0 = time.time()
            cfg = Config(device=pick_device(), epochs=20, patience=5,
                         autonomous_horizon=100, task=TASK,
                         controller="fixed", **AURA_BASE)
            set_seed(s); series = get_series(cfg); splits = chronological_split(series, cfg)
            tr, va, te = make_loaders(splits, cfg)
            set_seed(s); model = build_model("aura_v2", cfg).to(cfg.device)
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

            # Reference lambda via lyapunov_v2 (hidden-state Benettin)
            sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
            lam_v2 = float(lyapunov_v2(model, sample, device=cfg.device))

            # Candidate lambda via generic input-perturbation Benettin
            lam_gen = benettin_generic(model, splits.test, device=cfg.device, window=cfg.window)

            # h100
            curve = multi_horizon_curve(model, splits.test, cfg.window,
                                        cfg.autonomous_horizon, cfg.device,
                                        n_starts=32, rng=np.random.default_rng(s))
            h100 = float(curve["per_horizon_rmse"][-1])

            r = {"seed": s, "lam_v2": lam_v2, "lam_gen": lam_gen,
                 "h100": h100, "wall_s": round(time.time() - t0, 1)}
            rows.append(r)
            tee(f"  seed {s:2d} | lam_v2={lam_v2:+.4f} | lam_gen={lam_gen:+.4f} | "
                f"h100={h100:.3f} | {r['wall_s']:.0f}s")

        # ---- CSV ----
        with open(OUT / "phase31b_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seed","lam_v2","lam_gen","h100","wall_s"])
            w.writeheader(); w.writerows(rows)
        tee(f"\nwrote {OUT/'phase31b_per_seed.csv'}")

        # ---- Comparison ----
        tee("\n" + "=" * 70)
        tee("Estimator agreement analysis")
        tee("=" * 70)
        v2  = np.array([r["lam_v2"]  for r in rows], float)
        gen = np.array([r["lam_gen"] for r in rows], float)
        diff = v2 - gen
        tee(f"  lam_v2  mean={v2.mean():+.4f} std={v2.std(ddof=1):.4f} "
            f"min={v2.min():+.4f} max={v2.max():+.4f}")
        tee(f"  lam_gen mean={gen.mean():+.4f} std={gen.std(ddof=1):.4f} "
            f"min={gen.min():+.4f} max={gen.max():+.4f}")
        tee(f"  diff    mean={diff.mean():+.4f} std={diff.std(ddof=1):.4f} "
            f"min={diff.min():+.4f} max={diff.max():+.4f}")
        # Spearman
        def _rank(x):
            x = np.asarray(x, float); order = np.argsort(x, kind="mergesort")
            rk = np.empty_like(order, dtype=float); rk[order] = np.arange(1, len(x)+1, dtype=float)
            return rk
        rx = _rank(v2); ry = _rank(gen)
        rho = float(np.corrcoef(rx, ry)[0,1])
        tee(f"\n  Spearman(lam_v2, lam_gen) = {rho:+.3f}")

        # ---- Verdict ----
        tee("\n" + "=" * 70)
        tee("VERDICT")
        tee("=" * 70)
        sign_agreement = sum(1 for r in rows
                             if (r["lam_v2"] > 0) == (r["lam_gen"] > 0))
        same_magnitude = abs(v2.mean() - gen.mean()) < 0.03
        if rho > 0.8 and sign_agreement >= 4 and same_magnitude:
            tee("  ESTIMATORS AGREE : the generic Benettin is a valid proxy for")
            tee("                     lyapunov_v2 on AURA. Phase 31's negative")
            tee("                     mechanism result STANDS.")
        elif sign_agreement <= 1:
            tee("  ESTIMATORS DISAGREE ON SIGN : the generic Benettin measures a")
            tee("                                different quantity than lambda_max.")
            tee("                                Phase 31 result CANNOT be used as a")
            tee("                                mechanism test; replace the estimator.")
        else:
            tee(f"  PARTIAL AGREEMENT : Spearman={rho:+.3f}, sign match on "
                f"{sign_agreement}/{len(rows)} seeds, mean gap="
                f"{abs(v2.mean()-gen.mean()):.3f}. Case-by-case interpretation.")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
