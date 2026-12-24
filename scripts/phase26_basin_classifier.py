"""Phase 26 - Validate the batch-20 loss basin classifier + post-hoc seed-warmup intervention.

PHASE 25 DISCOVERY (5 seeds, n too small for inference):
  loss over batches 0-20 separates good basin (h100=0.78) from bad basin (h100=2.1)
  with Cohen's d = 9.0 and t = 12.1. Good-basin seeds START with HIGHER loss and
  develop HIGHER grad norms. This is counterintuitive: the better attractor is
  harder to reach initially.

PHASE 26 GOAL. Validate the signature with enough seeds to compute a proper
AUROC for the batch-20-loss classifier, then simulate the seed-warmup
filter intervention post-hoc.

DESIGN. 20 seeds, baseline Phase 22 config (rho=1.30, g0=1.2, controller=fixed,
lr=1e-3, clip=1.0, 20 epochs). For each seed log:
  - loss, grad_norm, saturation at batches 20, 50, 100
  - final h100
Then compute AUROC for each feature-at-checkpoint predictor.

POST-HOC INTERVENTION. For K in {5, 10, 15}: simulate "launch 20 candidates,
keep top-K by loss@20, train those to end". Report the final good-basin
rate of the selected K vs the original 20.

BUDGET. 20 seeds * ~800s = ~4.5h on T4. Fits one Kaggle session.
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
from src.evaluation import multi_horizon_curve, one_step_metrics
from src.models import build_model, AURAv2

OUT = pathlib.Path("/kaggle/working/phase26") if ON_KAGGLE else pathlib.Path("results/phase26")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "ecg_multipatho"
N_SEEDS = 20
CRASH_THRESHOLD = 1.5
CHECKPOINTS = (20, 50, 100)     # batches at which to log features
MAX_LOG_BATCH = max(CHECKPOINTS)
TOTAL_EPOCHS = 20

BASE = dict(v2_spectral_scale=1.30, v2_initial_gain=1.2,
            learning_rate=1e-3, grad_clip=1.0)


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


def _full_mse(model: nn.Module, loader, device: str) -> float:
    model.eval()
    total_sq = 0.0; total_n = 0
    loss_fn = nn.MSELoss(reduction="sum")
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            total_sq += loss_fn(pred, yb).item()
            total_n += yb.numel()
    return total_sq / max(total_n, 1)


def train_one_seed(seed: int, tee) -> dict:
    t0 = time.time()
    cfg = Config(device=pick_device(), epochs=TOTAL_EPOCHS, patience=5,
                 autonomous_horizon=100, task=TASK,
                 controller="fixed", **BASE)
    set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
    tr, va, te = make_loaders(splits, cfg)
    set_seed(seed); model = build_model("aura_v2", cfg).to(cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()
    best_val = float("inf"); best_state = None; patience = 0
    global_batch = 0
    # EMA accumulators per checkpoint
    cum_loss = {k: [] for k in CHECKPOINTS}
    cum_grad = {k: [] for k in CHECKPOINTS}
    cum_sat  = {k: [] for k in CHECKPOINTS}
    snapshot: dict = {}

    for epoch in range(1, TOTAL_EPOCHS + 1):
        model.train()
        ep_losses = []
        for xb, yb in tr:
            global_batch += 1
            xb = xb.to(cfg.device); yb = yb.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)

            need_diag = global_batch <= MAX_LOG_BATCH
            if need_diag:
                pred, diag = model(xb, return_dynamics=True)
                loss = loss_fn(pred, yb); loss.backward()
                grad_sq = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        grad_sq += float(p.grad.detach().norm().item() ** 2)
                grad_norm = math.sqrt(grad_sq)
                sat = float(diag["tanh_saturation"].mean().item())
                # accumulate into every checkpoint bucket this batch is <= of
                for k in CHECKPOINTS:
                    if global_batch <= k:
                        cum_loss[k].append(float(loss.item()))
                        cum_grad[k].append(grad_norm)
                        cum_sat[k].append(sat)
                if global_batch in CHECKPOINTS:
                    snapshot[f"loss_{global_batch}"]     = float(np.mean(cum_loss[global_batch]))
                    snapshot[f"grad_norm_{global_batch}"] = float(np.mean(cum_grad[global_batch]))
                    snapshot[f"saturation_{global_batch}"] = float(np.mean(cum_sat[global_batch]))
            else:
                pred = model(xb)
                loss = loss_fn(pred, yb); loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            ep_losses.append(float(loss.item()))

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

    # final eval
    one_step = one_step_metrics(model, te, cfg.device)
    curve = multi_horizon_curve(model, splits.test, cfg.window,
                                cfg.autonomous_horizon, cfg.device,
                                n_starts=32, rng=np.random.default_rng(seed))
    sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
    lam = float(lyapunov_v2(model, sample, device=cfg.device))
    h100 = float(curve["per_horizon_rmse"][-1])
    basin = "good" if h100 <= CRASH_THRESHOLD else "bad"

    out = {
        "seed": seed,
        "test_mse": one_step["mse"],
        "auto_rmse_h100": h100,
        "lambda_max": lam,
        "basin": basin,
        "wall_s": time.time() - t0,
    }
    out.update(snapshot)
    tee(f"  seed {seed:>2d} | h100={h100:.3f} | basin={basin:>4s} "
        f"| loss20={snapshot.get('loss_20', float('nan')):.3f} "
        f"| grad20={snapshot.get('grad_norm_20', float('nan')):.3f} | "
        f"{out['wall_s']:.0f}s")
    return out


# ----------------- classifier evaluation --------------------
def auroc(scores, labels):
    """AUROC for binary labels; higher score should predict label=1."""
    s = np.asarray(scores); y = np.asarray(labels, dtype=int)
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    n = 0; wins = 0.0
    for p in pos:
        for q in neg:
            n += 1
            if p > q: wins += 1
            elif p == q: wins += 0.5
    return wins / n


def main() -> None:
    t_all = time.time()
    rows: list[dict] = []
    log_path = OUT / "run.log"
    with open(log_path, "w") as log:
        def tee(msg: str) -> None:
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()

        tee(f"=== Phase 26 — basin classifier validation (N={N_SEEDS} seeds) ===")
        tee(f"  checkpoints: {CHECKPOINTS}\n")
        for s in range(1, N_SEEDS + 1):
            try:
                r = train_one_seed(s, tee)
            except Exception as e:
                r = {"seed": s, "auto_rmse_h100": float("nan"), "basin": "bad",
                     "error": str(e), "wall_s": 0.0}
                tee(f"  seed {s:>2d} FAILED: {e}")
            rows.append(r)

        # ---- write per-seed CSV ----
        cols = ["seed","basin","auto_rmse_h100","lambda_max","test_mse",
                "loss_20","grad_norm_20","saturation_20",
                "loss_50","grad_norm_50","saturation_50",
                "loss_100","grad_norm_100","saturation_100",
                "wall_s"]
        with open(OUT / "phase26_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        tee(f"\nwrote {OUT/'phase26_per_seed.csv'}")

        # ---- summary ----
        n_good = sum(1 for r in rows if r.get("basin") == "good")
        tee(f"\n=== base rates ({N_SEEDS} seeds) ===")
        tee(f"  good basin : {n_good}/{N_SEEDS} ({100*n_good/N_SEEDS:.0f}%)")
        tee(f"  bad  basin : {N_SEEDS-n_good}/{N_SEEDS} ({100*(N_SEEDS-n_good)/N_SEEDS:.0f}%)")

        # ---- per-feature AUROC: good=label 1 ----
        tee("\n=== AUROC per feature (good=label 1; HIGH feature should mean good basin) ===")
        y = [1 if r.get("basin") == "good" else 0 for r in rows]
        for feat in ("loss_20","grad_norm_20","saturation_20",
                     "loss_50","grad_norm_50","saturation_50",
                     "loss_100","grad_norm_100","saturation_100"):
            s = [r.get(feat, float("nan")) for r in rows]
            valid = [(v, lab) for v, lab in zip(s, y) if not (isinstance(v, float) and math.isnan(v))]
            if not valid: continue
            sv = [v for v,_ in valid]; yv = [lab for _,lab in valid]
            a = auroc(sv, yv)
            # also report Welch t
            g = [v for v, lab in zip(sv, yv) if lab == 1]
            b = [v for v, lab in zip(sv, yv) if lab == 0]
            if g and b:
                mg, mb = np.mean(g), np.mean(b); sg, sb = np.std(g, ddof=1), np.std(b, ddof=1)
                pooled = math.sqrt((sg**2 + sb**2)/2 + 1e-12)
                cd = (mg - mb)/pooled if pooled > 0 else 0.0
            else:
                cd = float("nan")
            tee(f"  {feat:>18s} | AUROC={a:.3f} | d={cd:+.2f} | good={np.mean(g):+.3f} | bad={np.mean(b):+.3f}")

        # ---- post-hoc SEED WARMUP intervention ----
        tee("\n=== Post-hoc seed-warmup simulation (select top-K by loss_20) ===")
        tee(f"  hypothesis from Phase 25: HIGHER loss@20 = GOOD basin")
        valid = [r for r in rows if "loss_20" in r and r.get("basin") in ("good","bad")]
        for K in (3, 5, 10, 15):
            if K > len(valid): continue
            # top-K by loss_20 descending
            picked = sorted(valid, key=lambda r: r["loss_20"], reverse=True)[:K]
            good_in_pick = sum(1 for r in picked if r["basin"] == "good")
            # bottom-K for contrast
            worst  = sorted(valid, key=lambda r: r["loss_20"])[:K]
            good_in_worst = sum(1 for r in worst if r["basin"] == "good")
            tee(f"  K={K:>2d} | top-K  good-rate = {good_in_pick}/{K} ({100*good_in_pick/K:.0f}%) "
                f"| bottom-K good-rate = {good_in_worst}/{K} ({100*good_in_worst/K:.0f}%)")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
