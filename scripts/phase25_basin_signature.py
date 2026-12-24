"""Phase 25 - Basin signature discovery on Phase 22 baseline config.

HYPOTHESIS. AURA v2 with rho=1.3 creates a BIMODAL loss landscape. Two
reproducible attractors:
  - GOOD basin  : h100 approx 0.78 (beats PatchTST 0.98)
  - BAD basin   : h100 approx 2.1  (explodes)
Both regimes are CHAOTIC (lambda_max approx +0.025 in both), so chaos
is NOT the discriminator. The discriminator must lie in the OPTIMIZATION
TRAJECTORY itself. If we can identify an early-training scalar signature
(first 2 epochs) that separates good from bad seeds, we have:
  1. Phenomenological discovery: first documented bimodal loss landscape
     in a BPTT-trained chaotic RNN (Mikhaeil 2022 predicts instability,
     not bimodality).
  2. Diagnostic: real-time basin classifier.
  3. Algorithmic opening: early-stage intervention to steer any seed
     into the good basin.

INSTRUMENTATION. For 5 seeds on Phase 22 baseline (rho=1.30, g0=1.2,
controller=fixed, lr=1e-3, clip=1.0), log per batch for the first 2
epochs:
  - loss (scalar)
  - mean state norm ||h|| across (B, T)
  - mean tanh saturation across (B, T)
  - mean gain across (B, T)
  - sigma_max(W)  (constant per training step, computed once per batch)
  - effective recurrent gain = mean_gain * sigma_max(W)
  - gradient norm (L2, total across params)
  - per-batch loss variance within batch (approximated by |loss - ema|)

Continue training to 20 epochs without instrumentation to get the final
h100 label (good basin vs bad basin) per seed.

Deliverables:
  - phase25_batch_log.csv : seed, epoch, batch, loss, h_norm, saturation,
                             gain_mean, sigma_W, eff_gain, grad_norm, wall_s
  - phase25_epoch_log.csv : seed, epoch, train_loss, val_loss
  - phase25_final.csv     : seed, h100, lambda_max, test_mse, basin
                            (basin = 'good' if h100 <= 1.5 else 'bad')

Runtime: 5 seeds x ~800s (slight instrumentation overhead) ~ 70 min on T4.
"""
from __future__ import annotations
import os, sys, pathlib, time, csv, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import math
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

OUT = pathlib.Path("/kaggle/working/phase25") if ON_KAGGLE else pathlib.Path("results/phase25")
OUT.mkdir(parents=True, exist_ok=True)

TASK = "ecg_multipatho"
SEEDS = tuple(range(1, 6))
CRASH_THRESHOLD = 1.5
INSTRUMENTED_EPOCHS = 2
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


def _sigma_max(W: torch.Tensor, n_iter: int = 10) -> float:
    """Spectral norm of W via power iteration (no gradient)."""
    with torch.no_grad():
        v = torch.randn(W.shape[1], device=W.device)
        for _ in range(n_iter):
            v = W.T @ (W @ v)
            v = v / (v.norm() + 1e-12)
        return float((W @ v).norm().item())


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


def train_with_instrumentation(
    model: AURAv2, train_loader, val_loader, cfg: Config, seed: int,
    batch_log: list, epoch_log: list, tee,
):
    """Custom training loop. For the first INSTRUMENTED_EPOCHS, log per-batch
    internal state statistics. Then continue training normally up to TOTAL_EPOCHS.
    """
    device = cfg.device
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()

    best_val = float("inf"); best_state = None; patience = 0
    global_batch = 0

    for epoch in range(1, TOTAL_EPOCHS + 1):
        model.train()
        ep_losses = []
        for xb, yb in train_loader:
            global_batch += 1
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)

            if epoch <= INSTRUMENTED_EPOCHS:
                pred, diag = model(xb, return_dynamics=True)
                loss = loss_fn(pred, yb)
                loss.backward()
                # grad norm before clipping
                grad_sq = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        grad_sq += float(p.grad.detach().norm().item() ** 2)
                grad_norm = math.sqrt(grad_sq)
                if cfg.grad_clip and cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

                with torch.no_grad():
                    h_norm = float(diag["state_norm"].mean().item())
                    sat    = float(diag["tanh_saturation"].mean().item())
                    gain_m = float(diag["gain"].mean().item())
                    sigW   = _sigma_max(model.recurrent_projection.weight)
                    eff    = gain_m * sigW
                batch_log.append({
                    "seed": seed, "epoch": epoch, "batch": global_batch,
                    "loss": float(loss.item()),
                    "h_norm": h_norm, "saturation": sat,
                    "gain_mean": gain_m, "sigma_W": sigW, "eff_gain": eff,
                    "grad_norm": grad_norm,
                })
            else:
                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                if cfg.grad_clip and cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            ep_losses.append(float(loss.item()))

        train_mean = float(np.mean(ep_losses))
        val_mean = _full_mse(model, val_loader, device)
        epoch_log.append({"seed": seed, "epoch": epoch,
                          "train_loss": train_mean, "val_loss": val_mean})

        if val_mean < best_val - 1e-8:
            best_val = val_mean
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        tee(f"    seed {seed} ep {epoch:02d}/{TOTAL_EPOCHS} | "
            f"train={train_mean:.5f} | val={val_mean:.5f} | best={best_val:.5f}")

        if patience >= cfg.patience:
            tee(f"    seed {seed} early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main() -> None:
    t_all = time.time()
    batch_log: list[dict] = []
    epoch_log: list[dict] = []
    final_rows: list[dict] = []
    log_path = OUT / "run.log"
    with open(log_path, "w") as log:
        def tee(msg: str) -> None:
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()

        tee(f"=== Phase 25: basin signature on Phase 22 baseline ===")
        tee(f"  seeds={list(SEEDS)}, instrumented_epochs={INSTRUMENTED_EPOCHS}, total_epochs={TOTAL_EPOCHS}")
        tee(f"  base config: {BASE}\n")

        for seed in SEEDS:
            t0 = time.time()
            tee(f"--- seed {seed} ---")
            cfg = Config(device=pick_device(), epochs=TOTAL_EPOCHS, patience=5,
                         autonomous_horizon=100, task=TASK,
                         controller="fixed", **BASE)
            set_seed(seed); series = get_series(cfg); splits = chronological_split(series, cfg)
            tr, va, te = make_loaders(splits, cfg)
            set_seed(seed); model = build_model("aura_v2", cfg)

            model = train_with_instrumentation(
                model, tr, va, cfg, seed, batch_log, epoch_log, tee,
            )

            one_step = one_step_metrics(model, te, cfg.device)
            curve = multi_horizon_curve(model, splits.test, cfg.window,
                                        cfg.autonomous_horizon, cfg.device,
                                        n_starts=32, rng=np.random.default_rng(seed))
            sample = torch.from_numpy(splits.test[: cfg.window * 4]).unsqueeze(0).unsqueeze(-1)
            lam = float(lyapunov_v2(model, sample, device=cfg.device))
            h100 = float(curve["per_horizon_rmse"][-1])
            basin = "good" if h100 <= CRASH_THRESHOLD else "bad"
            final_rows.append({
                "seed": seed, "test_mse": one_step["mse"],
                "auto_rmse_h100": h100, "lambda_max": lam,
                "basin": basin, "wall_s": time.time() - t0,
            })
            tee(f"    seed {seed} FINAL | h100={h100:.3f} | lam={lam:+.4f} | basin={basin.upper()} | {time.time()-t0:.1f}s\n")

        # ---------- write CSVs ----------
        batch_cols = ["seed","epoch","batch","loss","h_norm","saturation",
                      "gain_mean","sigma_W","eff_gain","grad_norm"]
        with open(OUT / "phase25_batch_log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=batch_cols); w.writeheader(); w.writerows(batch_log)
        epoch_cols = ["seed","epoch","train_loss","val_loss"]
        with open(OUT / "phase25_epoch_log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=epoch_cols); w.writeheader(); w.writerows(epoch_log)
        final_cols = ["seed","test_mse","auto_rmse_h100","lambda_max","basin","wall_s"]
        with open(OUT / "phase25_final.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=final_cols); w.writeheader(); w.writerows(final_rows)
        tee(f"wrote {OUT}/phase25_batch_log.csv ({len(batch_log)} rows)")
        tee(f"wrote {OUT}/phase25_epoch_log.csv ({len(epoch_log)} rows)")
        tee(f"wrote {OUT}/phase25_final.csv ({len(final_rows)} rows)")

        # ---------- lightweight on-the-fly separability analysis ----------
        tee("\n=== Separability pre-analysis (good vs bad over instrumented window) ===")
        good_seeds = [r["seed"] for r in final_rows if r["basin"] == "good"]
        bad_seeds  = [r["seed"] for r in final_rows if r["basin"] == "bad"]
        tee(f"  good_seeds={good_seeds}  bad_seeds={bad_seeds}")
        if good_seeds and bad_seeds:
            by_seed = {s: [r for r in batch_log if r["seed"] == s] for s in SEEDS}
            # window: first 50 batches
            def agg(seeds, field, k=50):
                vals = []
                for s in seeds:
                    rows = by_seed[s][:k]
                    if rows:
                        vals.extend([r[field] for r in rows])
                return float(np.mean(vals)), float(np.std(vals))
            for field in ["loss","h_norm","saturation","gain_mean","eff_gain","grad_norm"]:
                gm, gs = agg(good_seeds, field)
                bm, bs = agg(bad_seeds, field)
                # Cohen's d (pooled std)
                pooled = math.sqrt((gs**2 + bs**2) / 2 + 1e-12)
                d = (gm - bm) / pooled if pooled > 0 else 0.0
                tee(f"  {field:>11s} | good={gm:+.4f}+/-{gs:.4f} | bad={bm:+.4f}+/-{bs:.4f} | d={d:+.2f}")
        else:
            tee("  (need at least one seed in each basin to compute separability)")

        tee(f"\nTOTAL : {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
