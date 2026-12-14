"""Phase 19ter - AURAv2 en direct multi-step (h=100) vs Transformers Phase 19.

Objectif : refaire une comparaison apples-to-apples avec les baselines modernes
Phase 19 (PatchTST/Informer/Autoformer), qui predisent les 100 pas EN UNE PASSE
SUPERVISEE (direct multi-step), pas en autoregressif comme AURAv2 par defaut.

Variante AURAv2-direct :
  - encoder : AURAv2 standard (W trainable, gain controller actif pendant
    l'encodage de la fenetre d'entree window=64)
  - head : Linear(H, 100) applique sur l'etat final h_T pour sortir les 100
    predictions en une seule passe
  - loss : MSE sur l'horizon complet (B, 100)

Le mecanisme AURA (controleur edge-of-chaos sur W) reste intact. Seule la tete
change : single-step readout -> multi-step head direct.

Budget : 2 taches x 2 controleurs x 10 seeds = 40 runs x ~90s = ~60min CPU.
"""
from __future__ import annotations
import sys, pathlib, time, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from src.config import Config
from src.seeding import pick_device, set_seed
from src.data import chronological_split, get_series
from src.models import AURAv2

OUT = pathlib.Path("results/phase19ter")
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ("regime_switch_3", "nab_machine_temp")
CONTROLLERS = ("fixed", "entropy")
SEEDS = tuple(range(1, 11))
WINDOW = 64
HORIZON = 100
HIDDEN = 64
EPOCHS = 30
PATIENCE = 6
LR = 1e-3
BATCH = 64


class AURAv2Direct(nn.Module):
    """AURAv2 encodeur + tete directe multi-step.

    forward(x_window) -> y_horizon [B, H]
    x_window : [B, window, 1]
    """
    def __init__(self, controller: str, horizon: int = HORIZON,
                 hidden: int = HIDDEN, spectral_scale: float = 1.3):
        super().__init__()
        self.encoder = AURAv2(
            input_size=1, hidden_size=hidden, alpha=1.0,
            use_slow_memory=True, memory_rate=0.04,
            controller=controller, initial_gain=1.2,
            gain_min=0.5, gain_max=4.0, controller_rate=0.02,
            spectral_scale=spectral_scale,
        )
        # Tete directe : etat final (h+m concatenes = 2*hidden) -> horizon
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, horizon),
        )
        self.horizon = horizon

    def forward(self, x_window):
        b = x_window.shape[0]
        # Faire tourner l'encodeur mais ne garder que l'etat final
        # On re-implemente le forward rapidement pour recuperer (h_T, m_T)
        enc = self.encoder
        device = x_window.device
        h = torch.zeros(b, enc.hidden_size, device=device)
        m = torch.zeros_like(h)
        gain = torch.full((b, 1), float(enc.initial_gain), device=device)
        prev_input = x_window[:, 0, :]
        prev_pred = prev_input.detach()
        prev_prev_pred = prev_input.detach()
        prev_log_sigma = torch.zeros(b, 1, device=device)

        for step in range(x_window.shape[1]):
            x = x_window[:, step, :]
            with torch.no_grad():
                novelty = (x - prev_input).abs().mean(dim=-1, keepdim=True).detach()
                error = (prev_pred - x).abs().mean(dim=-1, keepdim=True).detach()
                out_vol = (prev_pred - prev_prev_pred).abs().mean(dim=-1, keepdim=True).detach()
            gain = enc._update_gain(gain, novelty, error, out_vol, prev_log_sigma)

            rec = enc.recurrent_projection(h)
            inp = enc.input_projection(x)
            mem = enc.memory_projection(m)
            pre = gain * rec + inp + mem
            a = torch.tanh(pre)
            h = a
            m = (1.0 - enc.memory_rate) * m + enc.memory_rate * h

            # on garde prev_pred pour out_vol/error, approxime via readout one-step
            with torch.no_grad():
                feat_t = torch.cat([h, m], dim=-1)
                y_one = enc.readout(feat_t)
            prev_prev_pred = prev_pred
            prev_input = x
            prev_pred = y_one.detach()

        feat_final = torch.cat([h, m], dim=-1)
        y_horizon = self.head(feat_final)  # [B, horizon]
        return y_horizon


def build_direct_pairs(series: np.ndarray, window: int, horizon: int,
                        stride: int = 1):
    """Produit (X, Y) de formes (N, window, 1) et (N, horizon)."""
    series = np.asarray(series, dtype=np.float32)
    n = len(series) - window - horizon
    if n <= 0:
        raise ValueError(f"segment trop court ({len(series)})")
    idx = np.arange(0, n, stride)
    xs = np.stack([series[i : i + window] for i in idx])
    ys = np.stack([series[i + window : i + window + horizon] for i in idx])
    X = torch.from_numpy(xs).unsqueeze(-1)
    Y = torch.from_numpy(ys)
    return X, Y


def run_one(task: str, controller: str, seed: int):
    t0 = time.time()
    cfg = Config(device=pick_device(), task=task,
                 controller=controller, v2_spectral_scale=1.3,
                 window=WINDOW, autonomous_horizon=HORIZON)
    set_seed(seed)
    series = get_series(cfg)
    splits = chronological_split(series, cfg)

    Xtr, Ytr = build_direct_pairs(splits.train, WINDOW, HORIZON, stride=1)
    Xva, Yva = build_direct_pairs(splits.val, WINDOW, HORIZON, stride=1)
    Xte, Yte = build_direct_pairs(splits.test, WINDOW, HORIZON, stride=1)

    device = cfg.device
    set_seed(seed)
    model = AURAv2Direct(controller=controller, horizon=HORIZON,
                          hidden=HIDDEN, spectral_scale=1.3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    best_val, patience_left = float("inf"), PATIENCE
    tr_ds = torch.utils.data.TensorDataset(Xtr, Ytr)
    tr_dl = torch.utils.data.DataLoader(tr_ds, batch_size=BATCH, shuffle=True)
    Xva_d, Yva_d = Xva.to(device), Yva.to(device)

    for ep in range(EPOCHS):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva_d)
            val_mse = float(loss_fn(pv, Yva_d))
        if val_mse < best_val - 1e-6:
            best_val, patience_left = val_mse, PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.eval()
    with torch.no_grad():
        Xte_d, Yte_d = Xte.to(device), Yte.to(device)
        pte = model(Xte_d)  # [N, horizon]
        # RMSE au dernier pas (comparable aux Transformers Phase 19)
        rmse_h100 = float(torch.sqrt(((pte[:, -1] - Yte_d[:, -1]) ** 2).mean()))
        # RMSE moyen sur tout l'horizon (metrique alternative)
        rmse_mean = float(torch.sqrt(((pte - Yte_d) ** 2).mean()))

    return {"task": task, "controller": controller, "seed": seed,
            "rmse_h100_direct": rmse_h100,
            "rmse_horizon_mean": rmse_mean,
            "val_mse": best_val,
            "wall_s": round(time.time() - t0, 1)}


def welch(a, b):
    from math import sqrt, erf
    a, b = np.array(a), np.array(b)
    mdiff = a.mean() - b.mean()
    se = sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    t = mdiff / se
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1))/2)
    d = mdiff / sp
    p = 0.5 * (1 - erf(abs(t) / sqrt(2)))
    return mdiff, t, d, p


def main():
    t0 = time.time(); rows = []
    for task in TASKS:
        for ctrl in CONTROLLERS:
            for s in SEEDS:
                try:
                    r = run_one(task, ctrl, s)
                except Exception as e:
                    r = {"task": task, "controller": ctrl, "seed": s,
                         "rmse_h100_direct": float("nan"),
                         "rmse_horizon_mean": float("nan"),
                         "val_mse": float("nan"), "wall_s": 0.0,
                         "error": str(e)[:160]}
                rows.append(r)
                msg = (f"  {task:22s} | {ctrl:8s} s{s:2d} | "
                       f"h100={r.get('rmse_h100_direct', float('nan')):.3f} | "
                       f"mean={r.get('rmse_horizon_mean', float('nan')):.3f} | "
                       f"{r.get('wall_s', 0):.1f}s")
                print(msg, flush=True)

    with (OUT / "phase19ter_raw.csv").open("w", newline="", encoding="utf-8") as f:
        fn = ["task", "controller", "seed", "rmse_h100_direct",
              "rmse_horizon_mean", "val_mse", "wall_s", "error"]
        w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("\n=== Welch fixed vs entropy (rmse_h100_direct) ===")
    for task in TASKS:
        a = [r["rmse_h100_direct"] for r in rows
             if r["task"] == task and r["controller"] == "fixed"
             and not np.isnan(r.get("rmse_h100_direct", float("nan")))]
        b = [r["rmse_h100_direct"] for r in rows
             if r["task"] == task and r["controller"] == "entropy"
             and not np.isnan(r.get("rmse_h100_direct", float("nan")))]
        if len(a) >= 2 and len(b) >= 2:
            mdiff, t, d, p = welch(a, b)
            print(f"  {task:22s} fixed={np.mean(a):.3f}+-{np.std(a,ddof=1):.3f} "
                  f"entropy={np.mean(b):.3f}+-{np.std(b,ddof=1):.3f} "
                  f"delta={mdiff:+.3f} d={d:+.2f} p={p:.4f}")

    print(f"\nTOTAL : {round(time.time() - t0)}s")


if __name__ == "__main__":
    main()
