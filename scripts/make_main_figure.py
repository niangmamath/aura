"""Figure principale de l'article AURA (2 panneaux).

  (a) Distribution de auto_rmse_h100 par controleur (regime_switch, n=20, W gele).
  (b) Distribution de lambda_max par controleur. Ligne horizontale lambda=0.

Lit phase10a_raw.csv uniquement - pas de re-entrainement.
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "phase10a" / "phase10a_raw.csv"
OUT_PDF = ROOT / "docs" / "figures" / "main_result.pdf"
OUT_PNG = ROOT / "docs" / "figures" / "main_result.png"
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.2, "figure.dpi": 150,
})

df = pd.read_csv(RAW)
order = ["fixed", "hybrid", "entropy"]
labels = ["fixed\n(baseline)", "hybrid\n(novelty+error)", "entropy\n(out. volatility)"]
colors = ["#888888", "#4C72B0", "#C44E52"]

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
positions = np.arange(len(order))
rng = np.random.default_rng(0)

# --- (a) h100 ---
ax = axes[0]
for i, ctrl in enumerate(order):
    vals = df.loc[df["controller"] == ctrl, "auto_rmse_h100"].to_numpy()
    jitter = rng.uniform(-0.12, 0.12, size=len(vals))
    ax.scatter(positions[i] + jitter, vals, s=14, color=colors[i],
               alpha=0.55, edgecolors="none", zorder=2)
    q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
    ax.plot([positions[i] - 0.28, positions[i] + 0.28], [med, med],
            color=colors[i], lw=2.0, zorder=3)
    ax.plot([positions[i], positions[i]], [q1, q3], color=colors[i], lw=1.0, zorder=3)
    ax.scatter([positions[i]], [vals.mean()], marker="D", s=22,
               color="white", edgecolors=colors[i], lw=1.2, zorder=4)
y_top = df["auto_rmse_h100"].max() * 1.05
ax.plot([0, 2], [y_top, y_top], color="black", lw=0.7)
ax.text(1.0, y_top * 1.03, "p = 0.003, d = 0.87", ha="center", va="bottom", fontsize=8)
y_top2 = y_top * 0.92
ax.plot([0, 1], [y_top2, y_top2], color="black", lw=0.7)
ax.text(0.5, y_top2 * 1.02, "p = 0.027, d = 0.61", ha="center", va="bottom",
        fontsize=7, color="#444")
ax.set_xticks(positions); ax.set_xticklabels(labels)
ax.set_ylabel(r"$\mathrm{RMSE}_{h=100}$ (auto-regressive)")
ax.set_title("(a) Long-horizon forecasting error", loc="left")
ax.set_ylim(0, y_top * 1.18)

# --- (b) lambda ---
ax = axes[1]
for i, ctrl in enumerate(order):
    vals = df.loc[df["controller"] == ctrl, "lambda_max"].to_numpy()
    jitter = rng.uniform(-0.12, 0.12, size=len(vals))
    pos_mask = vals > 0
    ax.scatter(positions[i] + jitter[~pos_mask], vals[~pos_mask], s=14,
               color=colors[i], alpha=0.5, edgecolors="none", zorder=2)
    ax.scatter(positions[i] + jitter[pos_mask], vals[pos_mask], s=22,
               color=colors[i], alpha=0.95, edgecolors="black", lw=0.5, zorder=3)
    q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
    ax.plot([positions[i] - 0.28, positions[i] + 0.28], [med, med],
            color=colors[i], lw=2.0, zorder=4)
    ax.plot([positions[i], positions[i]], [q1, q3], color=colors[i], lw=1.0, zorder=4)
    frac = int(pos_mask.sum())
    ax.text(positions[i], 0.045, f"{frac}/{len(vals)} $\\lambda>0$",
            ha="center", va="bottom", fontsize=7.5, color=colors[i], fontweight="bold")
ax.axhline(0, color="black", lw=0.6, ls="--", zorder=1)
ax.set_xticks(positions); ax.set_xticklabels(labels)
ax.set_ylabel(r"$\lambda_{\max}$ (two-trajectory estimator)")
ax.set_title("(b) Lyapunov exponent at convergence", loc="left")
ax.set_ylim(-0.055, 0.06)

fig.text(0.5, -0.02,
         "n = 20 seeds per controller · AURAv2 · $W_\\mathrm{rec}$ frozen at $\\rho = 0.9$ · regime-switching task",
         ha="center", va="top", fontsize=8, color="#444")

fig.savefig(OUT_PDF, bbox_inches="tight")
fig.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
print(f"Written : {OUT_PDF}")
print(f"Written : {OUT_PNG}")
