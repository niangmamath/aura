"""Figure Phase 19 / 19ter : AURAv2 vs Transformer baselines."""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = pathlib.Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

d19 = pd.read_csv("results/phase19/phase19_raw.csv")
d19ter = pd.read_csv("results/phase19ter/phase19ter_raw.csv")
p16 = pd.read_csv("results/phase16/phase16_raw.csv")
p18 = pd.read_csv("results/phase18/phase18_raw.csv")

def gather(task: str):
    rows = []
    if task == "regime_switch_3":
        sub = p16[(p16.task == task) & (p16.controller == "entropy")]
        rows.append(("AURAv2-AR\n(entropy)", sub.auto_rmse_h100.values))
        sub = p16[(p16.task == task) & (p16.controller == "fixed")]
        rows.append(("AURAv2-AR\n(fixed)", sub.auto_rmse_h100.values))
    else:
        sub = p18[(p18.task == task) & (p18.controller == "fixed")]
        rows.append(("AURAv2-AR\n(fixed)", sub.auto_rmse_h100.values))
        sub = p18[(p18.task == task) & (p18.controller == "entropy")]
        rows.append(("AURAv2-AR\n(entropy)", sub.auto_rmse_h100.values))
    sub = d19ter[(d19ter.task == task) & (d19ter.controller == "fixed")]
    rows.append(("AURAv2-direct\n(fixed)", sub.rmse_h100_direct.values))
    for m in ("PatchTST", "Informer", "Autoformer"):
        sub = d19[(d19.task == task) & (d19.model == m)]
        rows.append((m, sub.auto_rmse_h100.values))
    return rows

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
tasks = [("regime_switch_3", "Synthetic (regime_switch_3)"),
         ("nab_machine_temp", "Real (nab_machine_temp)")]

for ax, (task, title) in zip(axes, tasks):
    rows = gather(task)
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    positions = np.arange(len(values))
    colors = ["#2b7bba"] * 3 + ["#d1495b"] * 3
    bp = ax.boxplot(values, positions=positions, widths=0.55,
                     patch_artist=True, showmeans=True,
                     meanprops={"marker": "D", "markerfacecolor": "white",
                                "markeredgecolor": "black", "markersize": 6})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.65)
    for i, v in enumerate(values):
        ax.scatter([positions[i]] * len(v) + np.random.uniform(-0.1, 0.1, len(v)),
                   v, s=14, color="black", alpha=0.45, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("RMSE at horizon 100")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.axvline(2.5, color="gray", linestyle=":", alpha=0.6)

axes[0].text(1, axes[0].get_ylim()[1] * 0.95, "AURA family", fontsize=9,
              color="#2b7bba", ha="center")
axes[0].text(4, axes[0].get_ylim()[1] * 0.95, "Transformers", fontsize=9,
              color="#d1495b", ha="center")

fig.suptitle("AURAv2 vs modern Transformer forecasters (Phases 16, 18, 19, 19ter)",
              fontsize=12, y=1.02)
fig.tight_layout()
for ext in ("png", "pdf"):
    p = OUT / f"phase19_comparison.{ext}"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    print(f"wrote {p}")
