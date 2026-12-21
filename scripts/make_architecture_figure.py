"""Schema architectural AURAv2."""
from __future__ import annotations
import pathlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D

OUT = pathlib.Path("docs/figures"); OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 7.5))
ax.set_xlim(0, 100); ax.set_ylim(-2, 68); ax.axis("off")

BLUE = "#2b7bba"; GREY = "#555555"; RED = "#d1495b"; GREEN = "#2d7a3e"
LIGHT = "#f5f5f5"; LBLUE = "#e4eef5"; LRED = "#fae7eb"

def box(x, y, w, h, text, fc=LIGHT, ec="black", fs=10, bold=False):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                       linewidth=1.3, edgecolor=ec, facecolor=fc)
    ax.add_patch(b)
    weight = "bold" if bold else "normal"
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, fontweight=weight)

def arrow(x1, y1, x2, y2, color="black", style="-|>", lw=1.3, dashed=False,
          text=None, text_offset=(0, 1.5)):
    ls = (0, (4, 3)) if dashed else "-"
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                        mutation_scale=15, linewidth=lw,
                        color=color, linestyle=ls)
    ax.add_patch(a)
    if text:
        ax.text((x1+x2)/2 + text_offset[0], (y1+y2)/2 + text_offset[1],
                text, ha="center", fontsize=9, color=color, style="italic")

# Title
ax.text(50, 62, "AURAv2 architecture",
        ha="center", fontsize=15, fontweight="bold")
ax.text(50, 58.5, "Recurrent core + detached gain controller (edge of chaos)",
        ha="center", fontsize=10, color=GREY, style="italic")

# --- Top row: recurrent core (fast state h_t) ---
box(5, 40, 10, 7, "x_t\n(input)", fc=LIGHT, bold=True)
box(23, 40, 14, 10, "pre_t =\ng_t·W h_{t-1}\n+ U x_t + V m_{t-1}",
    fc=LBLUE, fs=10)
box(44, 40, 10, 10, "h_t\n= tanh(pre_t)", fc=LBLUE, bold=True, fs=11)
box(60, 40, 10, 10, "[h_t ; m_t]\nconcat", fc=LIGHT, fs=9)
box(76, 40, 10, 10, "Readout\n(2 MLP\nlayers)", fc=LIGHT, fs=10)
box(90, 40, 8, 7, "y_t\n(pred)", fc=LIGHT, bold=True)

arrow(15, 44, 23, 45)
arrow(37, 45, 44, 45)
arrow(54, 45, 60, 45)
arrow(70, 45, 76, 45)
arrow(86, 45, 90, 44)

# h_t -> h_{t-1} self loop
arrow(49, 50, 49, 53, lw=1.2)
ax.plot([49, 20], [53, 53], "k-", lw=1.2)
arrow(20, 53, 20, 50)
ax.text(34, 54.5, "h_{t-1}", ha="center", fontsize=9, color=GREY,
        style="italic")

# --- Slow memory channel m_t ---
box(40, 25, 22, 6,
    "m_t = (1-β) m_{t-1} + β h_t    (β = 0.04)",
    fc="#fff4e0", fs=10)
# h_t -> m_t
arrow(49, 40, 51, 31, lw=1.1)
ax.text(52.5, 35, "β h_t", fontsize=8, color=GREY, style="italic")
# m_{t-1} -> pre_t via V (bottom-left of pre box)
ax.plot([40, 28], [28, 28], "k-", lw=1.1)
ax.plot([28, 28], [28, 40], "k-", lw=1.1)
arrow(28, 40, 28, 40)
ax.text(24, 34, "V m_{t-1}", fontsize=8, color=GREY, style="italic")

# --- Controller (bottom, detached) ---
box(5, 7, 90, 13, "", fc=LRED, ec=RED)
ax.text(50, 17, "Controller (DETACHED from autograd)",
        ha="center", fontsize=11, color=RED, fontweight="bold")

box(10, 9, 15, 6, "s_t = |y_{t-1}\n− y_{t-2}|", fc="white", ec=RED, fs=9)
box(32, 9, 20, 6,
    "g_t = clip(g_{t-1}\n+ η (s_t − ref),  [g_min, g_max])",
    fc="white", ec=RED, fs=9)
box(58, 9, 12, 6, "g_t\n(scalar)", fc="white", ec=RED, fs=10, bold=True)

# y_{t-1}, y_{t-2} -> s_t
ax.plot([90, 90], [40, 16], color=RED, linestyle=(0, (4, 3)), lw=1.2)
ax.plot([90, 25], [16, 16], color=RED, linestyle=(0, (4, 3)), lw=1.2)
arrow(25, 14, 25, 15, color=RED, dashed=True)
ax.text(55, 20.5, "output volatility (volatility-driven signal, aka 'entropy')",
        fontsize=9, color=RED, style="italic")

arrow(25, 12, 32, 12, color=RED, dashed=True)
arrow(52, 12, 58, 12, color=RED, dashed=True)

# g_t -> pre_t (recurrent gate)
ax.plot([70, 70], [12, 36], color=RED, linestyle=(0, (4, 3)), lw=1.3)
ax.plot([70, 30], [36, 36], color=RED, linestyle=(0, (4, 3)), lw=1.3)
arrow(30, 36, 30, 40, color=RED, dashed=True)
ax.text(45, 37.5, "g_t   (scalar gain, detached)",
        fontsize=9, color=RED, style="italic")

# Legend line
ax.text(50, 5.5,
        "Solid = BPTT path (trainable);  Dashed red = detached control "
        "(no gradient flow)",
        ha="center", fontsize=9, color=GREY, style="italic")

# Property box
props = (
    "Jacobian:  J_t = D_t · g_t · W   with D_t = diag(1 − tanh²(pre_t))\n"
    "Lyapunov (mean-field):  λ_max ≈ log ρ(W) + E[log g_t] + "
    "E[log ||D_t||_op]\n"
    "Controller feedback:  s_t ↑  ⇒  g_t ↑  ⇒  tanh saturates  ⇒  "
    "D_t ↓  ⇒  s_t ↓\n"
    "Effect:  self-stabilizing at the edge of chaos  (λ_max ≈ 0)"
)
box(2, -1, 96, 5.5, "", fc="#eef6ee", ec=GREEN)
ax.text(4, 1.7, props, fontsize=8.5, color=GREEN, va="center",
        family="monospace")

plt.tight_layout()
for ext in ("png", "pdf"):
    p = OUT / f"architecture.{ext}"
    plt.savefig(p, dpi=170, bbox_inches="tight")
    print(f"wrote {p}")
