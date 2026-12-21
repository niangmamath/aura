"""AURAv2 architecture - clean conference-style diagram."""
from __future__ import annotations
import pathlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
})

OUT = pathlib.Path("docs/figures"); OUT.mkdir(parents=True, exist_ok=True)

# Palette: muted, print-friendly
C_MAIN = "#2d4a6b"       # dark blue, trainable BPTT path
C_FILL_MAIN = "#e8eff6"
C_MEM = "#8a5a2b"        # brown, slow memory
C_FILL_MEM = "#f6ecde"
C_CTRL = "#a83243"       # dark red, detached controller
C_FILL_CTRL = "#f7e3e6"
C_IO = "#2f2f2f"
C_FILL_IO = "#f3f3f3"

fig, ax = plt.subplots(figsize=(11.5, 6.2))
W, H = 100, 58
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def rbox(x, y, w, h, label, fc=C_FILL_MAIN, ec=C_MAIN, fs=11, bold=False):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.6",
        linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x + w/2, y + h/2, label,
            ha="center", va="center",
            fontsize=fs, fontweight=("bold" if bold else "normal"),
            color=ec, zorder=4)


def arrow(x1, y1, x2, y2, color="black", lw=1.4, dashed=False,
          text=None, text_pos=None, text_color=None, fs=9):
    ls = (0, (4.5, 3)) if dashed else "-"
    a = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
        linewidth=lw, color=color, linestyle=ls, zorder=2,
        shrinkA=2, shrinkB=2,
    )
    ax.add_patch(a)
    if text:
        tp = text_pos if text_pos is not None else ((x1+x2)/2, (y1+y2)/2 + 1.5)
        ax.text(tp[0], tp[1], text, ha="center", va="center",
                color=text_color or color, fontsize=fs, style="italic",
                zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def ortho(points, color="black", lw=1.4, dashed=False, arrow_end=True):
    """Orthogonal polyline connecting a list of (x, y) points."""
    ls = (0, (4.5, 3)) if dashed else "-"
    for i in range(len(points) - 1):
        (x1, y1), (x2, y2) = points[i], points[i + 1]
        is_last = (i == len(points) - 2)
        if arrow_end and is_last:
            a = FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>",
                mutation_scale=14, linewidth=lw,
                color=color, linestyle=ls, zorder=2,
                shrinkA=0, shrinkB=2,
            )
            ax.add_patch(a)
        else:
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw,
                    linestyle=ls, zorder=2)


# ---------- Title ----------
ax.text(W/2, H - 2.5, "AURAv2 architecture",
        ha="center", fontsize=14, fontweight="bold", color=C_IO)
ax.text(W/2, H - 5.5,
        r"$\mathbf{solid}$: BPTT path (trainable)      "
        r"$\mathbf{dashed\ red}$: detached control (no gradient)",
        ha="center", fontsize=9.5, color="#555555")

# ---------- Top row: fast recurrent path ----------
# geometry
y_top = 34
hbox = 8
# boxes
rbox(2,  y_top, 10, hbox, r"$x_t$",              fc=C_FILL_IO,  ec=C_IO,  bold=True)
rbox(18, y_top, 18, hbox,
     r"$\mathrm{pre}_t = g_t\, W\, h_{t-1}$" + "\n"
     r"$+\, U\, x_t + V\, m_{t-1}$",            fc=C_FILL_MAIN, ec=C_MAIN)
rbox(42, y_top, 12, hbox, r"$h_t = \tanh(\mathrm{pre}_t)$",
                                                 fc=C_FILL_MAIN, ec=C_MAIN, bold=True)
rbox(60, y_top, 12, hbox, r"$[\,h_t\, ;\, m_t\,]$", fc=C_FILL_IO,  ec=C_IO)
rbox(78, y_top, 10, hbox, "Readout\n(MLP)",       fc=C_FILL_IO,  ec=C_IO)
rbox(92, y_top, 6,  hbox, r"$y_t$",              fc=C_FILL_IO,  ec=C_IO, bold=True)

# forward arrows (horizontal)
arrow(12, y_top + hbox/2, 18, y_top + hbox/2)
arrow(36, y_top + hbox/2, 42, y_top + hbox/2)
arrow(54, y_top + hbox/2, 60, y_top + hbox/2)
arrow(72, y_top + hbox/2, 78, y_top + hbox/2)
arrow(88, y_top + hbox/2, 92, y_top + hbox/2)

# recurrent loop h_{t-1}: h_t top -> loop back to pre_t top
ortho([(48, y_top + hbox), (48, y_top + hbox + 4.5),
       (27, y_top + hbox + 4.5), (27, y_top + hbox)],
      color=C_MAIN, lw=1.2)
ax.text(37.5, y_top + hbox + 5.5, r"$h_{t-1}$",
        ha="center", fontsize=10, color=C_MAIN, style="italic")

# ---------- Slow memory channel ----------
y_mem = 19
rbox(38, y_mem, 20, 6,
     r"$m_t = (1-\beta)\, m_{t-1} + \beta\, h_t$" + r"   $(\beta = 0.04)$",
     fc=C_FILL_MEM, ec=C_MEM, fs=10)

# h_t (bottom) -> m_t (right-top) : single clean vertical
ortho([(48, y_top), (48, y_mem + 6)], color=C_MEM, lw=1.2)
ax.text(45, (y_top + y_mem + 6) / 2 + 0.5, r"$\beta\, h_t$",
        color=C_MEM, fontsize=9, style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

# m_t -> concat [h_t;m_t]  (feed into readout path)
ortho([(58, y_mem + 3), (66, y_mem + 3), (66, y_top)],
      color=C_MEM, lw=1.2)
ax.text(62, y_mem + 1.5, r"$m_t$", color=C_MEM, fontsize=9, style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

# m_{t-1} -> pre_t  (left loop)
ortho([(38, y_mem + 3), (14, y_mem + 3), (14, y_top)],
      color=C_MEM, lw=1.2)
ax.text(22, y_mem + 4.5, r"$V\, m_{t-1}$", color=C_MEM, fontsize=9,
        style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

# ---------- Controller (bottom) ----------
y_ctl = 3
# container with header space on top
ax.add_patch(FancyBboxPatch((1, y_ctl - 1.5), 98, 11,
    boxstyle="round,pad=0.35,rounding_size=0.8",
    linewidth=1.3, edgecolor=C_CTRL, facecolor=C_FILL_CTRL, zorder=1))
ax.text(50, y_ctl + 8.3, "Controller  (DETACHED from autograd)",
        color=C_CTRL, fontsize=10.5, fontweight="bold",
        va="center", ha="center")

# three inner boxes
rbox(8,  y_ctl + 1, 20, 5,
     r"$s_t = |\, y_{t-1} - y_{t-2}\,|$",
     fc="white", ec=C_CTRL, fs=10)
rbox(34, y_ctl + 1, 36, 5,
     r"$g_t = \mathrm{clip}\,(\,g_{t-1} + \eta\,(s_t - \mathrm{ref}),"
     r"\ [g_{\min},g_{\max}]\,)$",
     fc="white", ec=C_CTRL, fs=9.5)
rbox(76, y_ctl + 1, 16, 5, r"$g_t$  (scalar)",
     fc="white", ec=C_CTRL, fs=10.5, bold=True)

# inner arrows
arrow(28, y_ctl + 3.5, 34, y_ctl + 3.5, color=C_CTRL, dashed=True)
arrow(70, y_ctl + 3.5, 76, y_ctl + 3.5, color=C_CTRL, dashed=True)

# y_t box -> down -> left -> up into s_t (output volatility path)
ortho([(95, y_top), (95, 15), (18, 15), (18, y_ctl + 6)],
      color=C_CTRL, lw=1.3, dashed=True)
ax.text(55, 16.5, r"output volatility",
        color=C_CTRL, fontsize=9, style="italic",
        ha="center",
        bbox=dict(facecolor=C_FILL_CTRL, edgecolor="none", pad=1.5))

# g_t -> up -> left -> up into pre_t (gating the recurrence)
ortho([(84, y_ctl + 6), (84, y_top - 2), (27, y_top - 2), (27, y_top)],
      color=C_CTRL, lw=1.4, dashed=True)
ax.text(55, y_top - 1, r"$g_t$  (scalar gain, detached)",
        color=C_CTRL, fontsize=9.5, style="italic",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

plt.tight_layout()
for ext in ("png", "pdf"):
    p = OUT / f"architecture.{ext}"
    plt.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {p}")
