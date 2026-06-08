#!/usr/bin/env python
"""FIG 3-X: TADSP Module — K-Matrix + Ray-CBF + Top-k + UV Rescue pipeline.
Nature-figure style: schematic-led composite, clean flat design.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

P = {
    "k_border":  "#4A7090", "k_fill":    "#EEF2F6",
    "r_border":  "#3A6B9F", "r_fill":    "#F0F4F8",
    "t_border":  "#4A8070", "t_fill":    "#F0F7F4",
    "u_border":  "#B09050", "u_fill":    "#FDF8F0",
    "red":       "#B55540", "green":     "#4A8050",
    "dark":      "#2D2825", "grey":      "#8A8580",
    "lgt":       "#E8E5E0", "white":     "#FFFFFF",
    "bg":        "#FDFCFB",
}

fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.8))
ax.set_xlim(0, 14); ax.set_ylim(0, 9.5); ax.axis("off")

def rbox(x, y, w, h, fc, ec, lw=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=3",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))

def arrow(x1, y1, x2, y2, c=P["dark"], lw=1.0, ls="-", r=0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=c, lw=lw, linestyle=ls,
                        connectionstyle=f"arc3,rad={r}"))

def T(x, y, t, fs=7, c=P["dark"], b=False, i=False, ha="center"):
    ax.text(x, y, t, ha=ha, va="center", fontsize=fs, color=c,
            fontweight="bold" if b else "normal", style="italic" if i else "normal")

# ======= TITLE BAR =======
rbox(0.3, 9.0, 13.4, 0.35, P["r_fill"], P["r_border"], 0)
T(7.0, 9.17, "Module 2: TADSP — Topology-Aware Differentiable Safety Projection", 8.5, "#FFFFFF", b=True)

# ======= INPUT LABEL =======
T(0.7, 8.2, "a_health", 7, P["dark"], b=True)
arrow(1.1, 8.2, 2.0, 8.2)

# ═══════════════════════════════════
# STAGE 1: K-Matrix
# ═══════════════════════════════════
rbox(2.0, 6.8, 2.8, 2.8, P["k_fill"], P["k_border"], 1.3)
rbox(2.0, 9.3, 2.8, 0.28, P["k_border"], P["k_border"], 0)
T(3.4, 9.44, "K-Matrix Prediction", 6.8, "#FFFFFF", b=True)

# Mini matrix diagram
for i in range(5):
    for j in range(5):
        v = abs(i-j)  # diagonal-dominant pattern
        alpha = 0.15 + 0.25 * (4 - v) / 4
        shade = plt.cm.Blues(0.3 + 0.5 * alpha)
        rect = mpatches.Rectangle((3.95 + j*0.22, 8.15 - i*0.22), 0.18, 0.18,
                                   facecolor=shade, edgecolor="#B0C0D0", lw=0.3, zorder=4)
        ax.add_patch(rect)
T(3.4, 8.02, "K (34x34)", 5.5, P["k_border"])
# Vector arrows
arrow(4.3, 7.5, 4.6, 7.5, P["grey"], 0.8)
rbox(4.0, 7.1, 0.5, 0.8, P["white"], P["grey"], 0.6)
T(4.25, 7.5, "a", 5, P["grey"])
rbox(4.7, 7.1, 0.5, 0.8, P["white"], P["grey"], 0.6)
T(4.95, 7.5, "v", 5, P["grey"])
arrow(5.0, 7.5, 5.3, 7.5, P["grey"], 0.8)

T(3.4, 6.95, "v = v0 + K * P(a)", 5.5, P["dark"])

arrow(4.8, 8.2, 5.8, 8.2)

# ═══════════════════════════════════
# STAGE 2: Ray-CBF
# ═══════════════════════════════════
rbox(5.8, 6.8, 2.8, 2.8, P["r_fill"], P["r_border"], 1.3)
rbox(5.8, 9.3, 2.8, 0.28, P["r_border"], P["r_border"], 0)
T(7.2, 9.44, "Ray-CBF Safety Projection", 6.8, "#FFFFFF", b=True)

# Ratio visualization — geometric bars
bars_r = [0.95, 0.82, 0.68, 0.55, 0.91]  # safety ratios for 5 buses
bar_x = [6.3, 6.7, 7.1, 7.5, 7.9]
for i, (bx, br) in enumerate(zip(bar_x, bars_r)):
    fc = P["r_border"] if br == min(bars_r) else "#C0D0E0"
    rect = mpatches.Rectangle((bx-0.14, 7.6), 0.24, br*1.0, facecolor=fc,
                               edgecolor="#8899AA", lw=0.4, zorder=3)
    ax.add_patch(rect)
    T(bx, 7.52, f"r{i+1}", 4.5, P["grey"])

# λ annotation
T(7.5, 7.2, "  = min{1, r_1...r_n}", 5.5, P["r_border"], b=True)
T(6.3, 7.2, "  = 0.55", 5.5, P["red"], b=True)

# Mini geometry: safe/unsafe comparison
# Safe arrow (inside)
arrow(6.5, 8.7, 7.0, 8.7, P["green"], 1.2)
T(6.75, 8.82, "=1", 5, P["green"])
# Unsafe arrow with projection
arrow(7.4, 8.7, 8.5, 8.7, P["red"], 1.0, "-")
ax.plot(8.5, 8.7, "x", color=P["red"], markersize=5)
# Dashed projected
arrow(7.4, 8.7, 8.0, 8.7, P["r_border"], 1.2, (0, (5,3)))
T(7.7, 8.82, "<1", 5, P["r_border"], b=True)

T(7.2, 6.95, "a_proj =    a_health", 5.5, P["dark"])

arrow(8.6, 8.2, 9.6, 8.2)

# ═══════════════════════════════════
# STAGE 3: Top-k Selection
# ═══════════════════════════════════
rbox(9.6, 6.8, 2.2, 2.8, P["t_fill"], P["t_border"], 1.3)
rbox(9.6, 9.3, 2.2, 0.28, P["t_border"], P["t_border"], 0)
T(10.7, 9.44, "Top-k Selection", 6.8, "#FFFFFF", b=True)

# Scoring formula
T(10.7, 8.8, "score_b =", 6, P["dark"])
T(10.7, 8.48, "|V - V_bound|", 6, P["red"], b=True)
T(10.7, 8.18, "+   *  |K_bj|", 6, P["t_border"], b=True)

# Top-k visualization: 7 circles, 3 highlighted
for i, c in enumerate([0,0,1,0,1,0,1]):  # 1=selected
    xo = 10.1 + i * 0.22
    fc = P["t_border"] if c else "none"
    ec = P["t_border"] if c else P["lgt"]
    ax.add_patch(plt.Circle((xo, 7.6), 0.08, facecolor=fc, edgecolor=ec, lw=0.8, zorder=4))

T(10.7, 7.35, "Top-k  Active Set", 5.5, P["t_border"], b=True)
T(10.7, 7.1, "O(n )  O(kn)", 5.5, P["t_border"], b=True)
T(10.7, 6.95, "CRR = 1-k/n", 5, P["grey"])

arrow(11.8, 8.2, 12.6, 8.2)

# ═══════════════════════════════════
# STAGE 4: UV Rescue
# ═══════════════════════════════════
rbox(12.6, 6.8, 1.5, 2.8, P["u_fill"], P["u_border"], 1.3)
rbox(12.6, 9.3, 1.5, 0.28, P["u_border"], P["u_border"], 0)
T(13.35, 9.44, "UV Rescue", 6.5, "#FFFFFF", b=True)

# Bus icon with low voltage
T(13.35, 8.7, "V<0.95", 5.5, P["red"], b=True)
# Reduce charge icon
T(13.35, 8.3, "charge", 5.5, P["grey"])
arrow(13.35, 8.1, 13.35, 7.8, P["u_border"], 1.0)
# Allow discharge icon
T(13.35, 7.5, "discharge", 5.5, P["grey"])
arrow(13.35, 7.3, 13.35, 7.0, P["u_border"], 1.0, (0, (4,2)))

T(13.35, 6.95, "a_safe", 6, P["dark"], b=True)

arrow(13.35, 6.7, 13.35, 6.1)

# ======= OUTPUT =======
rbox(11.5, 5.6, 3.5, 0.5, P["white"], P["dark"], 1.2)
T(13.25, 5.85, "a_safe    Environment", 7, P["dark"], b=True)

# ═══════════════════════════════════
# BOTTOM CONTEXT STRIP
# ═══════════════════════════════════
ax.plot([0.5, 13.5], [5.3, 5.3], color=P["lgt"], lw=0.6)

# Left vignette: Training
rbox(0.5, 3.5, 3.8, 1.6, P["white"], P["lgt"], 0.8)
T(2.4, 4.85, "Training", 6.5, P["dark"], b=True)
T(2.4, 4.45, "Actor update:  L = -Q(s, safe_action(s,a))", 5.2, P["dark"])
T(2.4, 4.15, "+   (1- ) penalty when  <1", 5.2, P["dark"])
T(2.4, 3.85, "Gradient propagates through  — differentiable", 5, P["r_border"], i=True)

# Center vignette: Inference
rbox(5.1, 3.5, 3.8, 1.6, P["white"], P["lgt"], 0.8)
T(7.0, 4.85, "Inference", 6.5, P["dark"], b=True)
T(7.0, 4.45, "  1.0 in >95% of decision steps", 5.2, P["dark"])
T(7.0, 4.15, "Baseline policy already grid-friendly", 5.2, P["dark"])
T(7.0, 3.85, "Safety projection = preventive, not active", 5, P["r_border"], i=True)

# Right vignette: Scalability
rbox(9.7, 3.5, 3.8, 1.6, P["white"], P["lgt"], 0.8)
T(11.6, 4.85, "Scalability", 6.5, P["dark"], b=True)
T(11.6, 4.45, "k=10 fixed as network grows 34  123  ...", 5.2, P["dark"])
T(11.6, 4.15, "Cost grows O(kn) not O(n )", 5.2, P["dark"])
T(11.6, 3.85, "CRR = 1-k/n increases with network size", 5, P["t_border"], i=True)

# ═══════════════════════════════════
# BOTTOM SIGNATURE
# ═══════════════════════════════════
T(7.0, 2.0, "All operations are element-wise (clip, divide, min, sort) — fully differentiable, no external solver dependency",
  5.5, P["grey"], i=True)

plt.tight_layout(pad=0.3)

def save(fig, name):
    for ext in ["svg", "pdf"]: fig.savefig(f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(f"{name}.png", dpi=400, bbox_inches="tight")

save(fig, "fig_ch3_tadsp_module")
print("Saved: fig_ch3_tadsp_module.{svg,pdf,png}")
plt.close()
