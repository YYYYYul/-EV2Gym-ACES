#!/usr/bin/env python
"""FIG 3-3: Ray-CBF Safety Projection — 2D geometric illustration.
Claim: Lambda scales an unsafe action back to the feasible boundary along the ray direction.
Archetype: schematic (single-panel geometry).
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.0,
    "legend.frameon": False,
})

PAL = {
    "blue":   "#0F4D92",
    "red":    "#B64342",
    "green":  "#8BCF8B",
    "gold":   "#D4A853",
    "grey":   "#767676",
    "dark":   "#272727",
    "lgt":    "#CFCECE",
}

fig, ax = plt.subplots(1, 1, figsize=(3.4, 3.2))
VMIN, VMAX = 0.95, 1.05

# ---- Feasible region ----
rect = mpatches.Rectangle((VMIN, VMIN), VMAX-VMIN, VMAX-VMIN,
    facecolor="#ECFDF5", edgecolor=PAL["dark"], linewidth=1.5, zorder=0)
ax.add_patch(rect)
ax.text(1.0, 1.068, "Feasible region", ha="center", fontsize=7, color=PAL["grey"], style="italic")
ax.text(1.0, 0.936, "[V_min, V_max]", ha="center", fontsize=6.5, color=PAL["grey"])

# ---- Origin ----
v0 = np.array([1.0, 1.0])
ax.plot(*v0, "o", color=PAL["dark"], markersize=6, zorder=5)
ax.annotate(r"$\mathbf{v}_0$", xy=v0, xytext=(0.965, 0.96), fontsize=8, color=PAL["dark"], ha="right")

# ---- Safe action (lambda=1) ----
d_safe = np.array([0.025, 0.030])
t_safe = v0 + d_safe
ax.annotate("", xy=t_safe, xytext=v0,
    arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=2.5, connectionstyle="arc3,rad=0"))
ax.text(t_safe[0]+0.008, t_safe[1]+0.005, r"$\lambda=1$", fontsize=7.5, color="#065F46", fontweight="bold")
ax.text(t_safe[0]+0.008, t_safe[1]-0.01, "Safe", fontsize=6, color=PAL["grey"])

# ---- Unsafe action (lambda<1) ----
d_unsafe = np.array([0.04, -0.07])
t_unsafe = v0 + d_unsafe        # would hit ~(1.04, 0.93) — outside
t_int = (VMIN - v0[1]) / d_unsafe[1]  # 0.05/0.07 ≈ 0.714
t_proj = v0 + t_int * d_unsafe   # ~(1.029, 0.95) — on boundary

# Original (unsafe) arrow — red solid
ax.annotate("", xy=t_unsafe, xytext=v0,
    arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.5, alpha=0.45))
ax.plot(*t_unsafe, "x", color=PAL["red"], markersize=8, markeredgewidth=2)

# Projected (safe) arrow — blue dashed
ax.annotate("", xy=t_proj, xytext=v0,
    arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=2.5, linestyle=(0, (5,3))))
ax.text(1.01, 0.96, r"$\lambda<1$", fontsize=7.5, color=PAL["blue"], fontweight="bold")
ax.text(1.01, 0.948, "Projected", fontsize=6, color=PAL["grey"])

# ---- Boundary guides ----
for v in [VMIN, VMAX]:
    ax.axhline(y=v, color=PAL["lgt"], linestyle=":", linewidth=0.6)
    ax.axvline(x=v, color=PAL["lgt"], linestyle=":", linewidth=0.6)

# ---- Axes ----
ax.set_xlim(0.90, 1.12); ax.set_ylim(0.90, 1.12)
ax.set_xlabel(r"$v_1$ (p.u.)", fontsize=8, color=PAL["dark"])
ax.set_ylabel(r"$v_2$ (p.u.)", fontsize=8, color=PAL["dark"])
ax.set_aspect("equal")

for s in ax.spines.values():
    s.set_color(PAL["grey"])
ax.tick_params(colors=PAL["grey"], labelsize=7)

plt.tight_layout(pad=0.4)

def save(fig, name):
    for ext in ["svg", "pdf"]:
        fig.savefig(f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(f"{name}.png", dpi=400, bbox_inches="tight")

save(fig, "fig_ch3_03_raycbf_geometry")
print("Saved: fig_ch3_03_raycbf_geometry.{svg,pdf,png}")
plt.close()
