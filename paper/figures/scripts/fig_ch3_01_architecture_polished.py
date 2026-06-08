#!/usr/bin/env python
"""Polished FIG 3-1 architecture schematic.

Backend: Python / matplotlib only.
The figure follows SPEC_FIG_ARCHITECTURE.md while keeping labels sparse.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})


P = {
    "blue": "#214F7A",
    "blue_fill": "#E7F0F7",
    "blue_soft": "#F3F8FC",
    "red": "#9E4643",
    "red_fill": "#F7E8E6",
    "red_soft": "#FCF3F2",
    "green": "#2F8F4E",
    "green_fill": "#E5F4E8",
    "amber": "#B99045",
    "amber_fill": "#FFF8E9",
    "ink": "#252A2E",
    "muted": "#73777D",
    "line": "#454B52",
    "soft_line": "#B9BDC2",
    "paper": "#FFFFFF",
    "actor": "#F5F6F7",
}


def setup():
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def box(ax, xy, wh, fc, ec, lw=1.0, radius=0.018, z=2):
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=7, color=None, weight="normal", ha="center",
         va="center", style="normal", z=5):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color or P["ink"],
        fontweight=weight,
        ha=ha,
        va=va,
        fontstyle=style,
        zorder=z,
    )


def arrow(ax, p0, p1, color=None, lw=1.15, dashed=False, rad=0.0, ms=9, z=4):
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color or P["line"],
        linestyle=(0, (4, 2)) if dashed else "solid",
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def title_bar(ax, x, y, w, h, color, label, sublabel=None):
    box(ax, (x, y), (w, h), color, color, lw=0.0, radius=0.015, z=3)
    text(ax, x + 0.025, y + h * 0.58, label, size=7.4, color=P["paper"],
         weight="bold", ha="left")
    if sublabel:
        text(ax, x + w - 0.025, y + h * 0.58, sublabel, size=5.8,
             color=P["paper"], ha="right")


def layer_stack(ax, x, y):
    widths = [0.038, 0.038, 0.038]
    for i, w in enumerate(widths):
        xx = x + i * 0.070
        box(ax, (xx, y), (w, 0.035), P["paper"], P["muted"], lw=0.75, radius=0.006)
        if i < 2:
            arrow(ax, (xx + w, y + 0.0175), (xx + 0.070, y + 0.0175),
                  color=P["soft_line"], lw=0.7, ms=6)


def battery_icon(ax, x, y, scale, color):
    ax.add_patch(patches.Rectangle((x, y), 0.055 * scale, 0.030 * scale,
                                   ec=color, fc="none", lw=1.0, zorder=5))
    ax.add_patch(patches.Rectangle((x + 0.055 * scale, y + 0.010 * scale),
                                   0.007 * scale, 0.010 * scale,
                                   ec=color, fc=color, lw=0.8, zorder=5))
    ax.add_patch(patches.Rectangle((x + 0.006 * scale, y + 0.006 * scale),
                                   0.030 * scale, 0.018 * scale,
                                   ec="none", fc=color, alpha=0.22, zorder=4))


def grid_icon(ax, x, y, scale, color):
    pts = [(0, 0), (0.035, 0.026), (0.072, 0.006), (0.038, -0.030), (0.095, -0.035)]
    pts = [(x + px * scale, y + py * scale) for px, py in pts]
    for i, j in [(0, 1), (1, 2), (1, 3), (3, 4)]:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                color=color, lw=0.9, zorder=5)
    for k, (px, py) in enumerate(pts):
        ec = P["green"] if k in (3, 4) else color
        ax.add_patch(patches.Circle((px, py), 0.008 * scale, ec=ec, fc=P["paper"],
                                    lw=1.0, zorder=6))


def env_icon(ax, x, y, scale):
    ax.add_patch(patches.Circle((x, y), 0.034 * scale, ec=P["amber"], fc=P["paper"], lw=1.0, zorder=5))
    ax.plot([x - 0.020 * scale, x + 0.020 * scale], [y, y], color=P["amber"], lw=0.8, zorder=6)
    ax.plot([x, x], [y - 0.020 * scale, y + 0.020 * scale], color=P["amber"], lw=0.8, zorder=6)


def draw():
    fig, ax = setup()

    # Top policy row.
    box(ax, (0.300, 0.875), (0.420, 0.070), P["actor"], P["soft_line"], lw=0.9)
    text(ax, 0.350, 0.910, "State", size=7.0, weight="bold", color=P["ink"])
    text(ax, 0.417, 0.910, "s_t", size=6.6, color=P["muted"])
    arrow(ax, (0.438, 0.910), (0.485, 0.910), color=P["soft_line"], lw=0.8, ms=7)
    text(ax, 0.540, 0.912, "TD3 Actor", size=6.8, weight="bold", color=P["ink"])
    layer_stack(ax, 0.610, 0.880)

    # Main modules.
    box(ax, (0.065, 0.560), (0.585, 0.230), P["blue_fill"], P["blue"], lw=1.35)
    title_bar(ax, 0.065, 0.738, 0.585, 0.052, P["blue"], "Module 1: DA-BHF",
              "battery-side filter")
    battery_icon(ax, 0.105, 0.662, 1.45, P["blue"])
    box(ax, (0.195, 0.625), (0.170, 0.070), P["paper"], P["blue"], lw=0.8, radius=0.012)
    box(ax, (0.400, 0.625), (0.170, 0.070), P["paper"], P["blue"], lw=0.8, radius=0.012)
    text(ax, 0.280, 0.664, "Cost model", size=6.3, weight="bold", color=P["blue"])
    text(ax, 0.485, 0.664, "Health gate", size=6.3, weight="bold", color=P["blue"])
    arrow(ax, (0.365, 0.660), (0.400, 0.660), color=P["blue"], lw=1.0, ms=7)
    text(ax, 0.355, 0.590, "Per-EV scale", size=5.6, color=P["blue"])
    text(ax, 0.485, 0.590, "interpretable", size=5.6, color=P["blue"])

    box(ax, (0.065, 0.285), (0.585, 0.235), P["red_fill"], P["red"], lw=1.35)
    title_bar(ax, 0.065, 0.468, 0.585, 0.052, P["red"], "Module 2: TADSP",
              "grid-side projection")
    grid_icon(ax, 0.118, 0.390, 1.55, P["red"])
    box(ax, (0.195, 0.350), (0.170, 0.075), P["paper"], P["red"], lw=0.8, radius=0.012)
    box(ax, (0.400, 0.350), (0.170, 0.075), P["paper"], P["green"], lw=0.9, radius=0.012)
    text(ax, 0.280, 0.392, "Ray-CBF", size=6.3, weight="bold", color=P["red"])
    text(ax, 0.485, 0.392, "Top-k", size=6.3, weight="bold", color=P["green"])
    arrow(ax, (0.365, 0.388), (0.400, 0.388), color=P["red"], lw=1.0, ms=7)
    text(ax, 0.330, 0.315, "power-flow scale", size=5.6, color=P["red"])
    text(ax, 0.500, 0.315, "differentiable", size=5.6, color=P["red"])

    # Environment column.
    box(ax, (0.745, 0.410), (0.190, 0.280), P["amber_fill"], P["amber"], lw=1.15)
    env_icon(ax, 0.840, 0.610, 1.25)
    text(ax, 0.840, 0.552, "V2G", size=7.2, weight="bold", color=P["ink"])
    text(ax, 0.840, 0.522, "Environment", size=7.2, weight="bold", color=P["ink"])
    text(ax, 0.840, 0.475, "reward, next state", size=5.8, color=P["muted"])

    # Flow arrows and sparse labels.
    arrow(ax, (0.500, 0.875), (0.340, 0.790), color=P["line"], lw=1.05, rad=0.12)
    text(ax, 0.380, 0.835, "a_raw", size=6.4, color=P["ink"], weight="bold")
    arrow(ax, (0.355, 0.560), (0.355, 0.520), color=P["line"], lw=1.05)
    text(ax, 0.390, 0.540, "a_health", size=6.1, color=P["ink"], weight="bold", ha="left")
    arrow(ax, (0.650, 0.405), (0.745, 0.505), color=P["line"], lw=1.05)
    text(ax, 0.695, 0.455, "a_safe", size=6.2, color=P["ink"], weight="bold")
    arrow(ax, (0.935, 0.520), (0.715, 0.910), color=P["soft_line"], lw=0.8, dashed=True, rad=0.30, ms=7)
    text(ax, 0.885, 0.785, "feedback", size=5.4, color=P["muted"], style="italic")

    # Decoupling cue.
    ax.plot([0.690, 0.690], [0.310, 0.765], color=P["soft_line"], lw=0.8, ls=(0, (3, 3)))
    text(ax, 0.705, 0.700, "decoupled", size=5.8, color=P["muted"], ha="left", style="italic")
    text(ax, 0.705, 0.672, "no shared", size=5.1, color=P["muted"], ha="left")
    text(ax, 0.705, 0.650, "parameters", size=5.1, color=P["muted"], ha="left")
    text(ax, 0.705, 0.367, "no shared", size=5.1, color=P["muted"], ha="left")
    text(ax, 0.705, 0.345, "gradients", size=5.1, color=P["muted"], ha="left")

    # Innovation strip.
    box(ax, (0.160, 0.105), (0.680, 0.095), P["green_fill"], P["green"], lw=1.15, radius=0.015)
    text(ax, 0.205, 0.153, "Key contribution", size=6.2, color=P["green"], weight="bold", ha="left")
    text(ax, 0.505, 0.153, "Topology-aware constraint selection", size=6.2,
         color=P["ink"], weight="bold")
    text(ax, 0.775, 0.153, "O(n^2) to O(k n)", size=6.4, color=P["green"], weight="bold")
    arrow(ax, (0.485, 0.285), (0.485, 0.200), color=P["green"], lw=1.2, dashed=True, ms=8)

    # Subtle scale labels, not prose-heavy.
    text(ax, 0.075, 0.820, "policy", size=5.6, color=P["muted"], ha="left", style="italic")
    text(ax, 0.075, 0.540, "electrochemical", size=5.6, color=P["blue"], ha="left", style="italic")
    text(ax, 0.075, 0.265, "power-flow", size=5.6, color=P["red"], ha="left", style="italic")

    return fig


def save(fig):
    base = OUT / "fig_ch3_01_architecture_polished"
    fig.savefig(f"{base}.svg", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(f"{base}.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(f"{base}.png", dpi=400, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


if __name__ == "__main__":
    save(draw())
    print(f"Wrote {OUT / 'fig_ch3_01_architecture_polished.*'}")
