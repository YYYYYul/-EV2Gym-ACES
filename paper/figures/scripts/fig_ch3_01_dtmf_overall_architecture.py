#!/usr/bin/env python
"""DTMF overall architecture schematic.

Figure contract
---------------
Core conclusion:
    DTMF separates EV-level degradation protection from bus-level voltage
    safety enforcement by placing two independent modules between the TD3
    actor and the V2G simulator.
Figure archetype:
    schematic-led composite with one dominant action pipeline.
Target output:
    IEEE/Nature-style editable SVG, PDF, and high-resolution PNG.
Backend:
    Python / matplotlib only.
Final size:
    7.2 x 4.9 in, single-column-friendly full-width method figure.
Panel map:
    a: closed-loop TD3-to-EV2Gym action pipeline.
    b: DA-BHF internal logic.
    c: TADSP internal logic and top-k complexity contribution.
Reviewer risk:
    Avoid visual ambiguity between the learned TD3 policy and the deterministic
    safety/health filters; keep the decoupling cue explicit.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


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
    "ink": "#20252B",
    "muted": "#6B7280",
    "line": "#374151",
    "soft": "#D6DAE0",
    "paper": "#FFFFFF",
    "actor_fill": "#F4F6F8",
    "actor_edge": "#6B7280",
    "m1": "#145A8D",
    "m1_fill": "#E6F0F8",
    "m1_tint": "#F4F9FC",
    "m2": "#A84743",
    "m2_fill": "#F8E8E6",
    "m2_tint": "#FCF3F2",
    "green": "#278A4B",
    "green_fill": "#E4F3E8",
    "amber": "#B7852A",
    "amber_fill": "#FFF6E4",
}


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.035, z=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=7, color=None, weight="normal", style="normal",
         ha="center", va="center", z=5):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color or P["ink"],
        fontweight=weight,
        fontstyle=style,
        ha=ha,
        va=va,
        zorder=z,
    )


def arrow(ax, start, end, color=None, lw=1.1, ls="solid", rad=0.0, ms=8, z=4):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color or P["line"],
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def title_bar(ax, x, y, w, h, color, title, subtitle):
    bar_h = 0.074
    ax.add_patch(Rectangle((x, y + h - bar_h), w, bar_h, fc=color, ec=color, lw=0, zorder=3))
    text(ax, x + 0.020, y + h - bar_h / 2, title, size=7.1, color=P["paper"],
         weight="bold", ha="left")
    text(ax, x + w - 0.020, y + h - bar_h / 2, subtitle, size=5.6, color=P["paper"],
         ha="right")


def tiny_network(ax, cx, cy, color, scale=1.0):
    pts = [
        (-0.040, 0.022), (-0.008, 0.042), (0.030, 0.020),
        (-0.020, -0.020), (0.045, -0.032),
    ]
    pts = [(cx + x * scale, cy + y * scale) for x, y in pts]
    for i, j in [(0, 1), (1, 2), (1, 3), (3, 4)]:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=color, lw=0.85, zorder=5)
    for k, (x, y) in enumerate(pts):
        fc = P["green_fill"] if k in (3, 4) else P["paper"]
        ec = P["green"] if k in (3, 4) else color
        ax.add_patch(Circle((x, y), 0.010 * scale, fc=fc, ec=ec, lw=0.85, zorder=6))


def battery_icon(ax, x, y, color):
    ax.add_patch(Rectangle((x, y), 0.072, 0.036, fc=P["paper"], ec=color, lw=1.0, zorder=5))
    ax.add_patch(Rectangle((x + 0.072, y + 0.012), 0.008, 0.012, fc=color, ec=color, lw=0, zorder=5))
    ax.add_patch(Rectangle((x + 0.007, y + 0.007), 0.037, 0.022, fc=color, ec="none", alpha=0.20, zorder=5))


def draw():
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top closed-loop policy header.
    box(ax, 0.180, 0.865, 0.640, 0.073, P["actor_fill"], P["soft"], lw=0.9, r=0.020)
    text(ax, 0.220, 0.902, "State", size=6.7, weight="bold", ha="left")
    text(ax, 0.304, 0.902, r"$s_t$", size=6.5, color=P["muted"])
    arrow(ax, (0.350, 0.902), (0.408, 0.902), color=P["soft"], lw=0.8, ms=6)
    text(ax, 0.465, 0.904, "TD3 Actor", size=7.1, weight="bold")
    text(ax, 0.572, 0.904, r"$\mu_\phi: \mathcal{S}\rightarrow\mathcal{A}$", size=6.1, color=P["muted"])
    for i, label in enumerate(["522", "128", "128", "150"]):
        x = 0.660 + i * 0.038
        box(ax, x, 0.884, 0.030, 0.032, P["paper"], P["actor_edge"], lw=0.55, r=0.006)
        text(ax, x + 0.015, 0.900, label, size=4.7, color=P["muted"])
        if i < 3:
            arrow(ax, (x + 0.030, 0.900), (x + 0.038, 0.900), color=P["soft"], lw=0.6, ms=4)

    # Module 1.
    box(ax, 0.060, 0.570, 0.590, 0.225, P["m1_fill"], P["m1"], lw=1.35, r=0.025)
    title_bar(ax, 0.060, 0.570, 0.590, 0.225, P["m1"],
              "Module 1: DA-BHF", "battery-side health filter")
    battery_icon(ax, 0.095, 0.635, P["m1"])
    box(ax, 0.205, 0.605, 0.175, 0.074, P["paper"], P["m1"], lw=0.75, r=0.012)
    box(ax, 0.430, 0.605, 0.170, 0.074, P["paper"], P["m1"], lw=0.75, r=0.012)
    text(ax, 0.292, 0.656, "Degradation cost", size=5.8, color=P["m1"], weight="bold")
    text(ax, 0.292, 0.632, r"$C_i^{deg}=E_i^{disch}c_{kWh}M_i$", size=4.9)
    text(ax, 0.515, 0.656, "SOC-aware gate", size=5.8, color=P["m1"], weight="bold")
    text(ax, 0.515, 0.632, "block risky discharge", size=5.0, color=P["m1"])
    arrow(ax, (0.380, 0.642), (0.430, 0.642), color=P["m1"], lw=0.95, ms=7)
    text(ax, 0.104, 0.596, "per-EV scale", size=5.0, color=P["m1"])
    text(ax, 0.545, 0.596, "auditable", size=5.0, color=P["m1"])

    # Module 2.
    box(ax, 0.060, 0.285, 0.590, 0.235, P["m2_fill"], P["m2"], lw=1.35, r=0.025)
    title_bar(ax, 0.060, 0.285, 0.590, 0.235, P["m2"],
              "Module 2: TADSP", "grid-side safety projection")
    tiny_network(ax, 0.130, 0.372, P["m2"], 1.12)
    box(ax, 0.205, 0.338, 0.175, 0.080, P["paper"], P["m2"], lw=0.75, r=0.012)
    box(ax, 0.430, 0.338, 0.170, 0.080, P["paper"], P["green"], lw=0.85, r=0.012)
    text(ax, 0.292, 0.394, "K-matrix + Ray-CBF", size=5.8, color=P["m2"], weight="bold")
    text(ax, 0.292, 0.370, r"$\hat v=v_0+KP(a)$", size=4.9)
    text(ax, 0.515, 0.394, "Top-k active set", size=5.8, color=P["green"], weight="bold")
    text(ax, 0.515, 0.370, r"$O(n^2)\rightarrow O(kn)$", size=5.1, color=P["green"], weight="bold")
    arrow(ax, (0.380, 0.378), (0.430, 0.378), color=P["m2"], lw=0.95, ms=7)
    box(ax, 0.245, 0.298, 0.315, 0.030, P["amber_fill"], P["amber"], lw=0.65, r=0.009)
    text(ax, 0.402, 0.313, r"UV rescue and power redistribution", size=5.1, color=P["m2"])
    text(ax, 0.150, 0.306, "per-bus scale", size=5.0, color=P["m2"])

    # Environment panel.
    box(ax, 0.760, 0.375, 0.180, 0.285, P["amber_fill"], P["amber"], lw=1.1, r=0.022)
    text(ax, 0.850, 0.610, "EV2Gym", size=7.2, weight="bold")
    text(ax, 0.850, 0.583, "V2G environment", size=6.4, weight="bold")
    text(ax, 0.850, 0.530, r"execute $\mathbf{a}^{safe}$", size=5.9, color=P["muted"])
    text(ax, 0.850, 0.493, r"return $r_t,\ s_{t+1}$", size=5.9, color=P["muted"])
    text(ax, 0.790, 0.445, "degradation", size=5.3, color=P["m1"], ha="left")
    text(ax, 0.790, 0.420, "voltage", size=5.3, color=P["m2"], ha="left")
    text(ax, 0.865, 0.445, "satisfaction", size=5.3, color=P["muted"], ha="left")
    text(ax, 0.865, 0.420, "profit", size=5.3, color=P["muted"], ha="left")

    # Main action flow.
    arrow(ax, (0.500, 0.865), (0.355, 0.795), lw=1.05, rad=0.10)
    text(ax, 0.385, 0.827, r"$\mathbf{a}^{raw}$", size=6.1, weight="bold")
    arrow(ax, (0.355, 0.570), (0.355, 0.520), lw=1.05)
    text(ax, 0.387, 0.542, r"$\mathbf{a}^{health}$", size=5.9, weight="bold", ha="left")
    arrow(ax, (0.650, 0.405), (0.760, 0.505), lw=1.05)
    text(ax, 0.705, 0.458, r"$\mathbf{a}^{safe}$", size=6.0, weight="bold")
    arrow(ax, (0.940, 0.505), (0.815, 0.900), color="#AAB0B8", lw=0.8, ls=(0, (5, 3)), rad=0.35, ms=7)
    text(ax, 0.925, 0.760, "feedback", size=5.2, color=P["muted"], style="italic")

    # Decoupling cue.
    ax.plot([0.705, 0.705], [0.310, 0.768], color="#AAB0B8", lw=0.8, ls=(0, (3, 3)), zorder=1)
    text(ax, 0.717, 0.720, "decoupled", size=5.6, color=P["muted"], style="italic", ha="left")
    text(ax, 0.717, 0.692, "no shared", size=5.0, color=P["muted"], ha="left")
    text(ax, 0.717, 0.670, "parameters", size=5.0, color=P["muted"], ha="left")
    text(ax, 0.717, 0.342, "no shared", size=5.0, color=P["muted"], ha="left")
    text(ax, 0.717, 0.320, "gradients", size=5.0, color=P["muted"], ha="left")

    # Key contribution strip.
    box(ax, 0.160, 0.095, 0.690, 0.090, P["green_fill"], P["green"], lw=1.15, r=0.018)
    text(ax, 0.195, 0.145, "Key contribution", size=6.2, color=P["green"], weight="bold", ha="left")
    text(ax, 0.505, 0.145, "Topology-aware active constraint selection", size=6.1, weight="bold")
    text(ax, 0.785, 0.145, r"$CRR=1-k/n$", size=6.0, color=P["green"], weight="bold")
    text(ax, 0.505, 0.115, r"Only the top-k critical buses are monitored per decision step", size=5.2, color=P["muted"])
    arrow(ax, (0.515, 0.285), (0.515, 0.185), color=P["green"], lw=1.1, ls=(0, (5, 3)), ms=8)

    text(ax, 0.058, 0.825, "a", size=8.0, weight="bold", ha="left")
    text(ax, 0.058, 0.540, "b", size=8.0, weight="bold", ha="left")
    text(ax, 0.150, 0.205, "c", size=8.0, weight="bold", ha="left")
    return fig


def save(fig):
    base = OUT / "fig_ch3_01_dtmf_overall_architecture"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(base.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(f"Wrote {base}.svg/.pdf/.png")


if __name__ == "__main__":
    save(draw())
