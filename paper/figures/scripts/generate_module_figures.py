#!/usr/bin/env python
"""Generate Chapter 3 module figures from the local figure specifications.

Outputs:
  - fig_da_bhf_module.{svg,pdf,png}
  - fig_tadsp_module.{svg,pdf,png}

Backend: Python / matplotlib only.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
})


PAL = {
    "m1": "#0F4D92",
    "m1_fill": "#D6E4F0",
    "m1_light": "#EEF5FB",
    "m2": "#B64342",
    "m2_fill": "#F6CFCB",
    "m2_light": "#FDE8E8",
    "green": "#2E9E44",
    "green_fill": "#DDF3DE",
    "gold": "#D4A853",
    "gold_fill": "#FFF7ED",
    "grey": "#767676",
    "light_grey": "#CFCECE",
    "dark": "#272727",
    "arrow": "#374151",
    "white": "#FFFFFF",
    "impact_fill": "#FEF2F2",
}


def setup_ax(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def box(ax, xy, w, h, fc, ec, lw=1.0, radius=0.018, z=2):
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, size=7, color=None, weight="normal", ha="center",
          va="center", style="normal", linespacing=1.15, z=5):
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color or PAL["dark"],
        fontweight=weight,
        ha=ha,
        va=va,
        fontstyle=style,
        linespacing=linespacing,
        zorder=z,
    )


def arrow(ax, p0, p1, color=None, lw=1.15, style="-|>", dashed=False,
          rad=0.0, ms=9, z=4):
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color or PAL["arrow"],
        connectionstyle=f"arc3,rad={rad}",
        linestyle=(0, (4, 2)) if dashed else "solid",
        shrinkA=2,
        shrinkB=2,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def cross(ax, x, y, r=0.012, color=None, lw=1.8):
    color = color or PAL["m2"]
    ax.plot([x - r, x + r], [y - r, y + r], color=color, lw=lw, zorder=7)
    ax.plot([x - r, x + r], [y + r, y - r], color=color, lw=lw, zorder=7)


def save_all(fig, name):
    for ext in ("svg", "pdf", "png"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.035}
        if ext == "png":
            kwargs["dpi"] = 400
        fig.savefig(OUT / f"{name}.{ext}", **kwargs)
    plt.close(fig)


def draw_battery(ax, x, y, w, h, color):
    ax.add_patch(patches.Rectangle((x, y), w, h, ec=color, fc="none", lw=1.1, zorder=5))
    ax.add_patch(patches.Rectangle((x + w, y + h * 0.32), w * 0.12, h * 0.36,
                                   ec=color, fc=color, lw=0.8, zorder=5))
    ax.add_patch(patches.Rectangle((x + w * 0.07, y + h * 0.12), w * 0.38, h * 0.76,
                                   ec="none", fc=color, alpha=0.25, zorder=4))
    ax.add_line(mpl.lines.Line2D([x + w * 0.58, x + w * 0.58],
                                 [y + h * 0.18, y + h * 0.82], color=color, lw=0.8, zorder=5))


def draw_clock(ax, x, y, r, color):
    ax.add_patch(patches.Circle((x, y), r, ec=color, fc="none", lw=1.0, zorder=5))
    ax.add_line(mpl.lines.Line2D([x, x], [y, y + r * 0.55], color=color, lw=0.9, zorder=5))
    ax.add_line(mpl.lines.Line2D([x, x + r * 0.45], [y, y - r * 0.20], color=color, lw=0.9, zorder=5))


def draw_da_bhf():
    fig, ax = setup_ax((7.0, 4.5))

    box(ax, (0.030, 0.12), 0.690, 0.78, PAL["m1_light"], PAL["m1"], lw=1.2)
    box(ax, (0.030, 0.835), 0.690, 0.065, PAL["m1"], PAL["m1"], lw=0.8)
    label(ax, 0.375, 0.868, "DA-BHF: Degradation-Aware Battery Health Filter",
          size=8.4, color=PAL["white"], weight="bold")

    label(ax, 0.37, 0.95, "Raw TD3 action", size=7.5, weight="bold")
    label(ax, 0.37, 0.922, "a_raw", size=7.5, color=PAL["m1"])
    arrow(ax, (0.37, 0.91), (0.37, 0.84), color=PAL["m1"], lw=1.3)

    cards = {
        "soc": (0.075, 0.60, 0.260, 0.185),
        "dep": (0.390, 0.60, 0.260, 0.185),
        "cost": (0.075, 0.335, 0.260, 0.195),
        "gate": (0.390, 0.335, 0.260, 0.195),
    }
    for xywh in cards.values():
        box(ax, xywh[:2], xywh[2], xywh[3], PAL["white"], PAL["m1"], lw=0.9)

    draw_battery(ax, 0.092, 0.713, 0.040, 0.036, PAL["m1"])
    label(ax, 0.205, 0.745, "SOC risk factor", size=7.0, weight="bold")
    label(ax, 0.205, 0.704, "R_soc = max(0,", size=5.25)
    label(ax, 0.205, 0.677, "(SOC_min - SOC) / SOC_min)", size=5.25)
    label(ax, 0.205, 0.646, "Low SOC -> higher aging rate", size=5.6, color=PAL["grey"])

    draw_clock(ax, 0.415, 0.729, 0.019, PAL["m1"])
    label(ax, 0.520, 0.745, "Departure urgency", size=7.0, weight="bold")
    label(ax, 0.520, 0.704, "I_dep in {0,1}", size=5.9)
    label(ax, 0.520, 0.677, "1 if T_dep - t <= N_dep", size=5.25)
    label(ax, 0.520, 0.646, "and SOC < SOC_des", size=5.25)

    label(ax, 0.203, 0.485, "Degradation cost model", size=7.2, weight="bold")
    label(ax, 0.203, 0.448, "C_deg = E_disch c_kWh", size=5.55)
    label(ax, 0.203, 0.420, "(1 + beta_soc R_soc + beta_dep I_dep)", size=5.25)
    label(ax, 0.203, 0.388, "E_disch = |a_i| P_max eta Delta t", size=5.55)

    label(ax, 0.520, 0.485, "SOC-aware gating", size=7.2, weight="bold")
    label(ax, 0.520, 0.448, "Block if a_i < 0 and", size=5.35)
    label(ax, 0.520, 0.420, "C_deg > Revenue(1 + delta)", size=5.35)
    label(ax, 0.520, 0.390, "Pass otherwise", size=5.75)
    label(ax, 0.520, 0.362, "a_health = a_raw * G(a_raw)", size=5.75, color=PAL["m1"], weight="bold")

    arrow(ax, (0.205, 0.60), (0.205, 0.53), color=PAL["m1"])
    arrow(ax, (0.515, 0.60), (0.515, 0.53), color=PAL["m1"])
    arrow(ax, (0.335, 0.432), (0.390, 0.432), color=PAL["m1"])
    arrow(ax, (0.520, 0.335), (0.520, 0.255), color=PAL["m1"], lw=1.25)
    box(ax, (0.385, 0.195), 0.270, 0.065, PAL["m1_fill"], PAL["m1"], lw=0.9)
    label(ax, 0.520, 0.228, "Health-aware action  a_health", size=6.4, weight="bold", color=PAL["m1"])

    ax.plot([0.742, 0.742], [0.16, 0.88], color=PAL["light_grey"], lw=0.9, ls=(0, (2, 2)))
    box(ax, (0.765, 0.20), 0.215, 0.60, PAL["impact_fill"], PAL["m2"], lw=1.0)
    label(ax, 0.872, 0.758, "Algorithm impact", size=7.2, color=PAL["m2"], weight="bold")
    label(ax, 0.790, 0.704, "Gradient path: BROKEN", size=6.2, weight="bold", ha="left")
    arrow(ax, (0.790, 0.660), (0.910, 0.660), color=PAL["m1"], lw=1.0, dashed=True, ms=8)
    cross(ax, 0.930, 0.660, r=0.010, color=PAL["m2"])
    label(ax, 0.872, 0.635, "dG/da = 0 at binary gate", size=5.35, color=PAL["grey"])

    label(ax, 0.790, 0.570, "Replay data: CHANGED", size=6.2, weight="bold", ha="left")
    box(ax, (0.792, 0.510), 0.066, 0.034, PAL["white"], PAL["grey"], lw=0.7, radius=0.006)
    box(ax, (0.882, 0.510), 0.066, 0.034, PAL["white"], PAL["grey"], lw=0.7, radius=0.006)
    for i, c in enumerate([PAL["m1"], PAL["m1"], PAL["m2"], PAL["m1"]]):
        ax.add_patch(patches.Rectangle((0.797 + i * 0.014, 0.515), 0.009, 0.024,
                                       ec="none", fc=c, zorder=5))
    for i in range(3):
        ax.add_patch(patches.Rectangle((0.887 + i * 0.014, 0.515), 0.009, 0.024,
                                       ec="none", fc=PAL["m1"], zorder=5))
    arrow(ax, (0.860, 0.527), (0.880, 0.527), color=PAL["grey"], lw=0.8, ms=7)
    label(ax, 0.872, 0.478, "blocked discharges never", size=5.15)
    label(ax, 0.872, 0.452, "enter replay buffer", size=5.15)

    label(ax, 0.790, 0.400, "TD3 target:", size=6.4, weight="bold", ha="left")
    label(ax, 0.790, 0.366, "learns Q(s, a_health)", size=6.0, color=PAL["m1"], ha="left")
    label(ax, 0.790, 0.335, "not Q(s, a_raw)", size=6.0, color=PAL["grey"], ha="left")
    label(ax, 0.872, 0.286, "Policy adapts to", size=5.8, color=PAL["m2"], weight="bold")
    label(ax, 0.872, 0.258, "the feasible set", size=5.8, color=PAL["m2"], weight="bold")

    box(ax, (0.070, 0.035), 0.860, 0.052, PAL["green_fill"], PAL["green"], lw=0.9)
    label(ax, 0.500, 0.061,
          "Traceable action-space filter: low SOC, degradation cost, and departure urgency explain every block.",
          size=6.6, color=PAL["green"], weight="bold")

    save_all(fig, "fig_da_bhf_module")


def mini_matrix(ax, x, y, w, h):
    box(ax, (x, y), w, h, PAL["white"], PAL["m2"], lw=0.8, radius=0.006)
    for i in range(4):
        for j in range(4):
            alpha = 0.16 + 0.10 * ((i + j) % 3)
            ax.add_patch(patches.Rectangle(
                (x + 0.010 + j * (w - 0.020) / 4, y + 0.010 + i * (h - 0.020) / 4),
                (w - 0.030) / 4,
                (h - 0.030) / 4,
                ec="none",
                fc=PAL["m2"],
                alpha=alpha,
                zorder=5,
            ))


def mini_network(ax, cx, cy, r=0.010):
    pts = [
        (cx - 0.040, cy + 0.030), (cx - 0.015, cy + 0.050), (cx + 0.015, cy + 0.030),
        (cx - 0.025, cy - 0.005), (cx + 0.020, cy - 0.010), (cx + 0.047, cy - 0.038),
        (cx - 0.055, cy - 0.040),
    ]
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (3, 6)]
    for i, j in edges:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                color=PAL["grey"], lw=0.8, zorder=4)
    for idx, (x, y) in enumerate(pts):
        edge = PAL["green"] if idx in (4, 5) else PAL["m2"]
        lw = 1.4 if idx in (4, 5) else 0.9
        ax.add_patch(patches.Circle((x, y), r, ec=edge, fc=PAL["white"], lw=lw, zorder=5))


def draw_tadsp():
    fig, ax = setup_ax((7.0, 5.2))

    box(ax, (0.035, 0.355), 0.930, 0.575, PAL["m2_light"], PAL["m2"], lw=1.2)
    box(ax, (0.035, 0.870), 0.930, 0.060, PAL["m2"], PAL["m2"], lw=0.8)
    label(ax, 0.500, 0.900, "TADSP: Topology-Aware Differentiable Safety Projection",
          size=8.4, color=PAL["white"], weight="bold")

    label(ax, 0.084, 0.812, "Input", size=5.7, weight="bold")
    label(ax, 0.084, 0.784, "a_health", size=5.9, color=PAL["m2"])

    stage_y, stage_h, stage_w = 0.615, 0.180, 0.175
    xs = [0.125, 0.340, 0.555, 0.770]
    titles = ["K-matrix prediction", "Ray-CBF scaling", "Top-k selection", "Projected action"]
    fills = [PAL["white"], PAL["white"], PAL["green_fill"], PAL["white"]]
    edges = [PAL["m2"], PAL["m2"], PAL["green"], PAL["m2"]]

    for x, title, fc, ec in zip(xs, titles, fills, edges):
        box(ax, (x, stage_y), stage_w, stage_h, fc, ec, lw=1.0)
        label(ax, x + stage_w / 2, stage_y + stage_h - 0.032, title, size=6.0, weight="bold", color=ec)

    arrow(ax, (0.115, 0.705), (0.135, 0.705), color=PAL["m2"], lw=1.2)
    for i in range(3):
        arrow(ax, (xs[i] + stage_w, 0.705), (xs[i + 1], 0.705), color=PAL["m2"], lw=1.1)

    mini_matrix(ax, xs[0] + 0.018, stage_y + 0.040, 0.058, 0.072)
    label(ax, xs[0] + 0.126, stage_y + 0.103, "v_hat = v0", size=4.7)
    label(ax, xs[0] + 0.126, stage_y + 0.080, "+ K P(a)", size=4.7)
    label(ax, xs[0] + 0.126, stage_y + 0.050, "power-flow", size=4.45, color=PAL["grey"])

    for yy, width, c in [(0.715, 0.098, PAL["m2"]), (0.678, 0.068, PAL["gold"])]:
        ax.add_patch(patches.Rectangle((xs[1] + 0.025, yy), width, 0.016, ec="none", fc=c, alpha=0.55, zorder=5))
    label(ax, xs[1] + 0.118, stage_y + 0.105, "lambda = min", size=4.85)
    label(ax, xs[1] + 0.118, stage_y + 0.081, "feasible ratio", size=4.85)
    label(ax, xs[1] + 0.118, stage_y + 0.050, "1: pass; <1: scale", size=4.45, color=PAL["grey"])

    mini_network(ax, xs[2] + 0.060, stage_y + 0.075, r=0.0085)
    label(ax, xs[2] + 0.129, stage_y + 0.109, "risk score", size=4.85)
    label(ax, xs[2] + 0.129, stage_y + 0.084, "top-k constraints", size=4.75)
    label(ax, xs[2] + 0.129, stage_y + 0.058, "O(n^2) -> O(k n)", size=5.25, color=PAL["green"], weight="bold")
    box(ax, (xs[2] + 0.055, stage_y + 0.018), 0.074, 0.025, PAL["white"], PAL["green"], lw=0.7, radius=0.008)
    label(ax, xs[2] + 0.092, stage_y + 0.031, "top-k set", size=4.25, color=PAL["green"])

    label(ax, xs[3] + 0.087, stage_y + 0.106, "a_proj =", size=5.35, color=PAL["m2"])
    label(ax, xs[3] + 0.087, stage_y + 0.080, "tau lambda a_health", size=5.05, color=PAL["m2"])
    label(ax, xs[3] + 0.087, stage_y + 0.052, "tau in (0, 1]", size=5.1)
    label(ax, xs[3] + 0.087, stage_y + 0.027, "baseline-preserving", size=4.75, color=PAL["grey"])

    arrow(ax, (0.857, 0.615), (0.857, 0.550), color=PAL["m2"], lw=1.25)
    box(ax, (0.772, 0.490), 0.170, 0.055, PAL["m2_fill"], PAL["m2"], lw=0.9)
    label(ax, 0.857, 0.518, "Safe action  a_safe", size=6.2, weight="bold", color=PAL["m2"])

    tags = [
        "Per-bus power-flow scale",
        "Fully differentiable",
        "Baseline-preserving",
        "No external solver",
    ]
    for i, tag in enumerate(tags):
        x = 0.105 + i * 0.215
        box(ax, (x, 0.402), 0.185, 0.038, PAL["white"], PAL["grey"], lw=0.7, radius=0.012)
        label(ax, x + 0.0925, 0.421, tag, size=5.3, color=PAL["grey"])

    # Bottom impact panels.
    box(ax, (0.045, 0.065), 0.435, 0.245, PAL["impact_fill"], PAL["m2"], lw=0.9)
    box(ax, (0.520, 0.065), 0.435, 0.245, PAL["impact_fill"], PAL["m2"], lw=0.9)
    label(ax, 0.262, 0.282, "Impact 1: critic target modification", size=7.1, color=PAL["m2"], weight="bold")
    label(ax, 0.738, 0.282, "Impact 2: actor gradient modification", size=7.1, color=PAL["m2"], weight="bold")

    label(ax, 0.075, 0.235, "Standard TD3", size=6.2, weight="bold", ha="left")
    label(ax, 0.075, 0.207, "y = r + gamma Q'(s', a' + noise)", size=5.1, ha="left")
    box(ax, (0.320, 0.195), 0.115, 0.038, PAL["white"], PAL["m2"], lw=0.7, radius=0.008)
    label(ax, 0.377, 0.214, "infeasible value", size=4.8, color=PAL["m2"])

    label(ax, 0.075, 0.155, "SE-TD3", size=6.2, weight="bold", ha="left")
    label(ax, 0.075, 0.128, "y = r + gamma Q'(s',", size=5.0, ha="left")
    label(ax, 0.075, 0.103, "layer(s', a' + noise))", size=5.0, ha="left")
    box(ax, (0.300, 0.104), 0.075, 0.036, PAL["white"], PAL["m2"], lw=0.7, radius=0.008)
    box(ax, (0.395, 0.104), 0.058, 0.036, PAL["green_fill"], PAL["green"], lw=0.7, radius=0.008)
    label(ax, 0.337, 0.122, "layer", size=5.0, color=PAL["m2"])
    label(ax, 0.424, 0.122, "safe a'", size=4.8, color=PAL["green"])
    arrow(ax, (0.375, 0.122), (0.395, 0.122), color=PAL["grey"], lw=0.8, ms=7)

    box(ax, (0.545, 0.185), 0.080, 0.050, PAL["white"], PAL["m2"], lw=0.8, radius=0.008)
    box(ax, (0.687, 0.185), 0.098, 0.050, PAL["white"], PAL["m2"], lw=0.8, radius=0.008)
    box(ax, (0.850, 0.185), 0.075, 0.050, PAL["white"], PAL["m2"], lw=0.8, radius=0.008)
    label(ax, 0.585, 0.210, "Critic", size=6.0, color=PAL["m2"])
    label(ax, 0.736, 0.210, "Safety layer", size=5.8, color=PAL["m2"])
    label(ax, 0.888, 0.210, "Actor", size=6.0, color=PAL["m2"])
    arrow(ax, (0.625, 0.210), (0.687, 0.210), color=PAL["m1"], lw=1.1, dashed=True, ms=8)
    arrow(ax, (0.785, 0.210), (0.850, 0.210), color=PAL["m1"], lw=1.1, dashed=True, ms=8)
    label(ax, 0.735, 0.158,
          "dJ/dphi = (dQ/da_safe)(da_safe/da_raw)(dmu_phi/dphi)",
          size=5.15)
    label(ax, 0.735, 0.112, "clip / divide / min / sort; no OSQP or CVXPY", size=5.55, color=PAL["grey"])

    box(ax, (0.135, 0.015), 0.730, 0.035, PAL["green_fill"], PAL["green"], lw=0.8, radius=0.010)
    label(ax, 0.500, 0.032,
          "Training-graph safety layer: critic -> differentiable projection -> actor.",
          size=6.4, color=PAL["green"], weight="bold")

    save_all(fig, "fig_tadsp_module")


if __name__ == "__main__":
    draw_da_bhf()
    draw_tadsp()
    print(f"Wrote module figures to {OUT}")
