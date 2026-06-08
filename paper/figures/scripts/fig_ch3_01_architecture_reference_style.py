#!/usr/bin/env python
"""FIG 3-1 overall architecture in the provided reference style.

Backend: Python / matplotlib only. The composition mirrors the reference
figure's visual grammar: environment panel, algorithm panel, multi-source
arrows, replay buffer, dashed updates and a compact legend.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import numpy as np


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
    "env_head": "#DCE7F1",
    "env_edge": "#63B3DB",
    "env_fill": "#EAF6FB",
    "grid_edge": "#BCA0C9",
    "grid_fill": "#FAF2FB",
    "alg_head": "#CFE7D9",
    "alg_fill": "#F9FCF8",
    "agent_fill": "#FFF0CC",
    "agent_edge": "#F0B34D",
    "actor": "#F28E2B",
    "da": "#0F6EA8",
    "da_fill": "#E2F2FA",
    "tadsp": "#B64342",
    "tadsp_fill": "#F8E9E8",
    "mix": "#41B658",
    "mix_fill": "#EFF9F0",
    "buffer": "#74C6C9",
    "buffer_fill": "#DDF4F4",
    "state": "#5DB8DF",
    "action": "#F5C35E",
    "update": "#808080",
    "dark": "#222222",
    "muted": "#6D7178",
    "white": "#FFFFFF",
    "red": "#E53935",
    "blue_car": "#0F9FD0",
    "yellow": "#F4D23C",
}


def setup():
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def rect(ax, x, y, w, h, fc, ec, lw=1.0, ls="solid", z=2):
    patch = patches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                              linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=7, color=None, weight="normal", ha="center",
         va="center", style="normal", z=5):
    ax.text(x, y, s, fontsize=size, color=color or P["dark"], fontweight=weight,
            ha=ha, va=va, fontstyle=style, zorder=z)


def arrow(ax, p0, p1, color=None, lw=1.0, dashed=False, rad=0, ms=8, z=6):
    patch = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        color=color or P["dark"], linestyle=(0, (3, 2)) if dashed else "solid",
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z
    )
    ax.add_patch(patch)
    return patch


def mini_axis(ax, x, y, w, h, title, color, kind="zig"):
    rect(ax, x, y, w, h, P["white"], "#D7D7D7", 0.6, z=3)
    xs = np.linspace(x + 0.006, x + w - 0.006, 28)
    if kind == "zig":
        vals = np.array([0.20, 0.20, 0.20, 0.20, 0.82, 0.20, 0.20, 0.20, 0.85, 0.20,
                         0.20, 0.20, 0.80, 0.20, 0.20, 0.20, 0.78, 0.20, 0.20, 0.20,
                         0.86, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20])
    elif kind == "bell":
        t = np.linspace(-2.2, 2.2, 28)
        vals = 0.18 + 0.65 * np.exp(-0.5 * t * t)
    else:
        t = np.linspace(0, np.pi, 28)
        vals = 0.18 + 0.68 * np.sin(t)
    ys = y + 0.01 + vals * (h - 0.02)
    ax.plot(xs, ys, color=color, lw=0.8, zorder=4)
    text(ax, x + w / 2, y + h + 0.011, title, size=4.9, color=color, weight="bold")


def car(ax, x, y, color, scale=1.0, dashed=False):
    ec = "#7E8A8D" if dashed else color
    if dashed:
        rect(ax, x - 0.006 * scale, y - 0.004 * scale, 0.026 * scale, 0.055 * scale,
             "none", "#9E9E9E", 0.7, ls=(0, (4, 3)), z=3)
    body = patches.FancyBboxPatch((x, y), 0.014 * scale, 0.034 * scale,
                                  boxstyle="round,pad=0.001,rounding_size=0.004",
                                  facecolor=color, edgecolor=ec, linewidth=0.8, zorder=5)
    ax.add_patch(body)
    ax.add_patch(patches.Rectangle((x + 0.003 * scale, y + 0.006 * scale),
                                   0.008 * scale, 0.011 * scale,
                                   facecolor="#DDEEF2", edgecolor="none", zorder=6))
    ax.add_patch(patches.Rectangle((x + 0.003 * scale, y + 0.021 * scale),
                                   0.008 * scale, 0.009 * scale,
                                   facecolor="#DDEEF2", edgecolor="none", zorder=6))


def charger(ax, x, y, color, scale=1.0):
    rect(ax, x, y, 0.016 * scale, 0.040 * scale, P["white"], color, 1.0, z=5)
    ax.plot([x + 0.011 * scale, x + 0.017 * scale, x + 0.017 * scale],
            [y + 0.025 * scale, y + 0.020 * scale, y + 0.005 * scale],
            color=color, lw=0.8, zorder=6)
    ax.add_patch(patches.Polygon(
        [[x + 0.006 * scale, y + 0.010 * scale],
         [x + 0.010 * scale, y + 0.020 * scale],
         [x + 0.007 * scale, y + 0.020 * scale],
         [x + 0.011 * scale, y + 0.032 * scale],
         [x + 0.004 * scale, y + 0.018 * scale],
         [x + 0.007 * scale, y + 0.018 * scale]],
        closed=True, facecolor=color, edgecolor=color, zorder=6))


def power_grid(ax, x, y, scale=1.0):
    ax.plot([x, x + 0.026 * scale], [y, y + 0.080 * scale], color=P["dark"], lw=1.2, zorder=5)
    ax.plot([x + 0.052 * scale, x + 0.026 * scale], [y, y + 0.080 * scale], color=P["dark"], lw=1.2, zorder=5)
    for yy in [0.018, 0.040, 0.062]:
        ax.plot([x + 0.008 * scale, x + 0.044 * scale],
                [y + yy * scale, y + yy * scale], color=P["dark"], lw=1.0, zorder=5)
    ax.plot([x + 0.026 * scale, x + 0.026 * scale], [y, y + 0.080 * scale],
            color=P["dark"], lw=1.0, zorder=5)


def neural_icon(ax, cx, cy, color, node_fc="#FFE45C", scale=1.0):
    pts = [
        (cx - 0.038 * scale, cy + 0.035 * scale),
        (cx - 0.038 * scale, cy - 0.035 * scale),
        (cx, cy + 0.000 * scale),
        (cx + 0.038 * scale, cy + 0.035 * scale),
        (cx + 0.038 * scale, cy - 0.035 * scale),
    ]
    edges = [(0, 2), (1, 2), (2, 3), (2, 4), (0, 4), (1, 3)]
    for i, j in edges:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                color=color, lw=1.4, zorder=5)
    for i, (px, py) in enumerate(pts):
        fc = color if i == 2 else node_fc
        ax.add_patch(patches.Circle((px, py), 0.012 * scale, facecolor=fc,
                                    edgecolor=color, linewidth=1.3, zorder=6))


def tiny_topology(ax, cx, cy, color, scale=1.0):
    pts = [(cx - 0.038, cy + 0.020), (cx - 0.010, cy + 0.034),
           (cx + 0.023, cy + 0.012), (cx - 0.020, cy - 0.020),
           (cx + 0.036, cy - 0.026)]
    pts = [(x * scale / 1.0, y * scale / 1.0) for x, y in pts]
    pts = [(cx + px - cx * (scale - 1), cy + py - cy * (scale - 1)) for px, py in pts]
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (1, 3)]
    for i, j in edges:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                color=color, lw=0.8, zorder=6)
    for idx, (px, py) in enumerate(pts):
        ec = P["mix"] if idx in (3, 4) else color
        ax.add_patch(patches.Circle((px, py), 0.0065 * scale, facecolor="#D7F261",
                                    edgecolor=ec, linewidth=0.8, zorder=7))


def replay_buffer(ax, x, y):
    for k in range(3):
        ax.add_patch(patches.Ellipse((x, y + k * 0.030), 0.080, 0.030,
                                     facecolor=P["buffer"], edgecolor=P["buffer"],
                                     alpha=0.92, zorder=4))
        rect(ax, x - 0.040, y + k * 0.030 - 0.003, 0.080, 0.030,
             P["buffer"], P["buffer"], 0.0, z=3)
    ax.add_patch(patches.Ellipse((x, y + 0.060), 0.080, 0.030,
                                 facecolor=P["buffer"], edgecolor=P["buffer"], zorder=5))
    text(ax, x, y - 0.028, "Replay Buffer", size=6.1, color=P["buffer"], weight="bold")


def draw_environment(ax):
    rect(ax, 0.012, 0.060, 0.285, 0.910, P["white"], "#777777", 1.0, z=1)
    rect(ax, 0.012, 0.925, 0.285, 0.045, P["env_head"], P["env_head"], 0.0, z=2)
    text(ax, 0.155, 0.948, "Environment", size=9.5, color="#26496F", weight="bold")
    rect(ax, 0.026, 0.512, 0.257, 0.365, P["env_fill"], P["env_edge"], 1.3)

    mini_axis(ax, 0.045, 0.812, 0.068, 0.080, "Arrival Rate", "#52A978", "zig")
    mini_axis(ax, 0.124, 0.812, 0.068, 0.080, "Power\nRequirement", "#A15BB4", "bell")
    mini_axis(ax, 0.203, 0.812, 0.068, 0.080, "Dwell Time", "#468CDC", "arc")

    rect(ax, 0.042, 0.704, 0.220, 0.088, "#DDF0F7", "#C7E1EA", 0.8)
    for i, xx in enumerate([0.055, 0.073, 0.105, 0.124, 0.165, 0.185, 0.222]):
        if i in (0, 3):
            charger(ax, xx, 0.729, P["red"], 1.0)
        elif i in (5, 6):
            charger(ax, xx, 0.729, P["blue_car"], 1.0)
        else:
            car(ax, xx, 0.727, P["red"] if i < 4 else P["blue_car"], 0.9, dashed=True)
    text(ax, 0.145, 0.749, "...", size=12, color=P["dark"])

    rect(ax, 0.042, 0.532, 0.220, 0.155, "#EAF6FB", "#D4E8EF", 0.8)
    text(ax, 0.150, 0.608, "Waiting area", size=12.5, color="#A9A9A9", weight="bold")
    for xx in [0.052, 0.086, 0.120, 0.154, 0.188, 0.222]:
        rect(ax, xx, 0.548, 0.015, 0.045, "none", "#9E9E9E", 0.7, ls=(0, (4, 3)))
    for xx, col in [(0.086, "#8E9797"), (0.154, P["blue_car"]), (0.188, P["blue_car"]), (0.222, "#8E9797")]:
        car(ax, xx, 0.600, col, 0.85)
    car(ax, 0.247, 0.552, P["yellow"], 0.85)
    car(ax, 0.225, 0.620, P["yellow"], 0.85)
    arrow(ax, (0.155, 0.695), (0.155, 0.687), P["blue_car"], 0.9, dashed=True, ms=6)
    arrow(ax, (0.197, 0.695), (0.197, 0.687), P["blue_car"], 0.9, dashed=True, ms=6)
    arrow(ax, (0.235, 0.695), (0.235, 0.687), P["blue_car"], 0.9, dashed=True, ms=6)

    rect(ax, 0.026, 0.130, 0.257, 0.285, P["grid_fill"], P["grid_edge"], 1.3)
    power_grid(ax, 0.050, 0.220, 1.25)
    text(ax, 0.085, 0.155, "Power Grid", size=6.2, weight="bold")
    rect(ax, 0.132, 0.335, 0.148, 0.036, "#EADBEF", "#EADBEF", 0.0)
    text(ax, 0.206, 0.353, "Price & Load", size=6.0, color="#703A93", weight="bold")
    mini_axis(ax, 0.145, 0.180, 0.100, 0.120, " ", "#E53935", "zig")
    xs = np.linspace(0.151, 0.239, 24)
    ys = 0.190 + np.array([.04,.06,.05,.08,.03,.07,.09,.05,.06,.02,.10,.04,.07,.03,.08,.06,.11,.02,.05,.09,.04,.08,.07,.06])
    ax.plot(xs, ys, color="#8D2BA4", lw=0.8, zorder=7)
    text(ax, 0.060, 0.465, "Penalty\nprice", size=6.1, color="#7E3A91", weight="bold")
    text(ax, 0.145, 0.465, "Electricity\nprice", size=6.1, color="#7E3A91", weight="bold")
    ax.add_patch(patches.Polygon([[0.205, 0.415], [0.283, 0.415], [0.244, 0.360]],
                                 closed=True, facecolor="#93CBE6", edgecolor="#93CBE6", zorder=3))
    text(ax, 0.244, 0.398, "Load", size=6.1, color="#48658C", weight="bold")


def draw_algorithm(ax):
    rect(ax, 0.400, 0.060, 0.588, 0.910, P["white"], "#777777", 1.0, z=1)
    rect(ax, 0.400, 0.925, 0.588, 0.045, P["alg_head"], P["alg_head"], 0.0, z=2)
    text(ax, 0.695, 0.948, "Algorithm", size=11.5, color="#2F5B44", weight="bold")

    # Agent/actor region.
    rect(ax, 0.522, 0.735, 0.448, 0.205, "none", "#8E8E8E", 0.9, ls=(0, (5, 3)), z=2)
    agent_x = [0.560, 0.720, 0.880]
    labels = ["EV Agent 1", "EV Agent i", "EV Agent N"]
    eta = [r"$\eta_1$", r"$\eta_i$", r"$\eta_N$"]
    for x, lab, e in zip(agent_x, labels, eta):
        rect(ax, x - 0.055, 0.755, 0.110, 0.145, P["agent_fill"], P["agent_edge"], 0.8)
        text(ax, x, 0.878, lab, size=7.2, color="#E5A019", weight="bold")
        neural_icon(ax, x, 0.817, P["actor"], scale=1.02)
        text(ax, x - 0.060, 0.772, e, size=7.0, color=P["dark"], style="italic")
    text(ax, 0.640, 0.820, "...", size=9.0)
    text(ax, 0.805, 0.820, "...", size=9.0)

    # Action line and DA-BHF filter.
    ax.plot([0.500, 0.960], [0.700, 0.700], color=P["action"], lw=1.0, zorder=4)
    for x, lab in zip(agent_x, [r"$a^{raw}_1$", r"$a^{raw}_i$", r"$a^{raw}_N$"]):
        arrow(ax, (x, 0.755), (x, 0.700), P["action"], 1.0, ms=7)
        text(ax, x + 0.005, 0.686, lab, size=7.0, style="italic")
    text(ax, 0.465, 0.705, r"$A^{raw}$", size=8.0, weight="bold")

    rect(ax, 0.515, 0.625, 0.445, 0.052, P["da_fill"], P["da"], 1.0)
    text(ax, 0.737, 0.651, "DA-BHF  health-aware action filter", size=7.0,
         color=P["da"], weight="bold")
    for x in np.linspace(0.555, 0.920, 7):
        rect(ax, x, 0.633, 0.018, 0.018, P["white"], P["da"], 0.7, ls=(0, (3, 2)))
    arrow(ax, (0.738, 0.625), (0.738, 0.595), P["da"], 1.1, ms=8)
    text(ax, 0.470, 0.630, r"$A^{health}$", size=7.6, color=P["da"], weight="bold")

    # TADSP projection region.
    rect(ax, 0.515, 0.410, 0.445, 0.180, P["tadsp_fill"], P["tadsp"], 1.0)
    text(ax, 0.737, 0.575, "TADSP Safety Projection", size=8.2,
         color=P["tadsp"], weight="bold")
    rect(ax, 0.530, 0.505, 0.405, 0.030, P["mix_fill"], P["mix"], 0.8)
    text(ax, 0.732, 0.520, "Topology-aware Top-k selector", size=6.0,
         color=P["mix"], weight="bold")
    for x in np.linspace(0.555, 0.910, 8):
        rect(ax, x, 0.511, 0.018, 0.013, P["white"], P["mix"], 0.6, ls=(0, (3, 2)))
        arrow(ax, (x + 0.009, 0.505), (x + 0.009, 0.480), P["mix"], 0.7, ms=5)
    for x in np.linspace(0.565, 0.900, 5):
        tiny_topology(ax, x, 0.455, P["tadsp"], scale=0.70)
    text(ax, 0.735, 0.458, "...", size=13, color=P["mix"])
    rect(ax, 0.530, 0.415, 0.405, 0.028, P["mix_fill"], P["mix"], 0.8)
    for x in np.linspace(0.555, 0.910, 8):
        rect(ax, x, 0.421, 0.018, 0.012, P["white"], P["mix"], 0.6, ls=(0, (3, 2)))
    arrow(ax, (0.738, 0.410), (0.738, 0.365), P["mix"], 1.2, ms=9)

    # Critic and replay components.
    rect(ax, 0.475, 0.222, 0.130, 0.112, P["buffer_fill"], P["buffer"], 1.0, ls=(0, (5, 3)))
    text(ax, 0.540, 0.312, "S, r, A, O, w", size=7.4, color=P["dark"], style="italic")
    replay_buffer(ax, 0.540, 0.235)
    rect(ax, 0.720, 0.222, 0.225, 0.088, P["white"], "#8E8E8E", 0.8)
    text(ax, 0.833, 0.275, r"$Q_{tot}$  critic target", size=7.0, weight="bold")
    text(ax, 0.833, 0.242, r"$Loss(\eta,\theta)$", size=7.0, style="italic")
    arrow(ax, (0.738, 0.365), (0.833, 0.310), P["mix"], 1.0, ms=8)
    arrow(ax, (0.605, 0.278), (0.720, 0.266), P["buffer"], 0.9, dashed=True, ms=7)

    # Dashed update path on right.
    ax.plot([0.975, 0.975, 0.970], [0.250, 0.850, 0.850],
            color=P["update"], lw=1.0, ls=(0, (5, 3)), zorder=3)
    arrow(ax, (0.975, 0.850), (0.960, 0.850), P["update"], 1.0, ms=7)
    arrow(ax, (0.975, 0.575), (0.960, 0.575), P["update"], 1.0, ms=7)


def draw_cross_panel_flows(ax):
    # State/observation flow.
    arrow(ax, (0.297, 0.780), (0.520, 0.780), P["state"], 1.4, ms=9)
    text(ax, 0.350, 0.815, r"$O,\omega$", size=9.0, weight="bold", style="italic")
    arrow(ax, (0.297, 0.480), (0.520, 0.480), P["state"], 1.1, ms=8)
    text(ax, 0.346, 0.500, r"$S$", size=10.0, weight="bold", style="italic")

    # Safe action to environment and reward to algorithm.
    arrow(ax, (0.520, 0.635), (0.297, 0.635), P["action"], 1.2, ms=8)
    text(ax, 0.338, 0.665, r"$A=(a^{safe}_1,\ldots,a^{safe}_N)$", size=6.6, style="italic")
    arrow(ax, (0.297, 0.540), (0.435, 0.540), P["state"], 1.0, ms=8)
    text(ax, 0.342, 0.570, r"$r=(r_1,\ldots,r_m)$", size=6.8, style="italic")

    # Storage flow to replay buffer.
    ax.plot([0.475, 0.475, 0.540], [0.780, 0.330, 0.330],
            color=P["state"], lw=1.0, zorder=3)
    arrow(ax, (0.540, 0.330), (0.540, 0.305), P["buffer"], 0.9, ms=7)
    arrow(ax, (0.502, 0.330), (0.520, 0.330), P["buffer"], 0.8, dashed=True, ms=6)


def draw_legend(ax):
    rect(ax, 0.012, 0.012, 0.976, 0.050, P["white"], "#A0A0A0", 0.8)
    x = 0.022
    text(ax, x, 0.036, "Line Color :", size=7.0, weight="bold", ha="left")
    ax.plot([0.115, 0.145], [0.036, 0.036], color=P["state"], lw=2.0)
    text(ax, 0.150, 0.036, "state / observation", size=6.4, ha="left")
    ax.plot([0.270, 0.300], [0.036, 0.036], color=P["action"], lw=2.0)
    text(ax, 0.305, 0.036, "action", size=6.4, ha="left")
    ax.plot([0.390, 0.420], [0.036, 0.036], color=P["buffer"], lw=2.0, ls=(0, (4, 2)))
    text(ax, 0.425, 0.036, "replay", size=6.4, ha="left")
    ax.plot([0.500, 0.530], [0.036, 0.036], color=P["update"], lw=1.5, ls=(0, (5, 3)))
    text(ax, 0.535, 0.036, "update", size=6.4, ha="left")

    charger(ax, 0.630, 0.022, P["red"], 0.85)
    text(ax, 0.650, 0.036, "in use", size=6.4, ha="left")
    charger(ax, 0.705, 0.022, P["blue_car"], 0.85)
    text(ax, 0.725, 0.036, "idle", size=6.4, ha="left")
    car(ax, 0.775, 0.021, "#8E9797", 0.85)
    text(ax, 0.795, 0.036, "waiting", size=6.4, ha="left")
    car(ax, 0.865, 0.021, P["yellow"], 0.85)
    text(ax, 0.885, 0.036, "new arrival", size=6.4, ha="left")


def draw():
    fig, ax = setup()
    draw_environment(ax)
    draw_algorithm(ax)
    draw_cross_panel_flows(ax)
    draw_legend(ax)
    return fig


def save(fig):
    base = OUT / "fig_ch3_01_architecture_reference_style"
    fig.savefig(f"{base}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{base}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{base}.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    save(draw())
    print(f"Wrote {OUT / 'fig_ch3_01_architecture_reference_style.*'}")
