from __future__ import annotations

import csv
from collections import defaultdict, deque
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
NETWORK_DIR = REPO / "ev2gym" / "data" / "network_data" / "node_34"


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


PALETTE = {
    "m1_main": "#0F4D92",
    "m1_fill": "#D6E4F0",
    "m1_sub": "#E8F0F8",
    "m2_main": "#B64342",
    "m2_fill": "#F6CFCB",
    "m2_sub": "#FDE8E8",
    "innov_main": "#2E9E44",
    "innov_fill": "#DDF3DE",
    "actor_fill": "#F3F4F6",
    "actor_edge": "#767676",
    "env_fill": "#FFF7ED",
    "env_edge": "#D4A853",
    "text_dark": "#272727",
    "text_grey": "#767676",
    "text_lgt": "#CFCECE",
    "arrow": "#374151",
    "arrow_fb": "#9CA3AF",
    "white": "#FFFFFF",
}


def save_pub(fig: plt.Figure, filename: str) -> None:
    out = ROOT / filename
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def rounded_box(ax, x, y, w, h, *, fc, ec, lw=1.0, radius=0.04, z=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, xy1, xy2, *, color=None, lw=1.2, ls="-", rad=0.0, ms=11, z=5):
    patch = FancyArrowPatch(
        xy1,
        xy2,
        arrowstyle="-|>",
        color=color or PALETTE["arrow"],
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        mutation_scale=ms,
        shrinkA=2,
        shrinkB=2,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, *, size=7, color=None, weight="normal", style="normal", ha="center", va="center"):
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color or PALETTE["text_dark"],
        fontweight=weight,
        fontstyle=style,
        ha=ha,
        va=va,
    )


def title_bar(ax, x, y, w, h, title, color, size=8):
    ax.add_patch(Rectangle((x, y + h - 0.34), w, 0.34, facecolor=color, edgecolor=color, linewidth=0, zorder=3))
    text(ax, x + w / 2, y + h - 0.17, title, size=size, color="white", weight="bold")


def fig_3_1_architecture():
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # State input.
    rounded_box(ax, 2.2, 8.8, 5.6, 0.65, fc=PALETTE["actor_fill"], ec=PALETTE["actor_edge"], lw=1.0)
    text(ax, 5.0, 9.12, r"State $s_t$    SOC $\cdot$ Price $\cdot$ Voltage $\cdot$ EV status $\cdot$ Load", size=7.6, weight="bold")
    arrow(ax, (5.0, 8.8), (5.0, 8.30))

    # TD3 actor.
    rounded_box(ax, 2.2, 7.62, 5.6, 0.68, fc="white", ec=PALETTE["actor_edge"], lw=1.2)
    text(ax, 5.0, 8.08, r"TD3 Actor   $\mu_{\phi}: \mathcal{S}\rightarrow\mathcal{A}$", size=8.0, weight="bold")
    layer_x = [3.25, 4.15, 5.05, 5.95]
    layer_labels = ["522", "128", "128", "150"]
    for i, (x, lab) in enumerate(zip(layer_x, layer_labels)):
        rounded_box(ax, x, 7.73, 0.55, 0.22, fc=PALETTE["actor_fill"], ec=PALETTE["actor_edge"], lw=0.7, radius=0.02)
        text(ax, x + 0.275, 7.84, lab, size=5.8, color=PALETTE["text_grey"])
        if i < len(layer_x) - 1:
            arrow(ax, (x + 0.55, 7.84), (layer_x[i + 1], 7.84), lw=0.7, ms=6)
    arrow(ax, (5.0, 7.62), (5.0, 7.25))
    text(ax, 5.25, 7.38, r"$\mathbf{a}^{raw}$", size=7.2, weight="bold", ha="left")

    # Module 1.
    rounded_box(ax, 0.55, 4.95, 6.35, 2.30, fc=PALETTE["m1_fill"], ec=PALETTE["m1_main"], lw=2.0)
    title_bar(ax, 0.55, 4.95, 6.35, 2.30, "Module 1: DA-BHF - Degradation-Aware Battery Health Filter", PALETTE["m1_main"])
    rounded_box(ax, 0.90, 5.62, 2.75, 1.00, fc="white", ec=PALETTE["m1_main"], lw=0.9, radius=0.03)
    text(ax, 2.275, 6.40, "Degradation Cost Model", size=6.7, color=PALETTE["m1_main"], weight="bold")
    text(ax, 2.275, 6.14, r"$C_i^{deg}=E_i^{disch}c_{kWh}M_i$", size=5.9)
    text(ax, 2.275, 5.92, r"$M_i=1+\beta_{soc}R_i^{soc}+\beta_{dep}I_i^{dep}$", size=5.7)
    text(ax, 2.275, 5.72, r"$R_i^{soc}=\max(0,(\mathrm{SOC}^{min}-\mathrm{SOC}_i)/\mathrm{SOC}^{min})$", size=4.4, color=PALETTE["text_grey"])

    rounded_box(ax, 4.00, 5.62, 2.55, 1.00, fc="white", ec=PALETTE["m1_main"], lw=0.9, radius=0.03)
    text(ax, 5.275, 6.40, "SOC-Aware Gating", size=6.7, color=PALETTE["m1_main"], weight="bold")
    text(ax, 5.275, 6.14, r"$C_i^{deg}>E_i^{rev}(1+\delta)$ ?", size=5.8)
    text(ax, 5.275, 5.92, r"Block discharge; else pass", size=5.9, color=PALETTE["m1_main"], weight="bold")
    text(ax, 5.275, 5.72, r"$\mathbf{a}^{health}=\mathbf{a}^{raw}\odot\mathcal{G}(\mathbf{a}^{raw})$", size=4.8, color=PALETTE["text_grey"])
    text(ax, 3.72, 5.18, "Per-EV electrochemical scale  |  interpretable  |  independently configurable", size=5.8, color=PALETTE["m1_main"])

    # Module 2.
    rounded_box(ax, 0.55, 2.10, 6.35, 2.55, fc=PALETTE["m2_fill"], ec=PALETTE["m2_main"], lw=2.0)
    title_bar(ax, 0.55, 2.10, 6.35, 2.55, "Module 2: TADSP - Topology-Aware Diff. Safety Projection", PALETTE["m2_main"], size=7.4)
    rounded_box(ax, 0.88, 2.90, 2.75, 1.05, fc="white", ec=PALETTE["m2_main"], lw=0.9, radius=0.03)
    text(ax, 2.255, 3.74, "K-Matrix + Ray-CBF", size=6.7, color=PALETTE["m2_main"], weight="bold")
    text(ax, 2.255, 3.47, r"$\hat{\mathbf{v}}=\mathbf{v}_0+\mathbf{K}\mathbf{P}(\mathbf{a})$", size=5.6)
    text(ax, 2.255, 3.24, r"$\lambda=\min(1,\{r^u_b\},\{r^l_b\})$", size=5.6)
    text(ax, 2.255, 3.03, r"$\mathbf{a}^{proj}=\tau\lambda\mathbf{a}^{health}$", size=5.6)

    rounded_box(ax, 4.00, 2.90, 2.55, 1.05, fc="white", ec=PALETTE["m2_main"], lw=0.9, radius=0.03)
    text(ax, 5.275, 3.74, "Top-k Selection", size=6.7, color=PALETTE["innov_main"], weight="bold")
    text(ax, 5.275, 3.47, r"$score_b=|\hat v_b-v_b^{bound}|$", size=5.5)
    text(ax, 5.275, 3.25, r"$+\alpha\,\mathrm{rowSum}(|K_b|)$", size=5.5)
    text(ax, 5.275, 3.03, r"$Top$-$k\rightarrow\mathcal{B}_{act}$; $O(n^2)\rightarrow O(kn)$", size=5.0, color=PALETTE["innov_main"], weight="bold")

    rounded_box(ax, 1.38, 2.36, 4.70, 0.34, fc="#FFF7ED", ec=PALETTE["env_edge"], lw=0.9, radius=0.03)
    text(ax, 3.73, 2.53, r"UV Rescue: reduce charging and allow moderate discharge on $V<V^{min}$", size=5.8, color=PALETTE["m2_main"])
    text(ax, 3.72, 2.24, "Per-bus power-flow scale  |  baseline-preserving  |  differentiable", size=5.8, color=PALETTE["m2_main"])
    arrow(ax, (3.72, 4.95), (3.72, 4.65))
    text(ax, 3.98, 4.82, r"$\mathbf{a}^{health}$", size=7.0, weight="bold", ha="left")
    arrow(ax, (6.90, 3.35), (7.35, 3.35))
    text(ax, 7.20, 3.62, r"$\mathbf{a}^{safe}$", size=7.0, weight="bold")

    # Environment and annotations.
    rounded_box(ax, 7.58, 3.15, 2.05, 3.20, fc=PALETTE["env_fill"], ec=PALETTE["env_edge"], lw=1.5)
    text(ax, 8.605, 6.03, "V2G Environment", size=7.5, weight="bold")
    text(ax, 8.605, 5.58, r"Execute $\mathbf{a}^{safe}$", size=6.4, color=PALETTE["text_grey"])
    text(ax, 8.605, 5.18, r"Return $r_t$, $s_{t+1}$", size=6.4, color=PALETTE["text_grey"])
    text(ax, 8.03, 4.65, "Battery degradation", size=5.9, color=PALETTE["m1_main"], ha="left")
    text(ax, 8.03, 4.36, "Voltage violation", size=5.9, color=PALETTE["m2_main"], ha="left")
    text(ax, 8.03, 4.07, "User satisfaction", size=5.9, color=PALETTE["text_grey"], ha="left")
    text(ax, 8.03, 3.78, "System profit", size=5.9, color=PALETTE["text_grey"], ha="left")
    arrow(ax, (7.35, 4.35), (7.58, 4.35))
    arrow(ax, (9.63, 3.25), (7.55, 9.10), color=PALETTE["arrow_fb"], lw=0.8, ls=(0, (6, 3)), rad=0.50)
    text(ax, 9.25, 7.42, "feedback", size=5.5, color=PALETTE["text_grey"], style="italic")

    ax.plot([7.23, 7.23], [4.72, 6.18], color=PALETTE["text_grey"], lw=0.7, ls=(0, (6, 3)))
    text(ax, 7.38, 5.82, "Decoupled", size=6.0, color=PALETTE["text_grey"], style="italic", ha="left")
    text(ax, 7.38, 5.50, "No shared", size=5.5, color=PALETTE["text_grey"], ha="left")
    text(ax, 7.38, 5.25, "parameters", size=5.5, color=PALETTE["text_grey"], ha="left")
    text(ax, 7.38, 4.93, "No shared", size=5.5, color=PALETTE["text_grey"], ha="left")
    text(ax, 7.38, 4.68, "gradients", size=5.5, color=PALETTE["text_grey"], ha="left")

    rounded_box(ax, 1.10, 0.55, 6.55, 0.82, fc=PALETTE["innov_fill"], ec=PALETTE["innov_main"], lw=1.6)
    text(ax, 4.38, 1.12, "Key Methodological Contribution", size=7.0, color="#065F46", weight="bold")
    text(ax, 4.38, 0.88, r"Topology-aware active constraint selection: $O(n^2)\rightarrow O(kn)$,  $CRR=1-k/n$", size=6.6, weight="bold")
    text(ax, 4.38, 0.67, "Only top-k most critical buses monitored per step", size=5.8, color=PALETTE["text_grey"])

    save_pub(fig, "fig_ch3_01_framework")


def fig_3_2_degradation_curve():
    soc = np.linspace(0.0, 1.0, 500)
    soc_min, soc_soft = 0.15, 0.30
    beta_soc, beta_dep = 2.0, 1.0
    r_soc = np.maximum(0, (soc_min - soc) / soc_min)
    normal = 1 + beta_soc * r_soc
    depart = normal + beta_dep

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.axvspan(0, soc_min, color="#FEE2E2", alpha=0.45, lw=0)
    ax.axvspan(soc_min, soc_soft, color="#FEF3C7", alpha=0.42, lw=0)
    ax.axvspan(soc_soft, 1.0, color="#D1FAE5", alpha=0.42, lw=0)
    ax.plot(soc, normal, color=PALETTE["m1_main"], lw=1.8, label=r"$I_i^{dep}=0$")
    ax.plot(soc, depart, color=PALETTE["m2_main"], lw=1.2, ls=(0, (6, 3)), label=r"$I_i^{dep}=1$")
    ax.axhline(1.0, color=PALETTE["text_lgt"], lw=0.6, ls=":")
    for x in [soc_min, soc_soft]:
        ax.axvline(x, color=PALETTE["text_lgt"], lw=0.6, ls=(0, (2, 2)))
    for x in [soc_min, soc_soft]:
        y = 1 + beta_soc * max(0, (soc_min - x) / soc_min)
        ax.scatter([x], [y], s=16, color=PALETTE["m1_main"], zorder=5)

    ax.text(0.075, 2.55, "Hard\nProtection", ha="center", va="center", fontsize=6, fontweight="bold", color="#991B1B")
    ax.text(0.225, 2.55, "Soft\nConstraint", ha="center", va="center", fontsize=6, fontweight="bold", color="#92400E")
    ax.text(0.64, 2.55, "Normal Operation", ha="center", va="center", fontsize=6, fontweight="bold", color="#065F46")
    ax.text(soc_min, 0.78, r"$SOC^{min}$", ha="center", va="top", fontsize=5.5, color=PALETTE["text_grey"])
    ax.text(soc_soft, 0.78, r"$SOC^{soft}$", ha="center", va="top", fontsize=5.5, color=PALETTE["text_grey"])
    ax.text(0.57, 3.15, r"$\beta_{soc}=2.0,\ \beta_{dep}=1.0$", fontsize=5.6, color=PALETTE["text_grey"])

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.8, 3.55)
    ax.set_xlabel("State-of-Charge (SOC)", fontsize=7)
    ax.set_ylabel("Degradation Cost Multiplier", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(loc="upper right", fontsize=5.8, handlelength=2.4)
    save_pub(fig, "fig_ch3_02_degradation_curve")


def fig_3_3_raycbf_geometry():
    vmin, vmax = 0.95, 1.05
    v0 = np.array([1.0, 1.0])
    d_unsafe = np.array([0.04, -0.07])
    unsafe_tip = v0 + d_unsafe
    t_intersect = (vmin - v0[1]) / d_unsafe[1]
    projected_tip = v0 + t_intersect * d_unsafe
    safe_tip = v0 + np.array([0.03, 0.025])

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.set_xlim(0.90, 1.105)
    ax.set_ylim(0.895, 1.115)
    ax.add_patch(Rectangle((vmin, vmin), vmax - vmin, vmax - vmin, facecolor="#F0FDF4", edgecolor=PALETTE["text_dark"], lw=1.2))
    for x in [vmin, vmax]:
        ax.axvline(x, color=PALETTE["text_lgt"], lw=0.55, ls=":")
    for y in [vmin, vmax]:
        ax.axhline(y, color=PALETTE["text_lgt"], lw=0.55, ls=":")

    ax.scatter([v0[0]], [v0[1]], color=PALETTE["text_dark"], s=18, zorder=5)
    ax.annotate("", xy=safe_tip, xytext=v0, arrowprops=dict(arrowstyle="->", color="#8BCF8B", lw=2.0))
    ax.annotate("", xy=unsafe_tip, xytext=v0, arrowprops=dict(arrowstyle="->", color=PALETTE["m2_main"], lw=1.5, alpha=0.45))
    ax.annotate("", xy=projected_tip, xytext=v0, arrowprops=dict(arrowstyle="->", color=PALETTE["m1_main"], lw=2.0, linestyle=(0, (5, 3))))
    ax.plot(unsafe_tip[0], unsafe_tip[1], marker="x", color=PALETTE["m2_main"], markersize=8, mew=1.5)
    ax.scatter([projected_tip[0]], [projected_tip[1]], color=PALETTE["m1_main"], s=14, zorder=6)

    ax.text(1.02, 1.085, "Feasible Region", fontsize=6, color=PALETTE["text_grey"], fontstyle="italic", ha="center")
    ax.text(v0[0] - 0.006, v0[1] + 0.006, r"$v_0$", fontsize=6.5, ha="right")
    ax.text(safe_tip[0] + 0.006, safe_tip[1] + 0.004, r"$\lambda=1$", fontsize=6.5, color="#065F46", fontweight="bold")
    ax.text(safe_tip[0] + 0.006, safe_tip[1] - 0.010, "(safe)", fontsize=5.5, color=PALETTE["text_grey"])
    ax.text(projected_tip[0] + 0.006, projected_tip[1] - 0.004, r"$\lambda<1$", fontsize=6.5, color=PALETTE["m1_main"], fontweight="bold")
    ax.text(projected_tip[0] + 0.006, projected_tip[1] - 0.017, "(projected)", fontsize=5.5, color=PALETTE["text_grey"])
    ax.text(1.0, 0.916, r"$[V^{min},V^{max}]$", fontsize=5.5, color=PALETTE["text_grey"], ha="center")

    ax.set_xlabel(r"$v_1$ (p.u.)", fontsize=7, color="#4D4D4D")
    ax.set_ylabel(r"$v_2$ (p.u.)", fontsize=7, color="#4D4D4D")
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal", adjustable="box")
    save_pub(fig, "fig_ch3_03_raycbf_geometry")


def read_edges():
    lines_file = NETWORK_DIR / "Lines_34.csv"
    with lines_file.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)
    edges = []
    for row in rows[1:]:
        if len(row) < 2:
            continue
        try:
            u, v = int(float(row[0])), int(float(row[1]))
        except ValueError:
            continue
        edges.append((u, v))
    return edges


def tree_layout(edges):
    nodes = sorted({n for e in edges for n in e})
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)
    parent = {1: None}
    depth = {1: 0}
    q = deque([1])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(graph[u]):
            if v not in parent:
                parent[v] = u
                depth[v] = depth[u] + 1
                q.append(v)
    levels = defaultdict(list)
    for n in nodes:
        levels[depth.get(n, 0)].append(n)
    pos = {1: (0.0, 0.0)}
    max_depth = max(levels) if levels else 1
    for d in range(1, max_depth + 1):
        level_nodes = levels[d]
        angles = np.linspace(-110, 110, len(level_nodes)) if len(level_nodes) > 1 else np.array([0])
        radius = d / max_depth
        for n, a in zip(level_nodes, angles):
            # Add a slight branch-dependent bend to avoid a perfect circle.
            p = parent.get(n, 1) or 1
            branch_offset = ((p * 37) % 17 - 8) * 0.012
            theta = np.deg2rad(a)
            pos[n] = (radius * np.cos(theta), radius * np.sin(theta) + branch_offset)
    return pos


def fig_3_4_constraint_selection():
    edges = read_edges()
    pos = tree_layout(edges)
    k_abs = np.abs(np.load(ROOT / "_k_matrix.npy"))
    row_sum = k_abs.sum(axis=1)
    top_idx = np.argsort(row_sum)[-5:]
    # K matrix excludes slack bus, so row index 0 corresponds approximately to bus 2.
    selected_buses = set((top_idx + 2).tolist())

    fig = plt.figure(figsize=(7.0, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 0.7, 1.1], wspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: topology.
    ax_a.set_title("34-Bus Distribution Network", fontsize=8, fontweight="bold", pad=5)
    for u, v in edges:
        if u in pos and v in pos:
            ax_a.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=PALETTE["text_lgt"], lw=0.8, zorder=1)
    for n, (x, y) in pos.items():
        if n == 1:
            ax_a.add_patch(Circle((x, y), 0.055, facecolor=PALETTE["text_dark"], edgecolor="white", lw=0.8, zorder=4))
            ax_a.text(x, y, "1", color="white", fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=5)
        elif n in selected_buses:
            ax_a.add_patch(Circle((x, y), 0.060, facecolor=PALETTE["m1_main"], edgecolor="white", lw=1.0, zorder=4))
        else:
            ax_a.add_patch(Circle((x, y), 0.034, facecolor="white", edgecolor=PALETTE["text_lgt"], lw=0.5, zorder=3))
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.axis("off")
    ax_a.text(-0.08, 1.02, "a", transform=ax_a.transAxes, fontsize=9, fontweight="bold", color=PALETTE["text_dark"])
    h1 = ax_a.scatter([], [], s=40, facecolor=PALETTE["m1_main"], edgecolor="white", label="Top-k selected")
    h2 = ax_a.scatter([], [], s=18, facecolor="white", edgecolor=PALETTE["text_lgt"], label="Inactive")
    ax_a.legend(handles=[h1, h2], loc="lower right", fontsize=5.5, handletextpad=0.4, borderpad=0.2)

    # Panel b: formula.
    ax_b.set_title("Risk Scoring", fontsize=8, fontweight="bold", pad=5)
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")
    ax_b.text(-0.08, 1.02, "b", transform=ax_b.transAxes, fontsize=9, fontweight="bold", color=PALETTE["text_dark"])
    rounded_box(ax_b, 0.08, 0.58, 0.84, 0.30, fc="#F8F8F8", ec=PALETTE["actor_edge"], lw=0.9, radius=0.03)
    text(ax_b, 0.50, 0.80, r"$score_b=|\hat v_b-v_b^{bound}|$", size=7.1)
    text(ax_b, 0.50, 0.70, "(voltage proximity)", size=5.5, color=PALETTE["text_grey"], style="italic")
    text(ax_b, 0.50, 0.62, r"$+\alpha\sum_j |K_{bj}|$", size=7.1)
    arrow(ax_b, (0.50, 0.55), (0.50, 0.43), color=PALETTE["innov_main"], lw=1.2, ms=9)
    rounded_box(ax_b, 0.08, 0.12, 0.84, 0.27, fc="#D1FAE5", ec=PALETTE["innov_main"], lw=1.3, radius=0.03)
    text(ax_b, 0.50, 0.31, r"Top-$k$ $\rightarrow$ Active Set", size=7.2, color="#065F46", weight="bold")
    text(ax_b, 0.50, 0.22, r"$CRR=1-k/n$", size=6.4)
    text(ax_b, 0.50, 0.15, r"$O(n^2)\rightarrow O(kn)$", size=6.4, color="#065F46", weight="bold")

    # Panel c: K heatmap.
    vmax = np.percentile(k_abs, 95)
    im = ax_c.imshow(k_abs, cmap="YlOrRd", aspect="auto", vmin=0, vmax=vmax)
    for idx in top_idx:
        ax_c.axhspan(idx - 0.5, idx + 0.5, color=PALETTE["innov_main"], alpha=0.25, lw=0)
    ax_c.set_title(r"$|\mathbf{K}|$ Sensitivity Matrix", fontsize=8, fontweight="bold", pad=5)
    ax_c.set_xlabel("Bus j (power injection)", fontsize=6.5)
    ax_c.set_ylabel("Bus b (voltage response)", fontsize=6.5)
    ax_c.tick_params(labelsize=5.5, length=2)
    ax_c.text(-0.08, 1.02, "c", transform=ax_c.transAxes, fontsize=9, fontweight="bold", color=PALETTE["text_dark"])
    cb = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.set_label(r"$|K_{bj}|$", fontsize=6.5)

    save_pub(fig, "fig_ch3_04_constraint_selection")


def main():
    fig_3_1_architecture()
    fig_3_2_degradation_curve()
    fig_3_3_raycbf_geometry()
    fig_3_4_constraint_selection()
    print("Saved fig_ch3_01_framework, fig_ch3_02_degradation_curve, fig_ch3_03_raycbf_geometry, fig_ch3_04_constraint_selection")


if __name__ == "__main__":
    main()
