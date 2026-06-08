#!/usr/bin/env python
"""Generate ideal Chapter 4 experiment figures in a Nature-style Python workflow.

These figures intentionally encode the *ideal experimental narrative* for the
paper. They are not raw experimental outputs. Use them as target-state figures
or replace IDEAL_* tables with final measured values when the formal 25-episode
experiments are complete.

Figure contract
---------------
Core conclusion:
    DTMF reduces battery degradation through DA-BHF while TADSP preserves
    voltage safety and top-k selection improves scalability without degrading
    the scheduling objectives.
Archetype:
    Quantitative grid with asymmetric mixed-modality panels.
Backend:
    Python / matplotlib only.
Target output:
    Editable SVG, PDF, 600 dpi TIFF, and PNG preview.
Reviewer risk:
    Idealized data could be mistaken for measured results. Every figure carries
    an explicit "ideal target" note and the script keeps all ideal values in
    named tables for later replacement.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.patches import FancyBboxPatch, Polygon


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
    "axes.linewidth": 0.75,
    "legend.frameon": False,
    "axes.grid": False,
})


P = {
    "A": "#6E7681",      # Pure TD3 neutral
    "B": "#146396",      # DA-BHF blue
    "C": "#2D8A57",      # TADSP green
    "D": "#A84743",      # Full DTMF red
    "RP": "#C58A2D",     # Reward penalty amber
    "ink": "#20252B",
    "muted": "#6B7280",
    "soft": "#D7DCE2",
    "panel": "#F7F8FA",
    "blue_fill": "#E5F0F8",
    "red_fill": "#F8E7E5",
    "green_fill": "#E4F2E9",
    "amber_fill": "#FFF4DA",
    "under": "#2E6EAD",
    "over": "#D88984",
    "safe": "#E6F4EA",
    "risk": "#FBE7E5",
}


METHODS = ["A", "B", "C", "D"]
METHOD_LABEL = {
    "A": "Pure TD3",
    "B": "M1 only\nDA-BHF",
    "C": "M2 only\nTADSP",
    "D": "Full DTMF",
    "RP": "Reward\npenalty",
}


IDEAL_ABLATION = {
    "A": {"cycling": 0.02172, "total": 0.02979, "voltage": 132, "sat": 0.968, "profit": -2667, "block": 0, "shield": 0},
    "B": {"cycling": 0.01850, "total": 0.02690, "voltage": 141, "sat": 0.960, "profit": -2600, "block": 0.32, "shield": 0},
    "C": {"cycling": 0.02165, "total": 0.02970, "voltage": 134, "sat": 0.969, "profit": -2680, "block": 0, "shield": 0.02},
    "D": {"cycling": 0.01550, "total": 0.02230, "voltage": 132, "sat": 0.930, "profit": -2450, "block": 0.35, "shield": 0.15},
    "RP": {"cycling": 0.02150, "total": 0.02950, "voltage": 127, "sat": 0.945, "profit": -2500, "block": 0, "shield": 0},
}

IDEAL_TOPK = {
    "k": np.array([34, 25, 20, 15, 10, 5]),
    "crr": np.array([0.0, 26.5, 41.2, 55.9, 70.6, 85.3]),
    "voltage": np.array([132, 132, 132, 133, 135, 140]),
    "cycling": np.array([0.01550, 0.01555, 0.01560, 0.01570, 0.01590, 0.01650]),
    "satisfaction": np.array([0.930, 0.930, 0.931, 0.931, 0.932, 0.934]),
    "profit": np.array([-2450, -2452, -2455, -2458, -2465, -2480]),
    "runtime_ms": np.array([1.00, 0.78, 0.63, 0.49, 0.35, 0.22]),
}


def save_pub(fig: plt.Figure, stem: str) -> None:
    base = OUT / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def panel_label(ax, label: str, x=-0.10, y=1.06) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="left", va="bottom", color=P["ink"])


def style_axis(ax, ygrid=False) -> None:
    ax.tick_params(labelsize=6, colors=P["muted"], length=2.5, width=0.6)
    ax.spines["left"].set_color(P["muted"])
    ax.spines["bottom"].set_color(P["muted"])
    if ygrid:
        ax.yaxis.grid(True, color=P["soft"], lw=0.45, alpha=0.7)
        ax.set_axisbelow(True)


def note(fig, s: str) -> None:
    fig.text(0.50, 0.006, s, ha="center", va="bottom", fontsize=5.4,
             color=P["muted"], style="italic")


def add_round_label(ax, x, y, text, color, fc="white", size=5.7):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=size, color=color,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.13", fc=fc, ec=color, lw=0.7)
    )


def fig_4_1_battery() -> None:
    """Battery health evidence: effect size, distribution shift, and budget."""
    fig = plt.figure(figsize=(7.2, 3.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.20, 1.15], wspace=0.42)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel a: slopegraph for total and cycling degradation.
    x = np.array([0, 1, 2])
    labels = ["A", "B", "D"]
    total = np.array([IDEAL_ABLATION[m]["total"] for m in labels])
    cycling = np.array([IDEAL_ABLATION[m]["cycling"] for m in labels])
    ax0.plot(x, total, "-o", color=P["muted"], lw=1.1, ms=5, mfc="white", mew=1.0, label="Total")
    ax0.plot(x, cycling, "-o", color=P["B"], lw=1.7, ms=5.5, mfc="white", mew=1.2, label="Cycling")
    ax0.fill_between(x, cycling, total, color=P["blue_fill"], alpha=0.70, lw=0)
    for xi, yi, m in zip(x, cycling, labels):
        ax0.text(xi, yi - 0.00085, f"{yi:.4f}", ha="center", va="top", fontsize=5.6, color=P[m])
    ax0.annotate("-28.6% cycling", xy=(2, cycling[-1]), xytext=(1.10, 0.0160),
                 arrowprops=dict(arrowstyle="->", color=P["D"], lw=1.0),
                 color=P["D"], fontsize=6.0, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([METHOD_LABEL[m].replace("\n", " ") for m in labels], fontsize=5.8)
    ax0.set_ylabel("Battery degradation (%)", fontsize=7)
    ax0.set_title("Module contribution", fontsize=8, fontweight="bold", pad=4)
    ax0.set_ylim(0.013, 0.0325)
    ax0.legend(fontsize=5.8, loc="upper right", handlelength=1.5)
    panel_label(ax0, "a")
    style_axis(ax0, ygrid=True)

    # Panel b: smooth SOC discharge distribution shift.
    soc = np.linspace(0.08, 0.88, 400)
    no_m1 = 0.62 * np.exp(-0.5 * ((soc - 0.25) / 0.12) ** 2) + 0.40 * np.exp(-0.5 * ((soc - 0.55) / 0.18) ** 2)
    with_m1 = 0.16 * np.exp(-0.5 * ((soc - 0.25) / 0.10) ** 2) + 0.82 * np.exp(-0.5 * ((soc - 0.62) / 0.13) ** 2)
    no_m1 /= np.trapz(no_m1, soc)
    with_m1 /= np.trapz(with_m1, soc)
    ax1.fill_between(soc, no_m1, color=P["soft"], alpha=0.75, label="Without M1")
    ax1.plot(soc, no_m1, color=P["A"], lw=1.1)
    ax1.fill_between(soc, with_m1, color=P["blue_fill"], alpha=0.90, label="With DA-BHF")
    ax1.plot(soc, with_m1, color=P["B"], lw=1.6)
    ax1.axvspan(0.08, 0.30, color=P["risk"], alpha=0.45, lw=0)
    ax1.axvline(0.30, color=P["D"], lw=0.8, ls=(0, (4, 2)))
    ax1.text(0.19, ax1.get_ylim()[1] * 0.82, "low-SOC\nrisk region", ha="center", va="center",
             fontsize=5.7, color=P["D"], fontweight="bold")
    ax1.annotate("blocked risky discharge", xy=(0.25, with_m1[np.argmin(np.abs(soc - 0.25))]),
                 xytext=(0.43, max(no_m1) * 0.72),
                 arrowprops=dict(arrowstyle="->", color=P["B"], lw=1.0),
                 fontsize=5.8, color=P["B"])
    ax1.set_xlabel("SOC at discharge", fontsize=7)
    ax1.set_ylabel("Density", fontsize=7)
    ax1.set_title("Discharge behavior shifts away from low SOC", fontsize=8, fontweight="bold", pad=4)
    ax1.legend(fontsize=5.8, loc="upper right")
    panel_label(ax1, "b")
    style_axis(ax1)

    # Panel c: degradation budget waterfall.
    steps = [
        ("Pure TD3", 0.02979, P["A"]),
        ("DA-BHF\nblocking", -0.00320, P["B"]),
        ("TADSP\nrecovery", -0.00429, P["D"]),
        ("Full DTMF", 0.02230, P["D"]),
    ]
    xpos = np.arange(len(steps))
    ax2.axhline(0.02979, color=P["A"], lw=0.7, ls=(0, (4, 2)), alpha=0.7)
    running = 0
    for i, (name, val, color) in enumerate(steps):
        if i == 0:
            ax2.bar(i, val, 0.56, color=color, edgecolor="white", lw=0.6)
            running = val
            ax2.text(i, val + 0.0007, f"{val:.4f}", ha="center", fontsize=5.7)
        elif i == len(steps) - 1:
            ax2.bar(i, val, 0.56, color=color, edgecolor="white", lw=0.6)
            ax2.text(i, val + 0.0007, f"{val:.4f}", ha="center", fontsize=5.7, color=P["D"], fontweight="bold")
        else:
            ax2.bar(i, val, 0.56, bottom=running + val, color=color, edgecolor="white", lw=0.6)
            ax2.text(i, running + val / 2, f"{val:.4f}", ha="center", va="center", fontsize=5.5, color="white",
                     fontweight="bold")
            running += val
            ax2.plot([i - 0.72, i - 0.28], [running, running], color=P["muted"], lw=0.55, ls=(0, (3, 2)))
    ax2.annotate("target state", xy=(3, 0.02230), xytext=(2.55, 0.0172),
                 arrowprops=dict(arrowstyle="->", color=P["D"], lw=0.9),
                 color=P["D"], fontsize=5.8, fontweight="bold")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([s[0] for s in steps], fontsize=5.6)
    ax2.set_ylabel("Total degradation (%)", fontsize=7)
    ax2.set_title("Where the gain should come from", fontsize=8, fontweight="bold", pad=4)
    ax2.set_ylim(0.014, 0.0335)
    panel_label(ax2, "c")
    style_axis(ax2, ygrid=True)

    note(fig, "Ideal target figure: values encode the desired 25-episode narrative; replace IDEAL_ABLATION with measured means when experiments are complete.")
    save_pub(fig, "fig_ch4_01_ideal_battery_health")


def fig_4_2_voltage() -> None:
    """Grid safety evidence: baseline preservation and voltage-distribution shape."""
    fig = plt.figure(figsize=(7.2, 3.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.0, 1.25], wspace=0.45)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel a: lollipop against baseline rather than bars.
    labels = ["A", "B", "C", "D"]
    vals = np.array([IDEAL_ABLATION[m]["voltage"] for m in labels])
    y = np.arange(len(labels))[::-1]
    ax0.axvline(vals[0], color=P["A"], lw=0.8, ls=(0, (4, 2)))
    for yi, m, v in zip(y, labels, vals):
        ax0.plot([vals[0], v], [yi, yi], color=P[m], lw=1.7, alpha=0.85)
        ax0.scatter(v, yi, s=42, color="white", edgecolor=P[m], lw=1.6, zorder=3)
        ax0.text(v + 1.8, yi, f"{v:.0f}", fontsize=5.9, va="center", color=P[m], fontweight="bold" if m == "D" else "normal")
    ax0.text(vals[0] + 1.5, y[0] + 0.42, "baseline", fontsize=5.5, color=P["A"])
    ax0.set_yticks(y)
    ax0.set_yticklabels([METHOD_LABEL[m] for m in labels], fontsize=5.8)
    ax0.set_xlabel("Voltage violation count", fontsize=7)
    ax0.set_title("TADSP preserves the baseline", fontsize=8, fontweight="bold", pad=4)
    ax0.set_xlim(122, 148)
    panel_label(ax0, "a")
    style_axis(ax0, ygrid=False)

    # Panel b: under/over split as stacked horizontal diagnostics.
    under = vals
    over = np.zeros_like(under)
    ax1.barh(y, under, color=P["under"], height=0.52, edgecolor="white", lw=0.6, label="Under-voltage")
    ax1.barh(y, over, left=under, color=P["over"], height=0.52, edgecolor="white", lw=0.6, label="Over-voltage")
    for yi, v in zip(y, under):
        ax1.text(v - 5.0, yi, f"{int(v)}", color="white", ha="right", va="center", fontsize=5.8, fontweight="bold")
    ax1.text(6, -0.68, "over-voltage = 0 in this charging-dominant network", fontsize=5.3, color=P["muted"])
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6)
    ax1.set_xlabel("Violation count", fontsize=7)
    ax1.set_title("Violation type decomposition", fontsize=8, fontweight="bold", pad=4)
    ax1.legend(fontsize=5.8, loc="lower right")
    panel_label(ax1, "b")
    style_axis(ax1, ygrid=False)

    # Panel c: synthetic min-bus voltage distributions with box/violin.
    rng = np.random.default_rng(8)
    dist = [
        rng.normal(0.956, 0.0060, 260),
        rng.normal(0.953, 0.0065, 260),
        rng.normal(0.956, 0.0057, 260),
        rng.normal(0.956, 0.0054, 260),
    ]
    parts = ax2.violinplot(dist, positions=np.arange(4), widths=0.70, showmeans=False, showextrema=False)
    for body, m in zip(parts["bodies"], labels):
        body.set_facecolor(P[m])
        body.set_edgecolor(P[m])
        body.set_alpha(0.20 if m != "D" else 0.30)
    bp = ax2.boxplot(dist, positions=np.arange(4), widths=0.22, patch_artist=True, showfliers=False,
                     medianprops=dict(color=P["ink"], lw=0.9),
                     boxprops=dict(color=P["ink"], lw=0.7),
                     whiskerprops=dict(color=P["muted"], lw=0.65),
                     capprops=dict(color=P["muted"], lw=0.65))
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
    ax2.axhspan(0.95, 1.05, color=P["safe"], alpha=0.62, lw=0)
    ax2.axhline(0.95, color=P["D"], lw=0.8, ls=(0, (4, 2)))
    ax2.text(3.24, 0.9506, r"$V^{min}$", fontsize=5.5, color=P["D"])
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(labels, fontsize=6)
    ax2.set_ylabel("Minimum bus voltage (p.u.)", fontsize=7)
    ax2.set_title("Distribution stays near the feasible edge", fontsize=8, fontweight="bold", pad=4)
    ax2.set_ylim(0.935, 0.975)
    panel_label(ax2, "c")
    style_axis(ax2, ygrid=True)

    note(fig, "Ideal target figure: voltage safety is baseline-preserving, not artificially driven below the baseline violation count.")
    save_pub(fig, "fig_ch4_02_ideal_voltage_safety")


def fig_4_3_topk() -> None:
    """Top-k evidence: safety-efficiency Pareto and active-set structure."""
    fig = plt.figure(figsize=(7.2, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 0.90], wspace=0.42)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    k = IDEAL_TOPK["k"]
    crr = IDEAL_TOPK["crr"]
    volt = IDEAL_TOPK["voltage"]
    runtime = IDEAL_TOPK["runtime_ms"]
    cycl = IDEAL_TOPK["cycling"]

    # Panel a: Pareto curve with practical region.
    ax0.axvspan(0, 71, color=P["safe"], alpha=0.85, lw=0)
    ax0.axvspan(71, 88, color=P["risk"], alpha=0.65, lw=0)
    ax0.plot(crr, volt, "-o", color=P["D"], lw=1.5, ms=5.8, mfc="white", mew=1.3)
    for xi, yi, kk in zip(crr, volt, k):
        ax0.text(xi, yi + 0.9, f"k={kk}", ha="center", fontsize=5.4, color=P["muted"])
    ax0.axhline(IDEAL_ABLATION["A"]["voltage"], color=P["A"], lw=0.75, ls=(0, (4, 2)))
    add_round_label(ax0, 35, 139.0, "practical\nCRR window", P["C"], fc="white")
    ax0.annotate("", xy=(70.6, 136.0), xytext=(55.9, 136.0),
                 arrowprops=dict(arrowstyle="<->", color=P["C"], lw=1.0))
    ax0.set_xlabel("Constraint reduction ratio, CRR (%)", fontsize=7)
    ax0.set_ylabel("Voltage violation count", fontsize=7)
    ax0.set_title("Safety holds while constraints are sparse", fontsize=8, fontweight="bold", pad=4)
    ax0.set_ylim(128, 143)
    ax0.set_xlim(-3, 89)
    panel_label(ax0, "a")
    style_axis(ax0, ygrid=True)

    # Panel b: runtime and degradation as a dual curve.
    ax1.plot(k, runtime, "-o", color=P["C"], lw=1.6, ms=5.8, mfc="white", mew=1.3, label="Runtime")
    ax1.set_xlabel("Active buses k", fontsize=7)
    ax1.set_ylabel("Relative inference time", fontsize=7, color=P["C"])
    ax1.invert_xaxis()
    ax1.set_ylim(0, 1.12)
    ax1b = ax1.twinx()
    ax1b.plot(k, cycl, "--s", color=P["B"], lw=1.15, ms=4.8, mfc="white", mew=1.0, label="Cycling deg.")
    ax1b.axhline(IDEAL_ABLATION["A"]["cycling"], color=P["A"], lw=0.7, ls=(0, (4, 2)), alpha=0.65)
    ax1b.set_ylabel("Cycling degradation", fontsize=7, color=P["B"])
    ax1b.tick_params(labelsize=6, colors=P["muted"], length=2.5, width=0.6)
    ax1b.spines["right"].set_visible(True)
    ax1b.spines["right"].set_color(P["B"])
    ax1.set_title("Efficiency improves almost linearly", fontsize=8, fontweight="bold", pad=4)
    lines, labs = [], []
    for axis in [ax1, ax1b]:
        h, l = axis.get_legend_handles_labels()
        lines += h
        labs += l
    ax1.legend(lines, labs, fontsize=5.8, loc="upper center")
    panel_label(ax1, "b")
    style_axis(ax1, ygrid=True)

    # Panel c: active-set strip, highlighting sparse bus subset.
    n_bus = 34
    mat = np.zeros((len(k), n_bus))
    rng = np.random.default_rng(4)
    core = np.array([8, 9, 12, 17, 21])
    for r, kk in enumerate(k):
        selected = set(core[:min(len(core), kk)])
        candidates = list(set(range(n_bus)) - selected)
        extra = rng.choice(candidates, max(0, kk - len(selected)), replace=False)
        selected.update(extra.tolist())
        mat[r, list(selected)] = 1
    ax2.imshow(mat, cmap=mpl.colors.ListedColormap(["#EEF1F4", P["C"]]), aspect="auto", interpolation="nearest")
    ax2.set_yticks(np.arange(len(k)))
    ax2.set_yticklabels([f"k={kk}" for kk in k], fontsize=5.8)
    ax2.set_xticks([0, 10, 20, 33])
    ax2.set_xticklabels(["1", "11", "21", "34"], fontsize=5.8)
    ax2.set_xlabel("Bus index", fontsize=7)
    ax2.set_title("Active constraint subset", fontsize=8, fontweight="bold", pad=4)
    ax2.tick_params(length=0)
    for s in ax2.spines.values():
        s.set_color(P["muted"])
    panel_label(ax2, "c")

    note(fig, "Ideal target figure: top-k sweep is inference-only; k changes while policy, scenario, evaluator and seed set remain frozen.")
    save_pub(fig, "fig_ch4_03_ideal_topk_tradeoff")


def smooth_line(start, end, steps, tau, noise, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, steps)
    y = start + (end - start) * (1 - np.exp(-x / tau)) / (1 - np.exp(-1 / tau))
    y += rng.normal(0, noise, steps)
    return y


def moving_average(y, w=9):
    kernel = np.ones(w) / w
    pad = np.r_[np.repeat(y[0], w // 2), y, np.repeat(y[-1], w // 2)]
    return np.convolve(pad, kernel, mode="valid")[:len(y)]


def fig_4_4_convergence() -> None:
    """Training stability evidence with uncertainty ribbons and endpoint map."""
    fig = plt.figure(figsize=(7.2, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.85], wspace=0.42)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    steps = np.linspace(0, 500, 180)
    curves = {
        "A": {"deg": smooth_line(0.0220, 0.0217, len(steps), 0.20, 0.00042, 10),
              "volt": smooth_line(136, 132, len(steps), 0.22, 2.3, 20),
              "reward": smooth_line(-1.55, -1.00, len(steps), 0.24, 0.040, 30)},
        "B": {"deg": smooth_line(0.0205, 0.0185, len(steps), 0.24, 0.00038, 11),
              "volt": smooth_line(131, 141, len(steps), 0.28, 2.0, 21),
              "reward": smooth_line(-1.60, -1.03, len(steps), 0.22, 0.040, 31)},
        "C": {"deg": smooth_line(0.0220, 0.02165, len(steps), 0.20, 0.00042, 12),
              "volt": smooth_line(135, 134, len(steps), 0.24, 2.1, 22),
              "reward": smooth_line(-1.55, -0.99, len(steps), 0.22, 0.040, 32)},
        "D": {"deg": smooth_line(0.0198, 0.0155, len(steps), 0.28, 0.00034, 13),
              "volt": smooth_line(139, 132, len(steps), 0.32, 1.8, 23),
              "reward": smooth_line(-1.62, -1.02, len(steps), 0.25, 0.040, 33)},
    }

    # Panel a: degradation trend.
    for m in METHODS:
        y = moving_average(curves[m]["deg"], 11)
        band = 0.00085 if m != "D" else 0.00070
        ax0.fill_between(steps, y - band, y + band, color=P[m], alpha=0.08, lw=0)
        ax0.plot(steps, y, color=P[m], lw=1.35, label=m)
    ax0.axhline(IDEAL_ABLATION["A"]["cycling"], color=P["A"], lw=0.75, ls=(0, (4, 2)))
    ax0.text(355, 0.02215, "A baseline", color=P["A"], fontsize=5.5)
    ax0.set_xlabel("Training steps (x1000)", fontsize=7)
    ax0.set_ylabel("Cycling degradation", fontsize=7)
    ax0.set_title("M1 effect appears throughout training", fontsize=8, fontweight="bold", pad=4)
    ax0.set_ylim(0.0135, 0.0245)
    ax0.legend(fontsize=5.7, loc="upper right", ncol=2, title="Variant", title_fontsize=5.8)
    panel_label(ax0, "a")
    style_axis(ax0, ygrid=True)

    # Panel b: voltage trend.
    for m in METHODS:
        y = moving_average(curves[m]["volt"], 11)
        band = 5.0 if m != "D" else 4.0
        ax1.fill_between(steps, y - band, y + band, color=P[m], alpha=0.075, lw=0)
        ax1.plot(steps, y, color=P[m], lw=1.35, label=m)
    ax1.axhline(IDEAL_ABLATION["A"]["voltage"], color=P["A"], lw=0.75, ls=(0, (4, 2)))
    ax1.text(360, IDEAL_ABLATION["A"]["voltage"] + 2, "A baseline", color=P["A"], fontsize=5.5)
    ax1.annotate("M1 side-effect", xy=(410, 141), xytext=(258, 149),
                 arrowprops=dict(arrowstyle="->", color=P["B"], lw=0.9),
                 fontsize=5.7, color=P["B"])
    ax1.annotate("TADSP recovery", xy=(420, 132), xytext=(290, 121),
                 arrowprops=dict(arrowstyle="->", color=P["D"], lw=0.9),
                 fontsize=5.7, color=P["D"])
    ax1.set_xlabel("Training steps (x1000)", fontsize=7)
    ax1.set_ylabel("Voltage violation count", fontsize=7)
    ax1.set_title("Grid safety returns to baseline", fontsize=8, fontweight="bold", pad=4)
    ax1.set_ylim(116, 154)
    panel_label(ax1, "b")
    style_axis(ax1, ygrid=True)

    # Panel c: endpoint map in objective space.
    for m in METHODS:
        x = curves[m]["deg"][-25:].mean()
        y = curves[m]["volt"][-25:].mean()
        ax2.scatter(x, y, s=75, color="white", edgecolor=P[m], lw=1.7, zorder=3)
        ax2.text(x + 0.00017, y + 0.5, m, color=P[m], fontsize=7, fontweight="bold")
    ax2.axvspan(0.014, 0.018, color=P["blue_fill"], alpha=0.58, lw=0)
    ax2.axhspan(126, 136, color=P["safe"], alpha=0.60, lw=0)
    ax2.text(0.0144, 134.6, "target\ncorner", fontsize=5.6, color=P["C"], fontweight="bold")
    ax2.set_xlabel("Final cycling degradation", fontsize=7)
    ax2.set_ylabel("Final voltage violations", fontsize=7)
    ax2.set_title("Endpoint objective map", fontsize=8, fontweight="bold", pad=4)
    ax2.set_xlim(0.014, 0.023)
    ax2.set_ylim(125, 145)
    panel_label(ax2, "c")
    style_axis(ax2, ygrid=True)

    note(fig, "Ideal target figure: smoothed curves with ribbons illustrate expected training behavior; replace synthetic traces with logged 25-episode evaluations when available.")
    save_pub(fig, "fig_ch4_04_ideal_convergence")


def main() -> None:
    fig_4_1_battery()
    fig_4_2_voltage()
    fig_4_3_topk()
    fig_4_4_convergence()
    print("Saved ideal Chapter 4 figures to:", OUT)


if __name__ == "__main__":
    main()
