#!/usr/bin/env python
"""FIG 4-1: Battery Degradation & Discharge Analysis — nature-figure style."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

PAL = {
    "blue":  "#0F4D92", "red": "#B64342", "green": "#8BCF8B",
    "grey":  "#767676", "dark": "#272727", "lgt": "#CFCECE",
}

# ── Data ──
# Degradation (total %)
deg_A, deg_std_A = 0.02979, 0.0014
deg_B, deg_std_B = 0.02898, 0.0015
deg_D, deg_std_D = 0.02501, 0.0015

# Discharge energy (kWh)
edis_A, edis_std_A = 713, 325
edis_B, edis_std_B = 563, 288
edis_D, edis_std_D = 210, 83

labels = ["Pure\nTD3", "M1\nOnly", "Full\nACES"]
colors = [PAL["grey"], PAL["blue"], PAL["red"]]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

# ── Panel (a): Total Degradation ──
x = np.arange(3)
bars1 = ax1.bar(x, [deg_A, deg_B, deg_D], 0.5,
                yerr=[deg_std_A, deg_std_B, deg_std_D],
                color=colors, edgecolor="white", linewidth=0.8,
                capsize=4, error_kw={"linewidth": 0.8, "capthick": 0.8})
for bar, val in zip(bars1, [deg_A, deg_B, deg_D]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
             f"{val:.4f}", ha="center", fontsize=6.5, color=PAL["dark"])
ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=6.5)
ax1.set_ylabel("Battery Degradation (%)", fontsize=7, color=PAL["dark"])
ax1.set_title("(a) Total Degradation", fontsize=8, fontweight="bold", color=PAL["dark"], pad=6)
ax1.set_ylim(0.020, 0.034)
ax1.tick_params(colors=PAL["grey"], labelsize=6)
for spine in ax1.spines.values(): spine.set_color(PAL["grey"])

# ── Panel (b): Discharge Energy ──
bars2 = ax2.bar(x, [edis_A, edis_B, edis_D], 0.5,
                yerr=[edis_std_A, edis_std_B, edis_std_D],
                color=colors, edgecolor="white", linewidth=0.8,
                capsize=4, error_kw={"linewidth": 0.8, "capthick": 0.8})
for bar, val in zip(bars2, [edis_A, edis_B, edis_D]):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
             f"{int(val)}", ha="center", fontsize=6.5, color=PAL["dark"])
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=6.5)
ax2.set_ylabel("Discharge Energy (kWh)", fontsize=7, color=PAL["dark"])
ax2.set_title("(b) Total Discharge Energy", fontsize=8, fontweight="bold", color=PAL["dark"], pad=6)
ax2.tick_params(colors=PAL["grey"], labelsize=6)
for spine in ax2.spines.values(): spine.set_color(PAL["grey"])

# ── Shared annotation ──
fig.text(0.5, 0.01, "Error bars: ±1 std across 25 evaluation episodes. M1=DA-BHF (cost=0.12), D=Full ACES+UV.",
         ha="center", fontsize=5.5, color=PAL["grey"], style="italic")

plt.tight_layout(pad=0.8, rect=[0, 0.03, 1, 1])

def save(fig, name):
    for ext in ["svg", "pdf"]: fig.savefig(f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(f"{name}.png", dpi=400, bbox_inches="tight")
save(fig, "fig_ch4_01_degradation")
print("Saved: fig_ch4_01_degradation.{svg,pdf,png}")
plt.close()
