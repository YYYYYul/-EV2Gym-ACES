#!/usr/bin/env python
"""FIG 3-2: Degradation Cost Multiplier — nature-figure style.
Core conclusion: DA-BHF produces a nonlinear cost surge in low-SOC regimes,
creating three distinct protection zones that justify the gating mechanism.
Archetype: schematic-led composite (single quantitative curve with zone annotation).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ── Nature-figure rcParams ──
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

# ── PALETTE ──
PAL = {
    "blue_main":      "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2":        "#AADCA9",
    "red_1":          "#F6CFCB",
    "red_2":          "#E9A6A1",
    "red_strong":     "#B64342",
    "neutral_light":  "#CFCECE",
    "neutral_mid":    "#767676",
    "neutral_dark":   "#4D4D4D",
    "neutral_black":  "#272727",
    "gold":           "#FFD700",
}

# ── Parameters ──
SOC_MIN  = 0.15
SOC_SOFT = 0.30
BETA_SOC = 2.0
BETA_DEP = 1.0

soc = np.linspace(0.0, 1.0, 500)
R_soc = np.maximum(0, (SOC_MIN - soc) / SOC_MIN)
multiplier_normal  = 1 + BETA_SOC * R_soc
multiplier_depart  = 1 + BETA_SOC * R_soc + BETA_DEP * 1.0

# ── Figure ──
fig, ax = plt.subplots(1, 1, figsize=(3.54, 2.6))  # single column, ~90 mm

# Zone backgrounds
ax.fill_between([0, SOC_MIN],  -0.1, 4.0, color=PAL["red_1"], alpha=0.5, zorder=0)
ax.fill_between([SOC_MIN, SOC_SOFT], -0.1, 4.0, color=PAL["gold"], alpha=0.3, zorder=0)
ax.fill_between([SOC_SOFT, 1.0],   -0.1, 4.0, color=PAL["green_2"], alpha=0.4, zorder=0)

# Zone dividers
for x in [SOC_MIN, SOC_SOFT]:
    ax.axvline(x=x, color=PAL["neutral_mid"], linestyle=':', linewidth=0.6, alpha=0.7)

# Reference line
ax.axhline(y=1.0, color=PAL["neutral_light"], linestyle='--', linewidth=0.6)

# Curves
ax.plot(soc, multiplier_normal, color=PAL["blue_main"], linewidth=1.8,
        label='Normal (I_dep = 0)')
ax.plot(soc, multiplier_depart, color=PAL["red_strong"], linewidth=1.2,
        linestyle='--', dashes=(5, 3),
        label='Near departure (I_dep = 1)')

# Zone labels
ax.text(SOC_MIN/2, 3.05, 'Hard\nprotection', ha='center', fontsize=6,
        color=PAL["red_strong"], fontweight='bold', linespacing=1.2)
ax.text((SOC_MIN+SOC_SOFT)/2, 3.05, 'Soft\nconstraint', ha='center', fontsize=6,
        color='#B45309', fontweight='bold', linespacing=1.2)
ax.text((SOC_SOFT+1.0)/2, 3.05, 'Normal\noperation', ha='center', fontsize=6,
        color='#065F46', fontweight='bold', linespacing=1.2)

# Boundary markers
ax.annotate('SOC_min', xy=(SOC_MIN, 1.0), fontsize=5.5, color=PAL["neutral_mid"],
             ha='center', va='bottom')
ax.annotate('SOC_soft', xy=(SOC_SOFT, 1.0), fontsize=5.5, color=PAL["neutral_mid"],
             ha='center', va='bottom')

# Point markers
ax.plot(SOC_MIN, 1.0, 'o', color=PAL["neutral_black"], markersize=3, zorder=5)
ax.plot(SOC_SOFT, 1.0, 'o', color=PAL["neutral_black"], markersize=3, zorder=5)

# Axes
ax.set_xlabel('State-of-Charge (SOC)', fontsize=7, color=PAL["neutral_dark"])
ax.set_ylabel('Degradation cost multiplier', fontsize=7, color=PAL["neutral_dark"])
ax.set_xlim(0, 1.0)
ax.set_ylim(0.9, 3.4)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

# Legend
ax.legend(loc='upper right', fontsize=6, handlelength=2.0)

# Spine color
for spine in ax.spines.values():
    spine.set_color(PAL["neutral_mid"])
ax.tick_params(colors=PAL["neutral_mid"], labelsize=6)

# Styling
ax.grid(True, alpha=0.15, color=PAL["neutral_light"])

plt.tight_layout(pad=0.4)

def save_pub_py(fig, filename, dpi=600):
    fig.savefig(f"{filename}.svg", bbox_inches="tight")
    fig.savefig(f"{filename}.pdf", bbox_inches="tight")
    fig.savefig(f"{filename}.png", dpi=300, bbox_inches="tight")

save_pub_py(fig, "fig_ch3_02_degradation_curve")
print("Saved: fig_ch3_02_degradation_curve.svg / .pdf / .png")
plt.close()
