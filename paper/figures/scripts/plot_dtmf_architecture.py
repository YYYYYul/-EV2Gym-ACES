#!/usr/bin/env python
"""Generate DTMF Architecture Figure for paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(9, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis('off')

# Color scheme
M1_BLUE = '#2563EB'
M1_LIGHT = '#DBEAFE'
M2_ORANGE = '#EA580C'
M2_LIGHT = '#FED7AA'
GREEN = '#059669'
GREEN_LIGHT = '#D1FAE5'
GRAY_BG = '#F3F4F6'
GRAY_BORDER = '#9CA3AF'
ACTOR_BG = '#EFF6FF'
ENV_BG = '#FEF2F2'
WHITE = '#FFFFFF'
DARK = '#1F2937'

def draw_box(ax, x, y, w, h, color, fill, lw=1.5, ls='-'):
    """Draw a rounded rectangle."""
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=3",
                          facecolor=fill, edgecolor=color, linewidth=lw, linestyle=ls)
    ax.add_patch(rect)

def draw_arrow(ax, x1, y1, x2, y2, color=DARK, lw=1.5):
    """Draw an arrow."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                               connectionstyle='arc3,rad=0'))

def draw_line(ax, x1, y1, x2, y2, color=DARK, lw=1.5):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw)

# ============================================================
# TOP ROW: State + TD3 Actor
# ============================================================
# State box
draw_box(ax, 0.5, 6.6, 2.0, 0.8, GRAY_BORDER, GRAY_BG)
ax.text(1.5, 7.15, 'State s$_t$', ha='center', va='center', fontsize=10, fontweight='bold', color=DARK)
ax.text(1.5, 6.85, 'SOC, Price, Voltage, EV status', ha='center', va='center', fontsize=7, color=GRAY_BORDER)

# TD3 Actor box
draw_box(ax, 3.0, 6.6, 2.2, 0.8, GRAY_BORDER, ACTOR_BG)
ax.text(4.1, 7.15, 'TD3 Actor', ha='center', va='center', fontsize=10, fontweight='bold', color=DARK)
ax.text(4.1, 6.85, r'$\mu_\phi(\mathbf{s}_t)$', ha='center', va='center', fontsize=8, color=DARK)

# Arrow: State → Actor
draw_arrow(ax, 2.5, 7.0, 3.0, 7.0)

# a_raw label
ax.text(5.35, 7.0, r"$\mathbf{a}^{\mathrm{raw}}$", fontsize=9, fontweight='bold', color=DARK, ha='center', va='center')

# Arrow: Actor → a_raw
draw_arrow(ax, 5.2, 7.0, 5.7, 7.0, GRAY_BORDER)

# ============================================================
# MIDDLE: Module 1 — DA-BHF (Blue)
# ============================================================
draw_box(ax, 0.5, 3.8, 5.5, 2.3, M1_BLUE, M1_LIGHT, lw=2)

# Module title
ax.text(3.25, 5.85, 'Module 1: DA-BHF', ha='center', va='center',
        fontsize=11, fontweight='bold', color=M1_BLUE)
ax.text(3.25, 5.55, 'Degradation-Aware Battery Health Filter',
        ha='center', va='center', fontsize=8, color=M1_BLUE, style='italic')

# Inner formula box
draw_box(ax, 0.9, 4.0, 4.7, 1.3, M1_BLUE, WHITE, lw=0.8)
ax.text(3.25, 5.15, r'$C_i^{\mathrm{deg}} = E_i^{\mathrm{disch}} \cdot c_{\mathrm{kWh}}$',
        ha='center', va='center', fontsize=8, color=DARK)
ax.text(3.25, 4.85, r'$\times\,(1 + \beta_{\mathrm{soc}}R_i^{\mathrm{soc}} + \beta_{\mathrm{dep}}I_i^{\mathrm{dep}})$',
        ha='center', va='center', fontsize=8, color=DARK)
ax.text(3.25, 4.5, r'$C_i^{\mathrm{deg}} > \mathrm{Revenue} \Rightarrow$ ',
        ha='center', va='center', fontsize=8, color=M1_BLUE, fontweight='bold')
ax.text(3.25, 4.2, r'$\mathrm{Block\ Discharge}$',
        ha='center', va='center', fontsize=8, color=M1_BLUE, fontweight='bold')

# Bottom tags
ax.text(3.25, 3.95, r'$\bullet$ Per-EV Electrochemical Scale   $\bullet$ Interpretable & Auditable',
        ha='center', va='center', fontsize=7, color=M1_BLUE)

# Arrow: a_raw → M1 (curved down)
ax.annotate('', xy=(3.0, 6.1), xytext=(5.7, 7.0),
            arrowprops=dict(arrowstyle='->', color=DARK, lw=1.5,
                           connectionstyle='arc3,rad=-0.35'))

# a_health label
ax.text(6.2, 5.35, r"$\mathbf{a}^{\mathrm{health}}$", fontsize=9, fontweight='bold', color=DARK, ha='center', va='center')

# Arrow M1 → a_health
draw_arrow(ax, 6.0, 5.35, 6.5, 5.35, GRAY_BORDER)

# ============================================================
# BOTTOM: Module 2 — TADSP (Orange)
# ============================================================
draw_box(ax, 0.5, 1.1, 5.5, 2.3, M2_ORANGE, M2_LIGHT, lw=2)

ax.text(3.25, 3.15, 'Module 2: TADSP', ha='center', va='center',
        fontsize=11, fontweight='bold', color=M2_ORANGE)
ax.text(3.25, 2.85, 'Topology-Aware Differentiable Safety Projection',
        ha='center', va='center', fontsize=8, color=M2_ORANGE, style='italic')

# Inner formula box
draw_box(ax, 0.9, 1.3, 4.7, 1.3, M2_ORANGE, WHITE, lw=0.8)
ax.text(3.25, 2.45, r'$\hat{\mathbf{v}} = \mathbf{v}_0 + \mathbf{K} \cdot \mathbf{P}(\mathbf{a})$',
        ha='center', va='center', fontsize=8, color=DARK)
ax.text(3.25, 2.1, r'$\lambda = \min(1,\{r_b^u\},\{r_b^l\})$  ',
        ha='center', va='center', fontsize=8, color=DARK)
ax.text(3.25, 1.8, r'$\mathbf{a}^{\mathrm{proj}} = \tau\lambda\mathbf{a}^{\mathrm{health}}$',
        ha='center', va='center', fontsize=8, color=DARK)
ax.text(3.25, 1.5, r'UV Rescue: $\downarrow$charging on $V<V_{\min}$',
        ha='center', va='center', fontsize=7, color=M2_ORANGE)

# Bottom tags
ax.text(3.25, 1.25, r'$\bullet$ Per-Bus Power-Flow Scale   $\bullet$ Baseline-Preserving',
        ha='center', va='center', fontsize=7, color=M2_ORANGE)

# Arrow: a_health → M2 (curved down)
ax.annotate('', xy=(3.0, 3.4), xytext=(6.5, 5.35),
            arrowprops=dict(arrowstyle='->', color=DARK, lw=1.5,
                           connectionstyle='arc3,rad=-0.35'))

# a_safe label
ax.text(6.2, 2.7, r"$\mathbf{a}^{\mathrm{safe}}$", fontsize=9, fontweight='bold', color=DARK, ha='center', va='center')

# Arrow M2 → a_safe
draw_arrow(ax, 6.0, 2.7, 6.5, 2.7, GRAY_BORDER)

# ============================================================
# RIGHT: Environment
# ============================================================
draw_box(ax, 7.3, 3.5, 2.2, 2.2, GRAY_BORDER, ENV_BG)
ax.text(8.4, 5.1, 'V2G', ha='center', va='center', fontsize=11, fontweight='bold', color=DARK)
ax.text(8.4, 4.7, 'Environment', ha='center', va='center', fontsize=11, fontweight='bold', color=DARK)
ax.text(8.4, 4.2, 'Reward r$_t$', ha='center', va='center', fontsize=8, color=GRAY_BORDER)
ax.text(8.4, 3.9, 'Next State', ha='center', va='center', fontsize=8, color=GRAY_BORDER)

# Arrow: a_safe → Env
draw_arrow(ax, 6.7, 4.5, 7.3, 4.5)

# ============================================================
# BOTTOM: Key Innovation (Green)
# ============================================================
draw_box(ax, 1.0, -0.2, 5.0, 1.1, GREEN, GREEN_LIGHT, lw=2)

ax.text(3.0, 0.75, r'$\bigstar$  KEY METHODOLOGICAL CONTRIBUTION',
        ha='center', va='center', fontsize=9, fontweight='bold', color=GREEN)
ax.text(3.0, 0.40, r'Topology-Aware Active Constraint Selection',
        ha='center', va='center', fontsize=9, fontweight='bold', color=DARK)
ax.text(3.0, 0.05,
        'score_b = |V_b - V_bound| + alpha * sum_j|K_bj|'
        '     '
        'B_act = Top-k  score_b',
        ha='center', va='center', fontsize=7.5, color=DARK, style='italic')

# Arrow: M2 → Innovation (dashed)
ax.annotate('', xy=(3.0, 0.9), xytext=(3.0, 1.3),
            arrowprops=dict(arrowstyle='->', color=GREEN, lw=2, linestyle='dashed'))

# ============================================================
# SIDE: Decoupling annotation (right of M1/M2)
# ============================================================
ax.text(6.5, 4.65, 'Fully', fontsize=8, color=GRAY_BORDER, ha='center', va='center', style='italic')
ax.text(6.5, 4.40, 'Decoupled', fontsize=8, color=GRAY_BORDER, ha='center', va='center', style='italic')
ax.text(6.5, 4.15, 'No Shared', fontsize=8, color=GRAY_BORDER, ha='center', va='center', style='italic')
ax.text(6.5, 3.90, 'Parameters', fontsize=8, color=GRAY_BORDER, ha='center', va='center', style='italic')

# Vertical line on right side of modules
ax.plot([6.2, 6.2], [4.0, 5.6], color=GRAY_BORDER, lw=1, linestyle='--')
ax.plot([6.2, 6.35], [5.6, 5.6], color=GRAY_BORDER, lw=1)
ax.plot([6.2, 6.35], [4.0, 4.0], color=GRAY_BORDER, lw=1)

# ============================================================
# COMPLEXITY ANNOTATION
# ============================================================
ax.text(8.4, 0.35, r'$\mathbf{O(n^2) \rightarrow O(kn)}$',
        ha='center', va='center', fontsize=11, fontweight='bold', color=GREEN)
ax.text(8.4, 0.0, r'CRR = $1 - k/n$',
        ha='center', va='center', fontsize=9, color=DARK)

# Arrow from innovation box to complexity
ax.annotate('', xy=(7.7, 0.35), xytext=(6.0, 0.35),
            arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.5))

# ============================================================
# Save
# ============================================================
plt.tight_layout(pad=0.5)
plt.savefig('fig_dtmf_architecture.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('fig_dtmf_architecture.png', dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Saved: fig_dtmf_architecture.pdf, fig_dtmf_architecture.png")
plt.close()
