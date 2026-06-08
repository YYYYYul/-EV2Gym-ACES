#!/usr/bin/env python
"""FIG 3-1: DTMF Architecture — MBSM-style sandwich layout.
Agent on top → two decoupled safety modules in middle → Env at bottom.
Each module nests its internal components in bordered sub-boxes.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif","font.sans-serif": ["Arial","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,"legend.frameon":False,
})

P = {
    "m1_f": "#D6E6F5","m1_e": "#0F4D92",   # DA-BHF blue
    "m2_f": "#FDE8E8","m2_e": "#B64342",   # TADSP red
    "ag_f": "#F8F8F8","ag_e": "#767676",   # Actor grey
    "env_f":"#FFF7ED","env_e":"#D4A853",   # Env warm
    "inn_f":"#DCF5E5","inn_e":"#2E9E44",   # Innovation green
    "sub_f":"#FFFFFF","sub_e":"#A8A8A8",   # Sub-box white
    "dark":"#272727","grey":"#767676","lgt":"#CFCECE",
}

fig, ax = plt.subplots(1,1,figsize=(7.0, 5.8))
ax.set_xlim(0,10); ax.set_ylim(0,8.5); ax.axis("off")

def rbox(x,y,w,h,fc,ec,lw=1.2,z=2):
    ax.add_patch(FancyBboxPatch((x,y),w,h, boxstyle="round,pad=4",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))
def arrow(x1,y1,x2,y2,c=P["dark"],lw=1.3,ls="-",r=0):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),
        arrowprops=dict(arrowstyle="->",color=c,lw=lw,linestyle=ls,
                        connectionstyle=f"arc3,rad={r}"))
def T(x,y,t,fs=7,c=P["dark"],b=False,i=False,ha="center"):
    ax.text(x,y,t,ha=ha,va="center",fontsize=fs,color=c,
            fontweight="bold" if b else "normal",style="italic" if i else "normal")

# ═══════════════════════════════════════
# TOP: State + DRL Agent
# ═══════════════════════════════════════
rbox(2.5,7.35,5.0,0.55, P["ag_f"],P["ag_e"],1.0)
T(5.0,7.62,"State  s_t  (SOC, Price, Voltage, EV status, Load)",7.5,P["dark"],b=True)

arrow(5.0,7.35,5.0,6.98)

rbox(2.5,6.35,5.0,0.63, "#FFFFFF",P["ag_e"],1.4)
T(5.0,6.75,"TD3 Actor  μφ: S → A",8,P["dark"],b=True)
T(5.0,6.52,"Deterministic policy gradient with delayed updates",6,P["grey"],i=True)

arrow(2.5,6.67,1.8,5.85,P["dark"],1.3,"-",-0.35)
T(1.6,6.45,"a_raw",7,P["dark"],b=True)

# ═══════════════════════════════════════
# MIDDLE: DA-BHF (Module 1) — Blue
# ═══════════════════════════════════════
rbox(0.4,3.55,6.0,2.2, P["m1_f"],P["m1_e"],2.0)
# Module label bar at top of box
rbox(0.4,5.45,6.0,0.3, P["m1_e"],P["m1_e"],0)
T(3.4,5.60,"Module 1: DA-BHF — Degradation-Aware Battery Health Filter",
  7.5,"#FFFFFF",b=True)

# Internal sub-box: Degradation Cost Model
rbox(0.75,4.25,2.55,1.02,P["sub_f"],P["m1_e"],0.8)
T(2.025,5.02,"Degradation Cost Model",6.5,P["m1_e"],b=True)
T(2.025,4.74,"C_i^deg = E_i^disch * c_kWh",6,P["dark"])
T(2.025,4.52,"x (1 + β_soc*R_soc + β_dep*I_dep)",6,P["dark"])
T(2.025,4.32,"Per-SOC risk + departure urgency",5.5,P["grey"],i=True)

# Internal sub-box: Gating Logic
rbox(3.65,4.25,2.45,1.02,P["sub_f"],P["m1_e"],0.8)
T(4.875,5.02,"SOC-Aware Gating",6.5,P["m1_e"],b=True)
T(4.875,4.76,"C_i^deg > Revenue (1+δ)",6,P["dark"])
T(4.875,4.54,"Block discharge",6,P["m1_e"],b=True)
T(4.875,4.32,"a_health = a_raw * G(a_raw)",6,P["grey"],i=True)

T(3.4,3.78,"Per-EV Electrochemical Scale  |  Interpretable  |  Independently Configurable",
  5.8,P["m1_e"])

# a_health arrow
arrow(6.4,4.65,7.0,4.65)
T(6.7,4.90,"a_health",7,P["dark"],b=True)

# ═══════════════════════════════════════
# MIDDLE-BOTTOM: TADSP (Module 2) — Red
# ═══════════════════════════════════════
rbox(0.4,0.85,6.0,2.55, P["m2_f"],P["m2_e"],2.0)
rbox(0.4,3.10,6.0,0.3, P["m2_e"],P["m2_e"],0)
T(3.4,3.25,"Module 2: TADSP — Topology-Aware Differentiable Safety Projection",
  7.5,"#FFFFFF",b=True)

# Sub-box 1: K + Ray-CBF
rbox(0.75,1.55,2.55,1.35,P["sub_f"],P["m2_e"],0.8)
T(2.025,2.68,"Linearized Voltage Model",6.5,P["m2_e"],b=True)
T(2.025,2.42,"v_hat = v0 + K * P(a)",6,P["dark"])
T(2.025,2.18,"Ray-CBF Safety Projection",6.5,P["m2_e"],b=True)
T(2.025,1.94,"λ = min(1, {r_u}, {r_l})",6,P["dark"])
T(2.025,1.72,"a_proj = τλ * a_health",6,P["dark"])

# Sub-box 2: Top-k + UV Rescue
rbox(3.65,1.55,2.45,1.35,P["sub_f"],P["m2_e"],0.8)
T(4.875,2.68,"Active Constraint Selection",6.5,P["m2_e"],b=True)
T(4.875,2.40,"score_b = |V_b-V_bound|",6,P["dark"])
T(4.875,2.18,"+ α*Σ|K_bj|",6,P["dark"])
T(4.875,1.94,"Top-k → Active Set",6.5,P["inn_e"],b=True)
T(4.875,1.72,"UV Rescue: reduce charge",6,P["m2_e"])

# Innovation callout inside M2
rbox(1.5,1.18,4.0,0.28,P["inn_f"],P["inn_e"],1.2)
T(3.5,1.32,"★  Key Innovation: O(n²) → O(kn) via Topology-Aware Constraint Selection",
  6.2,"#065F46",b=True)

T(3.4,1.02,"Per-Bus Power-Flow Scale  |  Baseline-Preserving  |  Differentiable",
  5.8,P["m2_e"])

# a_health → M2
arrow(7.0,4.65,3.4,3.40,P["dark"],1.3,"-",-0.35)

# a_safe arrow
arrow(6.4,2.1,7.0,2.1)
T(6.7,2.35,"a_safe",7,P["dark"],b=True)

# ═══════════════════════════════════════
# RIGHT: V2G Environment
# ═══════════════════════════════════════
rbox(7.3,2.2,2.4,3.4, P["env_f"],P["env_e"],1.5)
T(8.5,5.2,"V2G Environment",7.5,P["dark"],b=True)
T(8.5,4.65,"Execute a_safe",6.5,P["grey"])
T(8.5,4.2,"Return: r_t, s_{t+1}",6.5,P["grey"])
T(8.5,3.7,"Measure:",6,P["dark"],b=True)
T(8.5,3.35,"  Battery degradation",6,P["m1_e"],ha="left")
T(8.5,3.05,"  Voltage violation",6,P["m2_e"],ha="left")
T(8.5,2.75,"  User satisfaction",6,P["grey"],ha="left")
T(8.5,2.45,"  System profit",6,P["grey"],ha="left")

# a_safe → Env
arrow(7.0,3.9,7.3,3.9)

# Feedback loop
arrow(9.7,2.2,7.5,7.62,P["grey"],0.8,"dashed",0.55)
T(9.0,6.0,"Feedback",5.5,P["grey"])

# ═══════════════════════════════════════
# SIDE: Decoupling annotation
# ═══════════════════════════════════════
ax.plot([7.15,7.15],[3.7,5.3],color=P["grey"],lw=0.7,ls="--")
T(7.35,4.8,"Decoupled",6,P["grey"],i=True,ha="left")
T(7.35,4.5,"No shared",5.5,P["grey"],ha="left")
T(7.35,4.25,"parameters",5.5,P["grey"],ha="left")
T(7.35,4.0,"No shared",5.5,P["grey"],ha="left")
T(7.35,3.8,"gradients",5.5,P["grey"],ha="left")

# ═══════════════════════════════════════
# BOTTOM: Contribution callout
# ═══════════════════════════════════════
rbox(0.8,0.05,6.2,0.62,P["inn_f"],P["inn_e"],2.0)
T(3.9,0.48,"★  Key Methodological Contribution:",7,"#065F46",b=True,ha="left")
T(3.9,0.30,"Topology-aware active constraint selection  →  O(n²) → O(kn),  CRR = 1 − k/n",
  7,P["dark"],b=True,ha="left")
T(3.9,0.12,"Only top-k most critical buses monitored per step; safety maintained at baseline level",
  6,P["grey"],ha="left")

arrow(3.0,0.87,3.0,0.67,P["inn_e"],1.8,"dashed")

plt.tight_layout(pad=0.3)

def save(fig,name):
    for e in ["svg","pdf"]: fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")

save(fig,"fig_ch3_01_framework")
print("Saved: fig_ch3_01_framework.{svg,pdf,png}")
plt.close()
