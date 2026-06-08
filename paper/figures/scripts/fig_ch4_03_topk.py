#!/usr/bin/env python
"""FIG 4-3: Constraint Reduction Safety-Efficiency Trade-off."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,
    "axes.linewidth":0.8,"legend.frameon":False,
})
PAL={"blue":"#0F4D92","red":"#B64342","green":"#2E9E44","grey":"#767676",
     "dark":"#272727","lgt":"#CFCECE","glt":"#DDF3DE"}

# ── Top-k data ──
k_vals = [34,25,20,15,10,5]
crr = [0,26.5,41.2,55.9,70.6,85.3]
volt = [132,132,133,134,137,138]
cycl = [0.01751,0.01805,0.01833,0.01872,0.01901,0.01930]
sat = [0.9259,0.9308,0.9331,0.9361,0.9383,0.9408]
profit = [-2422,-2460,-2482,-2506,-2524,-2542]

fig,axes=plt.subplots(1,2,figsize=(7.0,2.8))
ax1,ax2=axes

# ── (a) CRR vs Voltage Violations ──
ax1.plot(crr,volt,'o-',color=PAL["red"],markersize=7,linewidth=1.5,markerfacecolor="white",markeredgewidth=1.5,zorder=3)
for i,(c,v) in enumerate(zip(crr,volt)):
    offset=3 if i<3 else -8
    ax1.annotate(f"k={k_vals[i]}",(c,v),textcoords="offset points",xytext=(0,offset),
                fontsize=5.5,color=PAL["grey"],ha="center")
ax1.axhline(y=132,color=PAL["grey"],linestyle="--",linewidth=0.7,alpha=0.5)
ax1.text(70,133,"Baseline volt (A=132)",fontsize=5.5,color=PAL["grey"])
ax1.fill_between(crr,120,140,alpha=0.06,color=PAL["green"])
ax1.text(40,139,"Safe zone",fontsize=5.5,color=PAL["green"],ha="center")
ax1.set_xlabel("CRR (%)",fontsize=7,color=PAL["dark"])
ax1.set_ylabel("Voltage Violation Count",fontsize=7,color=PAL["dark"])
ax1.set_title("(a) Safety Preservation",fontsize=8,fontweight="bold",color=PAL["dark"],pad=6)
ax1.set_ylim(120,150)
ax1.tick_params(colors=PAL["grey"],labelsize=6)
for s in ax1.spines.values():s.set_color(PAL["grey"])

# ── (b) k vs Cyclic Degradation ──
ax2.plot(k_vals,cycl,'o-',color=PAL["blue"],markersize=7,linewidth=1.5,markerfacecolor="white",markeredgewidth=1.5,zorder=3)
for k,c in zip(k_vals,cycl):
    ax2.annotate(f"{c:.4f}",(k,c),textcoords="offset points",xytext=(0,-12),
                fontsize=5.5,color=PAL["grey"],ha="center")
ax2.axhline(y=0.02172,color=PAL["grey"],linestyle="--",linewidth=0.7,alpha=0.5)
ax2.text(20,0.0219,"Baseline cycl (A=0.02172)",fontsize=5.5,color=PAL["grey"])
ax2.set_xlabel("k (active buses)",fontsize=7,color=PAL["dark"])
ax2.set_ylabel("Cycling Degradation",fontsize=7,color=PAL["dark"])
ax2.set_title("(b) Degradation Robustness",fontsize=8,fontweight="bold",color=PAL["dark"],pad=6)
ax2.invert_xaxis()
ax2.set_ylim(0.0165,0.0230)
ax2.tick_params(colors=PAL["grey"],labelsize=6)
for s in ax2.spines.values():s.set_color(PAL["grey"])

# ── Annotation ──
fig.text(0.5,0.01,"Top-k sweep on Full ACES (D+UV 0.5). All 25 episodes. k=34 = full constraint checking.",
         ha="center",fontsize=5.5,color=PAL["grey"],style="italic")
plt.tight_layout(pad=0.8,rect=[0,0.03,1,1])
def save(fig,name):
    for e in["svg","pdf"]:fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")
save(fig,"fig_ch4_03_topk")
print("Saved: fig_ch4_03_topk.{svg,pdf,png}")
plt.close()
