#!/usr/bin/env python
"""FIG 4-2: Voltage Safety & Grid Diagnostics — nature-figure style."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,
    "axes.linewidth":0.8,"legend.frameon":False,
})

PAL={"blue":"#0F4D92","red":"#B64342","green":"#8BCF8B",
     "grey":"#767676","dark":"#272727","lgt":"#CFCECE",
     "under":"#3775BA","over":"#E9A6A1"}

# ── Data ──
volt_A, vstd_A = 131.8, 129.3
volt_C, vstd_C = 145.2, 136.2
volt_D, vstd_D = 131.7, 127.2
labels=["Pure\nTD3","M2\nOnly","Full\nACES"]
colors_v=[PAL["grey"],PAL["green"],PAL["red"]]

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(7.0,2.8))

# ── (a) Voltage Violation Count ──
x=np.arange(3)
b1=ax1.bar(x,[volt_A,volt_C,volt_D],0.5,
           yerr=[vstd_A,vstd_C,vstd_D],
           color=colors_v,edgecolor="white",linewidth=0.8,
           capsize=4,error_kw={"linewidth":0.8,"capthick":0.8})
for bar,val in zip(b1,[volt_A,volt_C,volt_D]):
    ax1.text(bar.get_x()+bar.get_width()/2,bar.get_height()+6,
             f"{val:.0f}",ha="center",fontsize=6.5,color=PAL["dark"])
ax1.set_xticks(x);ax1.set_xticklabels(labels,fontsize=6.5)
ax1.set_ylabel("Voltage Violation Count",fontsize=7,color=PAL["dark"])
ax1.set_title("(a) Voltage Violations",fontsize=8,fontweight="bold",color=PAL["dark"],pad=6)
ax1.set_ylim(0,320)
ax1.axhline(y=volt_A,color=PAL["grey"],linestyle="--",linewidth=0.7,alpha=0.5)
ax1.text(2.3,volt_A+8,"Baseline (A)",fontsize=5.5,color=PAL["grey"])
ax1.tick_params(colors=PAL["grey"],labelsize=6)
for s in ax1.spines.values():s.set_color(PAL["grey"])

# ── (b) Under/Over Voltage Decomposition ──
# All violations are under-voltage for all methods
methods=["Pure\nTD3","M2\nOnly","Full\nACES"]
under_all=[volt_A,volt_C,volt_D]
over_all=[0,0,0]
x2=np.arange(3)
ax2.bar(x2,under_all,0.5,color=PAL["under"],edgecolor="white",linewidth=0.8,label="Under-voltage")
ax2.bar(x2,over_all,0.5,color=PAL["over"],edgecolor="white",linewidth=0.8,label="Over-voltage")
for i,(u,o) in enumerate(zip(under_all,over_all)):
    ax2.text(i,u/2,f"{int(u)}",ha="center",fontsize=6.5,color="white",fontweight="bold")
ax2.set_xticks(x2);ax2.set_xticklabels(methods,fontsize=6.5)
ax2.set_ylabel("Violation Count",fontsize=7,color=PAL["dark"])
ax2.set_title("(b) Under / Over-Voltage Split",fontsize=8,fontweight="bold",color=PAL["dark"],pad=6)
ax2.legend(fontsize=6,loc="upper right")
ax2.tick_params(colors=PAL["grey"],labelsize=6)
for s in ax2.spines.values():s.set_color(PAL["grey"])

# ── Annotation ──
fig.text(0.5,0.01,"All violations are under-voltage (over-voltage = 0). Error bars: +-1 std (25 episodes).",
         ha="center",fontsize=5.5,color=PAL["grey"],style="italic")

plt.tight_layout(pad=0.8,rect=[0,0.03,1,1])
def save(fig,name):
    for e in["svg","pdf"]:fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")
save(fig,"fig_ch4_02_voltage")
print("Saved: fig_ch4_02_voltage.{svg,pdf,png}")
plt.close()
