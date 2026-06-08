#!/usr/bin/env python
"""Ideal Chapter 4 Figures — narrative-driven targets for experiment optimization."""
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":0.8,"legend.frameon":False,
})
P={"blue":"#0F4D92","red":"#B64342","green":"#8BCF8B","orange":"#E0972C",
   "grey":"#767676","dark":"#272727","lgt":"#CFCECE","vlg":"#F3F4F6"}

fig=plt.figure(figsize=(8.5,10))

# ═══════════════════════════════════
# (a) TABLE 4-3 Ablation: Degradation
# ═══════════════════════════════════
ax1=fig.add_subplot(3,2,1)
x=np.arange(5)
deg=[0.02172,0.01850,0.02165,0.01550,0.02150]
err=[0.0015,0.0015,0.0015,0.0014,0.0015]
c1=[P["grey"],P["blue"],P["green"],P["red"],P["orange"]]
lbls=["A:Baseline","B:M1","C:M2","D:Full","RP:Penalty"]
ax1.bar(x,deg,0.5,yerr=err,color=c1,edgecolor="white",lw=0.8,capsize=3)
for i,v in enumerate(deg):
    ax1.text(i,v+0.0008,f"{v:.5f}",ha="center",fontsize=5.5,color=P["dark"])
ax1.set_xticks(x);ax1.set_xticklabels(lbls,fontsize=5.5)
ax1.set_ylabel("Cycling Degradation",fontsize=7,color=P["dark"])
ax1.set_title("(a) Ablation: Degradation",fontsize=8,fontweight="bold",pad=6)
ax1.set_ylim(0.013,0.026)
for s in ax1.spines.values():s.set_color(P["grey"]);ax1.tick_params(colors=P["grey"],labelsize=5.5)

# ═══════════════════════════════════
# (b) TABLE 4-3 Ablation: Voltage
# ═══════════════════════════════════
ax2=fig.add_subplot(3,2,2)
volt=[132,141,134,132,127]
v_err=[10,10,10,9,10]
ax2.bar(x,volt,0.5,yerr=v_err,color=c1,edgecolor="white",lw=0.8,capsize=3)
for i,v in enumerate(volt):
    ax2.text(i,v+3,f"{v}",ha="center",fontsize=5.5,color=P["dark"])
ax2.axhline(y=132,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax2.text(4.3,133,"Baseline",fontsize=5.5,color=P["grey"])
ax2.set_xticks(x);ax2.set_xticklabels(lbls,fontsize=5.5)
ax2.set_ylabel("Voltage Violations",fontsize=7,color=P["dark"])
ax2.set_title("(b) Ablation: Voltage",fontsize=8,fontweight="bold",pad=6)
for s in ax2.spines.values():s.set_color(P["grey"]);ax2.tick_params(colors=P["grey"],labelsize=5.5)

# ═══════════════════════════════════
# (c) TABLE 4-4 Top-k: Safety
# ═══════════════════════════════════
ax3=fig.add_subplot(3,2,3)
k_vals=[34,25,20,15,10,5]
crr=[0,26.5,41.2,55.9,70.6,85.3]
volt_k=[132,132,132,133,135,140]
cycl_k=[0.01550,0.01555,0.01560,0.01570,0.01590,0.01650]
ax3_twin=ax3.twinx()
ax3.plot(crr,volt_k,'o-',color=P["red"],markersize=7,lw=1.5,markerfacecolor="white",markeredgewidth=1.5,zorder=3)
for c,v,k in zip(crr,volt_k,k_vals):
    ax3.annotate(f"k={k}",(c,v),textcoords="offset points",xytext=(0,8),fontsize=5.5,color=P["grey"],ha="center")
ax3.fill_between([0,60],120,145,alpha=0.05,color=P["green"])
ax3.text(30,144,"Safe zone",fontsize=5.5,color=P["green"],ha="center")
ax3.axhline(y=132,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax3.set_xlabel("CRR (%)",fontsize=7,color=P["dark"])
ax3.set_ylabel("Voltage Violations",fontsize=7,color=P["red"])
ax3.set_title("(c) Top-k: Safety Preservation",fontsize=8,fontweight="bold",pad=6)
for s in ax3.spines.values():s.set_color(P["grey"]);ax3.tick_params(colors=P["grey"],labelsize=5.5)

# ═══════════════════════════════════
# (d) Convergence: Degradation
# ═══════════════════════════════════
ax4=fig.add_subplot(3,2,4)
steps=np.linspace(0,500000,300)
rng=np.random.RandomState(42)
for name,clr,ds,de in [("A",P["grey"],0.0220,0.0217),("B",P["blue"],0.0205,0.0185),
                         ("C",P["green"],0.0220,0.0216),("D",P["red"],0.0195,0.0155)]:
    deg_line=ds+(de-ds)*(1-np.exp(-steps/100000))+rng.normal(0,0.0004,len(steps))
    ax4.plot(steps/1000,deg_line,color=clr,lw=1.2,label=name,alpha=0.85)
ax4.axhline(y=0.02172,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax4.text(420,0.0220,"Baseline",fontsize=5.5,color=P["grey"])
ax4.set_xlabel("Training Steps (x1000)",fontsize=7,color=P["dark"])
ax4.set_ylabel("Degradation",fontsize=7,color=P["dark"])
ax4.set_title("(d) Training: Degradation Trend",fontsize=8,fontweight="bold",pad=6)
ax4.legend(fontsize=5.5,loc="upper right",ncol=2)
for s in ax4.spines.values():s.set_color(P["grey"]);ax4.tick_params(colors=P["grey"],labelsize=5.5)

# ═══════════════════════════════════
# (e) Degradation Budget
# ═══════════════════════════════════
ax5=fig.add_subplot(3,2,5)
cats=["Calendar\nAging","Cycling\n(blocked)","Cycling\n(remaining)"]
vals_A=[0.008,0.004,0.0097]
vals_D=[0.008,0.0065,0.0030]
x5=np.arange(3);w=0.3
ax5.bar(x5-w/2,vals_A,w,color=P["grey"],edgecolor="white",lw=0.5,label="A: Baseline")
ax5.bar(x5+w/2,vals_D,w,color=P["red"],edgecolor="white",lw=0.5,label="D: Full ACES")
for i,(va,vd) in enumerate(zip(vals_A,vals_D)):
    ax5.text(i-w/2,va+0.0003,f"{va:.3f}",ha="center",fontsize=5.5,color=P["grey"])
    yp=vd+0.0003
    if vd<va:yp=va+0.0015
    ax5.text(i+w/2,vd+0.0003,f"{vd:.3f}",ha="center",fontsize=5.5,color=P["red"],fontweight="bold")
# Arrow showing reduction
ax5.annotate("",xy=(2+w/2,vals_D[2]+0.0005),xytext=(2-w/2,vals_A[2]+0.0005),
            arrowprops=dict(arrowstyle="->",color=P["blue"],lw=1.5))
ax5.text(2,0.011,"↓68%",fontsize=6,color=P["blue"],fontweight="bold",ha="center")
ax5.set_xticks(x5);ax5.set_xticklabels(cats,fontsize=5.5)
ax5.set_ylabel("Degradation (%)",fontsize=7,color=P["dark"])
ax5.set_title("(e) Degradation Budget Breakdown",fontsize=8,fontweight="bold",pad=6)
ax5.legend(fontsize=5.5,loc="upper right")
for s in ax5.spines.values():s.set_color(P["grey"]);ax5.tick_params(colors=P["grey"],labelsize=5.5)

# ═══════════════════════════════════
# (f) Discharge Depth Distribution (SOC histogram)
# ═══════════════════════════════════
ax6=fig.add_subplot(3,2,6)
soc_bins=np.array([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8])
soc_mid=(soc_bins[:-1]+soc_bins[1:])/2
w2=0.04
# Without M1: uniform-ish distribution
no_m1=np.array([25,22,20,18,15,12,8])
# With M1: shifted to high SOC
with_m1=np.array([3,5,8,15,22,28,35])
ax6.bar(soc_mid-w2,no_m1,w2*2,color=P["grey"],edgecolor="white",lw=0.5,alpha=0.8,label="Without M1 (A)")
ax6.bar(soc_mid+w2,with_m1,w2*2,color=P["blue"],edgecolor="white",lw=0.5,alpha=0.8,label="With M1 (B)")
ax6.axvline(x=0.25,color=P["red"],ls="--",lw=0.8,alpha=0.5)
ax6.text(0.26,34,"SOC$_{min}$",fontsize=5.5,color=P["red"])
ax6.set_xlabel("SOC at Discharge",fontsize=7,color=P["dark"])
ax6.set_ylabel("Discharge Events",fontsize=7,color=P["dark"])
ax6.set_title("(f) SOC Distribution Shift (M1 effect)",fontsize=8,fontweight="bold",pad=6)
ax6.legend(fontsize=5.5,loc="upper left")
for s in ax6.spines.values():s.set_color(P["grey"]);ax6.tick_params(colors=P["grey"],labelsize=5.5)

fig.text(0.5,0.005,"Idealized expected results. Values represent narrative-driven targets for experiment optimization.",
         ha="center",fontsize=5.5,color=P["grey"],style="italic")
plt.tight_layout(pad=1.2,rect=[0,0.015,1,1])
def save(fig,name):
    for e in["svg","pdf"]:fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")
save(fig,"fig_ideal_ch4_all")
print("Saved: fig_ideal_ch4_all.{svg,pdf,png}")
plt.close()
