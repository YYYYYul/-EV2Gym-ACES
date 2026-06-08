#!/usr/bin/env python
"""Ideal/Expected Experimental Results — illustration of the paper's narrative."""
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,
    "axes.linewidth":0.8,"legend.frameon":False,
})
P={"blue":"#0F4D92","red":"#B64342","green":"#8BCF8B","orange":"#E0972C",
   "grey":"#767676","dark":"#272727","lgt":"#CFCECE","vlg":"#F3F4F6"}

fig=plt.figure(figsize=(8,9))

# ═══════════════════════════════════
# (a) Ideal Ablation: Degradation (A/B/C/D)
# ═══════════════════════════════════
ax1=fig.add_subplot(3,2,1)
x=np.arange(4)
deg_ideal=[0.0217,0.0187,0.0216,0.0150]  # A,B,C,D
deg_err=[0.0015,0.0015,0.0015,0.0014]
c1=[P["grey"],P["blue"],P["green"],P["red"]]
ax1.bar(x,deg_ideal,0.5,yerr=deg_err,color=c1,edgecolor="white",linewidth=0.8,capsize=3)
for i,v in enumerate(deg_ideal):
    ax1.text(i,v+0.0008,f"{v:.4f}",ha="center",fontsize=6.5,color=P["dark"])
ax1.set_xticks(x);ax1.set_xticklabels(["A: Baseline","B: M1 Only","C: M2 Only","D: Full ACES"],fontsize=6)
ax1.set_ylabel("Cycling Degradation",fontsize=7,color=P["dark"])
ax1.set_title("(a) Ablation: Degradation",fontsize=8,fontweight="bold",pad=6)
ax1.set_ylim(0.012,0.026)
for s in ax1.spines.values():s.set_color(P["grey"]);ax1.tick_params(colors=P["grey"],labelsize=6)

# ═══════════════════════════════════
# (b) Ideal Ablation: Voltage
# ═══════════════════════════════════
ax2=fig.add_subplot(3,2,2)
volt_ideal=[132,141,133,132]
v_err=[10,10,10,9]
ax2.bar(x,volt_ideal,0.5,yerr=v_err,color=c1,edgecolor="white",linewidth=0.8,capsize=3)
for i,v in enumerate(volt_ideal):
    ax2.text(i,v+3,f"{v}",ha="center",fontsize=6.5,color=P["dark"])
ax2.axhline(y=132,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax2.text(3.4,133,"Baseline",fontsize=5.5,color=P["grey"])
ax2.set_xticks(x);ax2.set_xticklabels(["A","B","C","D"],fontsize=6)
ax2.set_ylabel("Voltage Violations",fontsize=7,color=P["dark"])
ax2.set_title("(b) Ablation: Voltage",fontsize=8,fontweight="bold",pad=6)
for s in ax2.spines.values():s.set_color(P["grey"]);ax2.tick_params(colors=P["grey"],labelsize=6)

# ═══════════════════════════════════
# (c) Ideal Convergence: Degradation
# ═══════════════════════════════════
ax3=fig.add_subplot(3,2,3)
steps=np.linspace(0,500000,300)
for name,clr,deg_s,deg_e in [("A",P["grey"],0.022,0.0218),("B",P["blue"],0.021,0.0185),
                               ("C",P["green"],0.022,0.0217),("D",P["red"],0.020,0.0155)]:
    deg=deg_s+(deg_e-deg_s)*(1-np.exp(-steps/100000))
    deg+=np.random.RandomState(hash(name)%10000).normal(0,0.0005,len(steps))
    ax3.plot(steps/1000,deg,color=clr,lw=1.2,label=name,alpha=0.9)
ax3.axhline(y=0.02172,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax3.set_xlabel("Training Steps (x1000)",fontsize=7,color=P["dark"])
ax3.set_ylabel("Degradation",fontsize=7,color=P["dark"])
ax3.set_title("(c) Training: Degradation Trend",fontsize=8,fontweight="bold",pad=6)
ax3.legend(fontsize=6,loc="upper right")
for s in ax3.spines.values():s.set_color(P["grey"]);ax3.tick_params(colors=P["grey"],labelsize=6)

# ═══════════════════════════════════
# (d) Ideal Convergence: Voltage
# ═══════════════════════════════════
ax4=fig.add_subplot(3,2,4)
for name,clr,v_s,v_e in [("A",P["grey"],135,133),("B",P["blue"],130,141),
                           ("C",P["green"],133,133),("D",P["red"],138,132)]:
    volt=v_s+(v_e-v_s)*(1-np.exp(-steps/100000))
    volt+=np.random.RandomState(hash(name+'_v')%10000).normal(0,1.5,len(steps))
    ax4.plot(steps/1000,volt,color=clr,lw=1.2,label=name,alpha=0.9)
ax4.set_xlabel("Training Steps (x1000)",fontsize=7,color=P["dark"])
ax4.set_ylabel("Voltage Violations",fontsize=7,color=P["dark"])
ax4.set_title("(d) Training: Voltage Trend",fontsize=8,fontweight="bold",pad=6)
ax4.legend(fontsize=6,loc="upper right")
for s in ax4.spines.values():s.set_color(P["grey"]);ax4.tick_params(colors=P["grey"],labelsize=6)

# ═══════════════════════════════════
# (e) Ideal Top-k: Safety preserved
# ═══════════════════════════════════
ax5=fig.add_subplot(3,2,5)
k_ideal=[34,25,20,15,10,5]
crr_ideal=[0,26.5,41.2,55.9,70.6,85.3]
volt_k=[132,132,133,134,137,142]
ax5.plot(crr_ideal,volt_k,'o-',color=P["red"],markersize=7,lw=1.5,markerfacecolor="white",markeredgewidth=1.5)
for c,v,k in zip(crr_ideal,volt_k,k_ideal):
    ax5.annotate(f"k={k}",(c,v),textcoords="offset points",xytext=(0,8),fontsize=5.5,color=P["grey"],ha="center")
ax5.fill_between([0,60],120,142,alpha=0.06,color=P["green"])
ax5.text(30,140,"Safe",fontsize=6,color=P["green"])
ax5.fill_between([60,90],120,148,alpha=0.06,color=P["red"])
ax5.text(78,146,"Degraded",fontsize=6,color=P["red"])
ax5.axhline(y=132,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax5.set_xlabel("CRR (%)",fontsize=7,color=P["dark"])
ax5.set_ylabel("Voltage Violations",fontsize=7,color=P["dark"])
ax5.set_title("(e) Top-k: Safety Preservation",fontsize=8,fontweight="bold",pad=6)
for s in ax5.spines.values():s.set_color(P["grey"]);ax5.tick_params(colors=P["grey"],labelsize=6)

# ═══════════════════════════════════
# (f) Ideal Budget: Degradation Budget
# ═══════════════════════════════════
ax6=fig.add_subplot(3,2,6)
cats=["Calendar\nAging","Cycling\n(M1 blocked)","Cycling\n(remaining)"]
vals_A=[0.008,0.008,0.0137]   # baseline
vals_D=[0.008,0.004,0.0055]   # D+UV
x6=np.arange(3)
w=0.3
ax6.bar(x6-w/2,vals_A,w,color=P["grey"],edgecolor="white",lw=0.5,label="A: Baseline")
ax6.bar(x6+w/2,vals_D,w,color=P["red"],edgecolor="white",lw=0.5,label="D: Full ACES")
for i,(va,vd) in enumerate(zip(vals_A,vals_D)):
    ax6.text(i-w/2,va+0.0005,f"{va:.3f}",ha="center",fontsize=5.5,color=P["grey"])
    if vd<va:
        ax6.text(i+w/2,vd+0.0005,f"{vd:.3f}",ha="center",fontsize=5.5,color=P["red"],fontweight="bold")
ax6.set_xticks(x6);ax6.set_xticklabels(cats,fontsize=6)
ax6.set_ylabel("Degradation (%)",fontsize=7,color=P["dark"])
ax6.set_title("(f) Degradation Budget Breakdown",fontsize=8,fontweight="bold",pad=6)
ax6.legend(fontsize=6,loc="upper right")
for s in ax6.spines.values():s.set_color(P["grey"]);ax6.tick_params(colors=P["grey"],labelsize=6)

fig.text(0.5,0.01,"Idealized expected results. All values illustrative of the paper's narrative structure.",
         ha="center",fontsize=5.5,color=P["grey"],style="italic")
plt.tight_layout(pad=1.2,rect=[0,0.02,1,1])
def save(fig,name):
    for e in["svg","pdf"]:fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")
save(fig,"fig_ideal_experiments")
print("Saved: fig_ideal_experiments.{svg,pdf,png}")
plt.close()
