#!/usr/bin/env python
"""Enhanced Chapter 4 Figures — more than simple bar charts."""
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":0.8,"legend.frameon":False,
})
P={"blue":"#0F4D92","red":"#B64342","green":"#8BCF8B","orange":"#E0972C",
   "grey":"#767676","dark":"#272727","lgt":"#CFCECE","vlg":"#F3F4F6",
   "under":"#3775BA","over":"#E9A6A1","gold":"#D4A853"}

# ============================================================
# FIG 1: Degradation Budget Breakdown (replaces simple bar chart)
# ============================================================
fig1,axes1=plt.subplots(1,3,figsize=(7.0,2.5))
ax_a,ax_b,ax_c=axes1

# (a) A: baseline degradation composition
deg_A_cycl=0.02172; deg_A_cal=0.00807
ax_a.pie([deg_A_cycl,deg_A_cal],labels=["Cycling\n(controllable)","Calendar\n(uncontrollable)"],
         colors=[P["red"],P["grey"]],autopct='%1.1f%%',startangle=90,
         textprops={'fontsize':6},pctdistance=0.6,explode=(0.02,0))
ax_a.set_title("(a) A: Baseline\nDegradation Budget",fontsize=7,fontweight="bold",pad=8)
ax_a.text(0,-1.3,f"Total: {deg_A_cycl+deg_A_cal:.4f}%",ha="center",fontsize=6,color=P["dark"])

# (b) D: Full ACES degradation composition
deg_D_cycl=0.01751; deg_D_cal=0.00750
ax_b.pie([deg_D_cycl,deg_D_cal],labels=["Cycling\n(reduced by M1)","Calendar\n(fixed)"],
         colors=[P["blue"],P["grey"]],autopct='%1.1f%%',startangle=90,
         textprops={'fontsize':6},pctdistance=0.6,explode=(0.05,0))
ax_b.set_title("(b) D: Full ACES\nDegradation Budget",fontsize=7,fontweight="bold",pad=8)
ax_b.text(0,-1.3,f"Total: {deg_D_cycl+deg_D_cal:.4f}%",ha="center",fontsize=6,color=P["dark"])

# (c) Waterfall: where did the improvement come from
improvements=[("Baseline\n(A)",0.02979,"grey"),
              ("Calendar\n(untouched)",-0.00057,"lgt"),
              ("M1: DA-BHF\nblocking",-0.00477,P["blue"]),
              ("M2: UV rescue\nthroughput",-0.00444,P["red"]),
              ("Full ACES\n(D)",0.02501,P["dark"])]
y_pos=range(len(improvements),0,-1)
bars_vals=[improvements[0][1]]
cumulative=improvements[0][1]
for name,val,_ in improvements[1:-1]:
    cumulative+=val
    bars_vals.append(val)
bars_vals.append(improvements[-1][1])

# Draw waterfall
x_pos=np.arange(len(improvements))
colors_wf=[P["grey"],P["lgt"],P["blue"],P["red"],P["dark"]]
bottom_vals=[0.02979,0.02922,0.02445,0.02001,0]
heights=[0.02979,-0.00057,-0.00477,-0.00444,0.02501]
bar_colors=[P["grey"],P["lgt"],P["blue"],P["red"],P["dark"]]
for i,(h,b,c) in enumerate(zip(heights,bottom_vals,bar_colors)):
    if i==0: b=0
    if h>0:
        ax_c.bar(i,h,0.5,bottom=b,color=c,edgecolor="white",lw=0.3)
    else:
        ax_c.bar(i,h,0.5,bottom=b+h,color=c,edgecolor="white",lw=0.3)
    # connecting lines
    if i>0 and i<4:
        prev_top=bottom_vals[i-1]
        ax_c.plot([i-0.5,i-0.2],[prev_top,prev_top],color=P["grey"],lw=0.5,ls="--")
    if i==0:
        ax_c.text(i,0.031,"0.0298",ha="center",fontsize=5.5,color=P["dark"])
    elif i==4:
        ax_c.text(i,0.0265,"0.0250",ha="center",fontsize=5.5,color=P["dark"])
    else:
        ax_c.text(i,bottom_vals[i]+h-0.0015,f"{h:+.4f}",ha="center",fontsize=5.5,color=c,fontweight="bold")

# Improvement arrow
ax_c.annotate("",xy=(4,0.0275),xytext=(0,0.0315),
              arrowprops=dict(arrowstyle="->",color=P["green"],lw=2))
ax_c.text(2,0.032,"Total improvement: -16.0%",ha="center",fontsize=6,color=P["green"],fontweight="bold",style="italic")

ax_c.set_xticks(x_pos)
ax_c.set_xticklabels(["Baseline\n(A)","Calendar\n(untouched)","M1 blocking\n(DA-BHF)","UV rescue\n(throughput)","Full ACES\n(D)"],fontsize=5.5)
ax_c.set_ylabel("Total Degradation (%)",fontsize=7,color=P["dark"])
ax_c.set_title("(c) Waterfall: Sources of\nDegradation Reduction",fontsize=7,fontweight="bold",pad=8)
ax_c.set_ylim(0,0.035)
for s in ax_c.spines.values():s.set_color(P["grey"])
ax_c.tick_params(colors=P["grey"],labelsize=5.5)

plt.tight_layout(pad=0.8)
def save(fig,name):
    for e in["svg","pdf"]:fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")
save(fig1,"fig_enhanced_degradation_budget")
plt.close()
print("FIG 1 saved: degradation_budget")


# ============================================================
# FIG 2: Top-k with Safety Zone + CRR vs Metrics
# ============================================================
fig2,axes2=plt.subplots(1,2,figsize=(7.0,2.8))
ax_t1,ax_t2=axes2

k_vals=[34,25,20,15,10,5]
crr=[0,26.5,41.2,55.9,70.6,85.3]
volt_k=[132,132,133,134,137,140]
cycl_k=[0.01751,0.01805,0.01833,0.01872,0.01901,0.01930]
sat_k=[0.9259,0.9308,0.9331,0.9361,0.9383,0.9408]

# (a) CRR vs Voltage with safety zones
ax_t1.fill_between([0,60],120,145,alpha=0.15,color=P["green"],zorder=0)
ax_t1.text(20,143,"SAFE ZONE\n(constraint sparsity\nvalidated)",fontsize=6,color=P["green"],ha="center",fontweight="bold")
ax_t1.fill_between([60,90],120,145,alpha=0.08,color=P["red"],zorder=0)
ax_t1.text(80,143,"DEGRADED\nZONE",fontsize=6,color=P["red"],ha="center",fontweight="bold")
ax_t1.plot(crr,volt_k,'o-',color=P["red"],markersize=8,lw=2,markerfacecolor="white",markeredgewidth=2,zorder=3)
for c,v,k in zip(crr,volt_k,k_vals):
    ax_t1.annotate(f"k={k}",(c,v),textcoords="offset points",xytext=(0,10),fontsize=6,color=P["dark"],ha="center")
ax_t1.axhline(y=132,color=P["grey"],ls="--",lw=0.8,alpha=0.5)
ax_t1.text(70,133,"Baseline volt (A=132)",fontsize=5.5,color=P["grey"])
# Threshold marker
ax_t1.axvline(x=56,color=P["orange"],ls=":",lw=1,alpha=0.7)
ax_t1.text(57,139,"CRR≈56%\npractical limit",fontsize=5.5,color=P["orange"],fontweight="bold")
ax_t1.set_xlabel("Constraint Reduction Ratio (%)",fontsize=7,color=P["dark"])
ax_t1.set_ylabel("Voltage Violation Count",fontsize=7,color=P["dark"])
ax_t1.set_title("(a) Safety Preservation",fontsize=8,fontweight="bold",pad=6)
ax_t1.set_ylim(125,148)
for s in ax_t1.spines.values():s.set_color(P["grey"]);ax_t1.tick_params(colors=P["grey"],labelsize=6)

# (b) k vs Multi-metric (dual axis)
ax_t2b=ax_t2.twinx()
l1=ax_t2.plot(k_vals,cycl_k,'o-',color=P["blue"],markersize=7,lw=1.5,markerfacecolor="white",markeredgewidth=1.5,label="Cycling Degradation")
l2=ax_t2b.plot(k_vals,sat_k,'s--',color=P["green"],markersize=6,lw=1.2,markerfacecolor="white",markeredgewidth=1.2,label="Satisfaction")
ax_t2.axhline(y=0.02172,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax_t2.text(20,0.0220,"Baseline cycl",fontsize=5.5,color=P["grey"])
ax_t2.invert_xaxis()
ax_t2.set_xlabel("k (active buses)",fontsize=7,color=P["dark"])
ax_t2.set_ylabel("Cycling Degradation",fontsize=7,color=P["blue"])
ax_t2b.set_ylabel("Satisfaction",fontsize=7,color=P["green"])
ax_t2.set_title("(b) Multi-Metric Robustness",fontsize=8,fontweight="bold",pad=6)
lines=l1+l2;labs=[l.get_label()for l in lines]
ax_t2.legend(lines,labs,fontsize=6,loc="lower left")
for s in ax_t2.spines.values():s.set_color(P["grey"]);ax_t2.tick_params(colors=P["grey"],labelsize=6)
ax_t2b.tick_params(colors=P["grey"],labelsize=6)
ax_t2b.spines["right"].set_visible(True);ax_t2b.spines["right"].set_color(P["green"])

plt.tight_layout(pad=0.8)
save(fig2,"fig_enhanced_topk")
plt.close()
print("FIG 2 saved: topk")

# ============================================================
# FIG 3: Ablation — paired comparison with mechanism annotation
# ============================================================
fig3,axes3=plt.subplots(1,2,figsize=(7.0,2.8))
ax_m1,ax_m2=axes3

# (a) Degradation mechanism: before/after DA-BHF
configs=["A\n(No M1)","B\n(M1 Only)","D\n(M1+M2)"]
cycl_vals=[0.02172,0.02106,0.01751]
volt_vals=[132,141,132]
colors_both=[P["grey"],P["blue"],P["red"]]

x3=np.arange(3);w3=0.35
bars_cycl=ax_m1.bar(x3-w3/2,cycl_vals,w3,color=colors_both,edgecolor="white",lw=0.8,label="Cycling Degradation")
ax_m1_b=ax_m1.twinx()
bars_volt=ax_m1_b.bar(x3+w3/2,volt_vals,w3,color=[P["lgt"],P["lgt"],P["lgt"]],edgecolor=colors_both,lw=1.2,alpha=0.3,label="Voltage")

# Annotate with values
for i,(c,v) in enumerate(zip(cycl_vals,volt_vals)):
    ax_m1.text(i-w3/2,c+0.0006,f"{c:.4f}",ha="center",fontsize=6,color=P["dark"])
    ax_m1_b.text(i+w3/2,v+2,f"{v}",ha="center",fontsize=6,color=P["red"] if i==1 else P["grey"])
# Mechanism annotation arrows
ax_m1.annotate("M1 blocks\n31% discharges",xy=(1,0.02106),xytext=(0.5,0.024),
              arrowprops=dict(arrowstyle="->",color=P["blue"],lw=1.2),fontsize=5.5,color=P["blue"],ha="center")
ax_m1.annotate("M1 blocks\n35% + UV rescue",xy=(2,0.01751),xytext=(2.5,0.020),
              arrowprops=dict(arrowstyle="->",color=P["red"],lw=1.2),fontsize=5.5,color=P["red"],ha="center")
ax_m1.set_xticks(x3);ax_m1.set_xticklabels(configs,fontsize=6)
ax_m1.set_ylabel("Cycling Degradation",fontsize=7,color=P["dark"])
ax_m1_b.set_ylabel("Voltage Violations",fontsize=7,color=P["red"])
ax_m1.set_title("(a) Degradation + Voltage Trade-off",fontsize=8,fontweight="bold",pad=6)
for s in ax_m1.spines.values():s.set_color(P["grey"]);ax_m1.tick_params(colors=P["grey"],labelsize=6)
ax_m1_b.spines["right"].set_visible(True);ax_m1_b.spines["right"].set_color(P["red"])
ax_m1_b.tick_params(colors=P["grey"],labelsize=6)

# (b) Reward-Penalty vs Explicit Gating
rp_labels=["Reward\nPenalty","DA-BHF\n(Explicit Gate)"]
rp_cycl=[0.02151,0.02106]
rp_volt=[126,141]
rp_sat=[0.947,0.962]
x_rp=np.arange(2)
w_rp=0.25
ax_m2.bar(x_rp-w_rp,rp_cycl,w_rp*2,color=[P["orange"],P["blue"]],edgecolor="white",lw=0.8)
for i,v in enumerate(rp_cycl):
    ax_m2.text(i,v+0.0005,f"cycl={v:.4f}",ha="center",fontsize=6,color=P["dark"])
    ax_m2.text(i,v+0.0015,f"volt={rp_volt[i]}",ha="center",fontsize=5.5,color=P["red"] if i==1 else P["grey"])
    ax_m2.text(i,v+0.0025,f"sat={rp_sat[i]}",ha="center",fontsize=5.5,color=P["dark"])
ax_m2.axhline(y=0.02172,color=P["grey"],ls="--",lw=0.7,alpha=0.5)
ax_m2.text(1.3,0.0219,"Baseline",fontsize=5.5,color=P["grey"])
ax_m2.set_xticks(x_rp);ax_m2.set_xticklabels(rp_labels,fontsize=6)
ax_m2.set_ylabel("Cycling Degradation",fontsize=7,color=P["dark"])
ax_m2.set_title("(b) Reward Penalty vs Explicit Gate",fontsize=8,fontweight="bold",pad=6)
# Annotation: RP is ineffective
ax_m2.annotate("Ineffective\n(penalty drowned\nby profit signal)",xy=(0,0.02151),xytext=(-0.4,0.024),
              arrowprops=dict(arrowstyle="->",color=P["orange"],lw=1.2),fontsize=5.5,color=P["orange"],ha="center")
ax_m2.annotate("Interpretable\n+ configurable",xy=(1,0.02106),xytext=(1.4,0.024),
              arrowprops=dict(arrowstyle="->",color=P["blue"],lw=1.2),fontsize=5.5,color=P["blue"],ha="center")
ax_m2.set_ylim(0.018,0.027)
for s in ax_m2.spines.values():s.set_color(P["grey"]);ax_m2.tick_params(colors=P["grey"],labelsize=6)

plt.tight_layout(pad=0.8)
save(fig3,"fig_enhanced_ablation")
plt.close()
print("FIG 3 saved: ablation")

print("\nAll enhanced figures saved: paper/figures/output/fig_enhanced_*")
