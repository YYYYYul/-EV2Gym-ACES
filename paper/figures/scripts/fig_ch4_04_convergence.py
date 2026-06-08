#!/usr/bin/env python
"""FIG 4-4: Training Convergence Curves — nature-figure style."""
import json, matplotlib as mpl, matplotlib.pyplot as plt, numpy as np

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"font.size":7,
    "axes.spines.right":False,"axes.spines.top":False,
    "axes.linewidth":0.8,"legend.frameon":False,
})
PAL={"blue":"#0F4D92","red":"#B64342","green":"#8BCF8B","grey":"#767676","dark":"#272727","lgt":"#CFCECE"}

with open("d:/V2G_Project/EV2Gym_first_seconding_backup/EV2Gym_first_seconding/paper/_convergence_data.json") as f:
    data = json.load(f)

fig,axes=plt.subplots(1,2,figsize=(7.0,2.8))
ax1,ax2=axes
colors={"B":PAL["blue"],"C":PAL["green"],"D":PAL["red"]}
labels={"B":"M1 Only","C":"M2 Only","D":"Full ACES"}

# ── (a) Degradation over training ──
for name in ["B","C","D"]:
    evals=data[name]
    steps=np.arange(len(evals))*480
    degs=[e["deg"] for e in evals]
    # Rolling mean (window=20) for smoothing
    w=20
    smoothed=np.convolve(degs,np.ones(w)/w,mode="valid")
    s_steps=steps[w-1:]
    ax1.plot(s_steps/1000,smoothed,color=colors[name],linewidth=1.2,label=labels[name],alpha=0.9)
ax1.axhline(y=0.02172,color=PAL["grey"],linestyle="--",linewidth=0.7,alpha=0.5)
ax1.text(400,0.0222,"Baseline cycl (A=0.02172)",fontsize=5.5,color=PAL["grey"])
ax1.set_xlabel("Training Steps (x1000)",fontsize=7,color=PAL["dark"])
ax1.set_ylabel("Degradation (1-ep dev mode)",fontsize=7,color=PAL["dark"])
ax1.set_title("(a) Degradation Trend",fontsize=8,fontweight="bold",color=PAL["dark"],pad=6)
ax1.legend(fontsize=6,loc="upper right")
ax1.set_ylim(0.005,0.035)
ax1.tick_params(colors=PAL["grey"],labelsize=6)
for s in ax1.spines.values():s.set_color(PAL["grey"])

# ── (b) Voltage over training ──
for name in ["B","C","D"]:
    evals=data[name]
    steps=np.arange(len(evals))*480
    volts=[e["volt"] for e in evals]
    w=20
    smoothed=np.convolve(volts,np.ones(w)/w,mode="valid")
    s_steps=steps[w-1:]
    ax2.plot(s_steps/1000,smoothed,color=colors[name],linewidth=1.2,label=labels[name],alpha=0.9)
ax2.set_xlabel("Training Steps (x1000)",fontsize=7,color=PAL["dark"])
ax2.set_ylabel("Voltage Violations (1-ep dev)",fontsize=7,color=PAL["dark"])
ax2.set_title("(b) Voltage Violation Trend",fontsize=8,fontweight="bold",color=PAL["dark"],pad=6)
ax2.legend(fontsize=6,loc="upper right")
ax2.tick_params(colors=PAL["grey"],labelsize=6)
for s in ax2.spines.values():s.set_color(PAL["grey"])

fig.text(0.5,0.01,"Rolling mean (window=20 evals). 1-episode dev-mode evaluations during training. A (train.py) not shown.",
         ha="center",fontsize=5.5,color=PAL["grey"],style="italic")
plt.tight_layout(pad=0.8,rect=[0,0.03,1,1])
def save(fig,name):
    for e in["svg","pdf"]:fig.savefig(f"{name}.{e}",bbox_inches="tight")
    fig.savefig(f"{name}.png",dpi=400,bbox_inches="tight")
save(fig,"fig_ch4_04_convergence")
print("Saved: fig_ch4_04_convergence.{svg,pdf,png}")
plt.close()
