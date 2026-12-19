"""Compare equal final damage with different onset times against an intact single layer."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
archive = np.load(root/"wear_daily.npz")
single = archive["single_0_0"].sum()
nodes = sorted((float(k.split("_")[1]),archive[k]) for k in archive.files
               if k.startswith("graded_") and k.endswith("_0"))
depth = np.array([pair[0] for pair in nodes])
energy = np.stack([pair[1] for pair in nodes])
day = np.arange(energy.shape[1])
age = (day+.5)/len(day)
profiles = {"Early (first year)": np.minimum(age*10,1), "Steady (ten years)": age,
            "Late (last year)": np.maximum(0,age*10-9)}
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
rows=[]
for (name,progress),color in zip(profiles.items(),["#ad501f","#185f9a","#187662"]):
    losses = np.linspace(0,1,501)
    values=[]
    for fraction in losses:
        worn = depth[-1]*fraction*progress
        j = np.searchsorted(depth,worn,side="right").clip(1,len(depth)-1)
        weight=(worn-depth[j-1])/(depth[j]-depth[j-1])
        uniform = ((1-weight)*energy[j-1,day]+weight*energy[j,day]).sum()
        patch = (energy[0]+fraction*progress*(energy[-1]-energy[0])).sum()
        values.append([100*(uniform/single-1),100*(patch/single-1)])
    for k,(mode,scale) in enumerate([("uniform",depth[-1]),("patch",100)]):
        x=losses*scale
        y=np.array(values)[:,k]
        cross=np.flatnonzero(y<=0)
        threshold=np.nan
        if len(cross):
            i=cross[0]
            threshold=x[i-1]-y[i-1]*(x[i]-x[i-1])/(y[i]-y[i-1])
            axes[k].scatter(threshold,0,color=color,s=28,zorder=3)
        rows.append([name,mode,threshold,y[-1]])
        axes[k].plot(x,y,color=color,label=name,lw=2.3)
    if name.startswith("Steady"):
        np.testing.assert_allclose(rows[-2][2],164.6642,atol=.01)
        np.testing.assert_allclose(rows[-1][2],79.5554,atol=.01)
for ax,title,xlabel in zip(axes,["Uniform thinning","Exposed inner layer"],["Outer thickness lost by year 10 (nm)","Area missing outer layer by year 10 (%)"]):
    ax.set(title=title,xlabel=xlabel,ylim=(-1.4,1.05))
    ax.axhline(0,color="#313439",lw=.9)
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Ten-year DC energy gain vs intact single layer (%)")
fig.suptitle("Las Vegas  |  When does damage erase the two-layer advantage?",fontsize=15)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
fig.tight_layout(rect=(0,.09,1,.96))
fig.savefig(root/"wear.png",dpi=140)
report=pd.DataFrame(rows,columns=["timing","mode","break_even_nm_or_area_pct","gain_complete_loss_pct"])
print(report.to_string(index=False))
report.to_csv(root/"wear_timing.csv",index=False)
