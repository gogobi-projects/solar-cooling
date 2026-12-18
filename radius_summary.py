"""Summarize energy penalties relative to each scenario's best tested radius."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder/"correlation.csv")
index = ["model","drying_h","site"]
yields = data.pivot(index=index, columns="radius_nm", values="kWh_m2")
assert yields.shape == (84,25) and np.isfinite(yields).all().all()
penalties = 100*(yields.max(axis=1).to_numpy()[:,None]-yields)/yields.max(axis=1).to_numpy()[:,None]
np.testing.assert_allclose(penalties, pd.read_csv(folder/"correlation_penalties.csv",index_col=[0,1,2]),atol=1e-10)
worst = penalties.max()
print("Maximum loss (%)", worst.loc[4:10].round(5).to_dict())
for tau in (0,1,6,12):
    risk = penalties.xs(tau,level="drying_h").max()
    print(tau, risk.idxmin(), risk.min())
for label, panel in penalties.groupby(level="model"):
    print(label, panel.max().idxmin(), panel.max().min())
print("Pooled:", worst.idxmin(), worst.min(), penalties[worst.idxmin()].idxmax())
print("Fast drying:",penalties.query("drying_h <= 1").max().idxmin())
fig, axes = plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax, tau in zip(axes,[0,12]):
    for model,label,color in [("independent","Independent pores","#254e80"),
                              ("volume_match","Short correlation","#07836b"),
                              ("long","Long correlation","#b35218")]:
        line = penalties.loc[(model,tau)].max()
        ax.plot(line.index,line.values,color=color,label=label,lw=2)
        ax.scatter(line.idxmin(),line.min(),color=color,s=35,zorder=3)
    ax.set_title("Immediate drying" if tau==0 else "12-hour drying time constant")
    ax.set_xlabel("Median pore radius (nm)")
    ax.set_xticks(range(2,15,2))
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Largest annual energy loss across seven cities (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False)
fig.suptitle("Energy lost relative to each city's best tested radius",fontsize=15)
fig.tight_layout(rect=(0,.09,1,.97))
fig.savefig(folder/"radius_sensitivity.png",dpi=160)
