"""Check grid sensitivity of fifth-root scaling and plot normalized responses."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
raw = pd.read_csv(folder/"fifth_sweep.csv")
summary = pd.read_csv(folder/"fifth_summary.csv")
fig, axes = plt.subplots(1,3,figsize=(12,4.7),sharey=True)
records = []
colors = ["#146e9a","#119580","#b35a19","#8b4383"]
for ax, (site, city) in zip(axes,[("AK","Anchorage"),("MA","Boston"),("NV","Las Vegas")]):
    for color, tau in zip(colors, (0,3,9,12)):
        rows = raw.query("site==@site and drying_h==@tau")
        table = rows.pivot(index="escape", columns="radius_nm",values="kWh_m2")
        escape = table.index.to_numpy()
        r = table.idxmax(axis=1).to_numpy()
        checked = summary.query("site==@site and drying_h==@tau").sort_values("escape")
        np.testing.assert_array_equal(r,checked.best_nm)
        delta = np.diff(table.columns)[0]
        relative = escape/.5
        # Any common amplitude C must be in all five intervals for r=C*relative^(-1/5).
        low = np.max((r-delta)*relative**.2)
        high = np.min((r+delta)*relative**.2)
        smooth = []
        for values in table.to_numpy():
            j = values.argmax()
            left,mid,right = values[j-1:j+2]
            offset = .5*(left-right)/(left-2*mid+right)
            assert abs(offset)<=.501
            smooth.append(table.columns[j]+offset*delta)
        slope = np.polyfit(np.log(escape),np.log(smooth),1)[0]
        records.append([site,tau,low,high,low<=high,checked.slope.iloc[0],slope])
        ax.plot(relative,r/r[3],color=color,label=f"{tau} h",marker="o",ms=4)
    ax.plot(relative,relative**(-.2),ls="--",color="#202630",label="Fifth-root prediction",lw=2)
    ax.set_xscale("log",base=2)
    ax.set_xticks(relative,["⅛","¼","½","1","2"])
    ax.set_title(city)
    ax.set_xlabel("Scattering loss multiplier")
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.25)
axes[0].set_ylabel("Best radius relative to baseline")
fig.suptitle("Does the best pore radius follow a fifth-root law?",fontsize=16)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=5,loc="lower center",frameon=False)
fig.tight_layout(rect=(0,.095,1,.97))
fig.savefig(folder/"fifth_test.png",dpi=150)
checks=pd.DataFrame(records,columns=["site","drying_h","lower_nm","upper_nm","compatible","grid_slope","quadratic_slope"])
checks.to_csv(folder/"fifth_check.csv",index=False)
print(checks.round(4).to_string(index=False))
