"""Run after compensation.py. Daily interpolation with a spacing check."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = np.load(root/"compensation_daily.npz")
names = ["clean","shift","optimized"]
days = np.arange(3653)
age = (days+.5)/len(days)
paths = {"linear":age,"early":np.minimum(10*age,1),"late":np.maximum(10*age-9,0),
         "constant":np.ones_like(age)}
rows = []
for name in names:
    source = "clean" if name=="shift" else name
    offset = 30 if name=="shift" else 0
    grid = np.arange(0,61,5)
    values = np.stack([data[f"{source}_{d-offset}"] for d in grid])
    assert values.shape==(13,3653) and np.isfinite(values).all()
    for stride in (1,2):
        fit = PchipInterpolator(grid[::stride],values[::stride],extrapolate=False)
        for key,path in paths.items():
            for end in range(61):
                x = path*end
                idx = np.minimum((x//(5*stride)).astype(int),len(fit.x)-2)
                t = x-fit.x[idx]
                a,b,c,d = fit.c[:,idx,days]
                total = (((a*t+b)*t+c)*t+d).sum()
                if key=="constant":
                    assert np.isclose(total,fit(end).sum())
                rows.append([key,end,5*stride,name,total])
df = pd.DataFrame(rows,columns=["path","loss_nm","step_nm","design","dc"])
out = df.pivot(index=["path","loss_nm","step_nm"],columns="design",values="dc")
for n in names[1:]:
    out[n+"_pct"] = 100*(out[n]/out.clean-1)
out["extra_pct"] = 100*(out.optimized/out["shift"]-1)
out.to_csv(root/"compensation.csv")
fine = out.xs(5,level=2)
print("Maximum spacing discrepancy", (fine-out.xs(10,level=2)).abs().max())
print(fine.loc[(slice(None),[0,20,30,40,60]),:].to_string())
for k in paths:
    f = fine.loc[k]
    print(k, f[names].idxmax().to_dict(),f[names].max().to_dict(),
          "first positive nm",f.index[f.optimized_pct>0].min())
fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
for n,label,color in zip(names,["Clean design","Extra 30 nm","Wear optimized"],["#253959","#c56821","#008477"]):
    axes[0].plot(fine.loc["constant",n],label=label,color=color,lw=2)
for k,label,color in zip(["early","linear","late"],["First year","Across ten years","Last year"],["#008477","#253959","#c56821"]):
    axes[1].plot(fine.loc[k,"optimized_pct"],label=label,color=color,lw=2)
axes[1].axhline(0,color="grey",ls=":")
for ax in axes:
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    ax.set_xlim(0,60)
axes[0].set(xlabel="Thickness already removed (nm)",ylabel="Ten-year DC energy (kWh/m²)",title="Fixed thickness throughout")
axes[1].set(xlabel="Total thickness removed (nm)",ylabel="DC gain over clean design (%)",title="Wear optimized vs. clean design")
fig.suptitle("Las Vegas 2015–2024  |  Simulated uniform silica removal",weight="bold")
fig.savefig(root/"compensation.png",dpi=170)
