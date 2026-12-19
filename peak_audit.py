from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
d = pd.read_csv(folder/"peaks.csv")
assert len(d)==729 and np.isfinite(d).all().all()
fig, axes = plt.subplots(1,2,figsize=(11.4,4.8))
for e,color in zip([.125,.18,.25],["#00766b","#854697","#bd4a16"]):
    hours = pd.read_csv(folder/f"hours_{e}.csv",parse_dates=["local_hour"])
    daily = hours.groupby(hours.local_hour.dt.date).delta_Wh.sum()
    total = daily.sum()
    flips = daily[(total-daily)*total < 0]
    print(e,"large minus small",total,"flips",flips.to_dict())
    print("positive days",sum(daily>0),"top days",daily.nlargest(3).to_dict())
    curves = d.query("escape==@e").pivot(index="radius_nm",columns="fill_points",values="Wh_m2")
    np.testing.assert_allclose(curves.loc[hours.large_nm[0],81]-curves.loc[hours.small_nm[0],81],
                               total, atol=1e-6,rtol=0)
    relative=curves-curves.max()
    print("max relative curve change Wh",abs(relative[81]-relative[41]).max())
    axes[0].plot(curves.index,relative[81],color=color,label=f"{100*e:g}%")
    if e == .25:  # Only one peak survives at this escape fraction.
        continue
    axes[1].plot(np.arange(1,366),daily.cumsum(),color=color,lw=1.8)
axes[0].set(title="Annual energy relative to the best radius",xlabel="Median pore radius (nm)",ylabel="Energy difference (Wh/m²)")
axes[1].set(title="Two-peak cases only · Larger-radius advantage",xlabel="Day of typical year",ylabel="Larger minus smaller (Wh/m²)")
for ax in axes:
    ax.axhline(0,color="#444444",lw=.8)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
fig.suptitle("Las Vegas • Three-hour drying time • Simulated DC output",fontsize=15)
fig.legend(*axes[0].get_legend_handles_labels(),title="Fraction of scattered light escaping",ncol=3,frameon=False,loc="lower center")
fig.tight_layout(rect=(0,.13,1,.97))
fig.savefig(folder/"peaks.png",dpi=150)
