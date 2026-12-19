from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
annual = pd.read_csv(root/"historical.csv")
daily = pd.read_csv(root/"historical_days.csv",parse_dates=["date"])
assert len(annual)==80 and len(daily)==4*3653
np.testing.assert_allclose(1000*(annual.large_kWh_m2-annual.small_kWh_m2),annual.large_advantage_Wh_m2,atol=1e-6)
keys=["escape","RH_timing","year"]
a = annual.query("RH_timing in ['mid','airport']").set_index(keys)
totals = daily.assign(year=daily.date.dt.year).groupby(keys).large_advantage_Wh_m2.sum()
np.testing.assert_allclose(totals,a.loc[totals.index].large_advantage_Wh_m2,atol=1e-6)
print(a.groupby(level=[0,1]).agg({"advantage_pct":"mean","large_advantage_Wh_m2":"mean","single_day_flips":"sum"}).to_string())
fig,axes=plt.subplots(2,1,figsize=(10,6.2),sharex=True,sharey=True)
for ax,e,r in zip(axes,[.125,.18],[3.45,2.95]):
    yr = annual.query("escape==@e").pivot(index="year",columns="RH_timing",values="large_advantage_Wh_m2")
    tmy = pd.read_csv(root/f"hours_{e}.csv").delta_Wh.sum()
    ax.bar(yr.index-.18,yr.mid,.34,color="#146889",label="ERA5 humidity")
    ax.bar(yr.index+.18,yr.airport,.34,color="#619b73",label="Airport humidity")
    ax.axhline(0,color="#444",lw=.8)
    ax.axhline(tmy,ls="--",color="#bb4f17",label="Earlier typical-year result")
    ax.set_xticks(yr.index)
    ax.set_ylabel("5 nm advantage (Wh/m²)")
    ax.set_title(f"5 nm vs {r} nm   ·   {100*e:g}% of scattered light escapes",loc="left",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_ylim(-12,4)
fig.suptitle("Las Vegas  |  Smaller pores won both comparisons in every historical year",fontsize=14)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
fig.tight_layout(rect=(0,.07,1,.98))
fig.savefig(root/"historical.png",dpi=145)
