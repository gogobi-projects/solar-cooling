from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
dc = pd.read_csv(root/"redundancy_dc.csv",index_col=0)
coarse = pd.read_csv(root/"redundancy_check.csv").iloc[0]
gain = 100*(dc.div(dc.original,axis=0)-1)
gain.to_csv(root/"redundancy_gain.csv")
print(gain.round(5))
assert abs(100*(coarse.target/coarse.base-1)-gain.loc["full_gradual","target"])<.001
assert abs(coarse.base-pd.read_csv(root/"patch_check.csv",index_col=0).loc["same_area","0"])<1e-6
daily = np.load(root/"redundancy_daily.npz")
dates = pd.date_range("2015-01-01","2024-12-31")
fig,(left,right) = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
for name,label,color in [("light","5%","#71629c"),("target","15%","#007872"),("heavy","30%","#b75a24")]:
    y = gain.loc[["intact","full_mild","full_gradual","full_severe"],name]
    left.plot([0,10,30,60],y,"o-",color=color,label=label)
for case,label,color in [("full_early","Early","#71629c"),("full_gradual","Gradual","#007872"),("full_late","Late","#b75a24"),("partial_gradual","Gradual, 90 nm deep","#475364")]:
    diff = np.cumsum(daily["target_"+case]-daily["original_"+case])
    np.testing.assert_allclose(diff[-1],dc.loc[case,"target"]-dc.loc[case,"original"])
    print(case,diff.min(),diff[-1],dates[np.where(diff<0)[0][-1]])
    right.plot(dates,diff,color=color,label=label)
for ax in (left,right):
    ax.axhline(0,ls=":",color="grey")
    ax.grid(alpha=.17)
left.set(title="Gradual loss of the full outer layer",xlabel="Final exposed area (%)",ylabel="Ten-year DC change vs. original (%)")
right.set(title="15% design with 30% final damage",ylabel="Cumulative DC change (kWh/m²)",xlabel="Year")
left.legend(title="Exposure used in design",frameon=False)
right.legend(frameon=False)
fig.suptitle("Inner silica layer redesign  |  Las Vegas simulation",weight="bold")
fig.savefig(root/"redundancy.png",dpi=160)
