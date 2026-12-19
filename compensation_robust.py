"""Choose an outer thickness by minimizing worst-case energy regret."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

root = Path(__file__).resolve().parent
data = np.load(root/"compensation_daily.npz")
days = np.arange(3653)
age = (days+.5)/len(days)
scenarios = {"early":np.minimum(10*age,1),"linear":age,"late":np.maximum(10*age-9,0)}
rows = []
for step in [10,5]:
    grid = np.arange(-30,61,step)
    fit = PchipInterpolator(grid,np.stack([data[f"clean_{d}"] for d in grid]),extrapolate=False)
    for path,frac in scenarios.items():
        for loss in range(0,61,5):
            x = loss*frac - np.arange(31)[:,None]
            assert x.min()>=grid.min() and x.max()<=grid.max()
            idx = np.minimum(((x+30)//step).astype(int),len(grid)-2)
            t = x-grid[idx]
            a,b,c,d = fit.c[:,idx,days]
            dc = (((a*t+b)*t+c)*t+d).sum(axis=1)
            for extra,value in enumerate(dc):
                rows.append([step,path,loss,extra,value,100*(dc.max()-value)/dc.max()])
df = pd.DataFrame(rows,columns=["step","path","loss_nm","added_nm","dc","regret_pct"])
df.to_csv(root/"compensation_robust.csv",index=False)
for step,group in df.groupby("step"):
    for paths in [["linear"],list(scenarios)]:
        g = group[group.path.isin(paths)]
        worst = g.groupby("added_nm").regret_pct.max()
        best = worst.idxmin()
        print(step,paths,worst.loc[[0,best,30]])
        if step==5:
            print(g[(g.added_nm==best)&(g.loss_nm.isin([0,60]))])
