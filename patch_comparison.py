"""Compare patch_loss.py to uniform thinning from compensation_robust.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
p = pd.read_csv(root/"patch_loss.csv")
u = pd.read_csv(root/"compensation_robust.csv").query("step==5").rename(columns={"loss_nm":"mean_loss_nm","dc":"smooth"})
p = p.merge(u,on=["added_nm","path","mean_loss_nm"],validate="many_to_one")
assert len(p)==50
idx = ["path","mean_loss_nm","scar"]
base,thick = [p[p.added_nm==n].set_index(idx) for n in (0,22)]
assert base.index.equals(thick.index)
out = pd.DataFrame(index=base.index)
out["smooth_adv_pct"] = 100*(thick.smooth/base.smooth-1)
out["scar_adv_pct"] = 100*(thick.dc/base.dc-1)
out["both_reject_adv_pct"] = 100*(thick.dc_1pct_rejected/base.dc_1pct_rejected-1)
out["thick_only_reject_adv_pct"] = 100*(thick.dc_1pct_rejected/base.dc-1)
out["baseline_patch_effect_pct"] = 100*(base.dc/base.smooth-1)
out["thick_patch_effect_pct"] = 100*(thick.dc/thick.smooth-1)
out["approx_crossover_pct"] = ((thick.dc-base.dc)/(thick.dc-thick.dc_1pct_rejected)).where(
    (thick.dc>base.dc)&(thick.dc_1pct_rejected<=base.dc))
out.to_csv(root/"patch_comparison.csv")
print(out.loc[(slice(None),60,slice(None)),:].round(4).to_string())
fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
for path,label,color in [("early","First year","#008477"),("linear","Across ten years","#253959"),("late","Last year","#c56821")]:
    v = out.loc[(path,60)]
    y = [v.smooth_adv_pct.iloc[0], *v.scar_adv_pct]
    ax.plot(range(6),y,"o-",label=label,color=color,lw=2)
ax.axhline(0,color="grey",ls=":")
ax.set_xticks(range(6),["Uniform","60 nm","90 nm","120 nm","150 nm","Through*"])
ax.set(ylabel="Ten-year DC gain from extra 22 nm (%)",xlabel="Damage pattern and local scar depth",title="Same silica loss, different damage patterns\nLas Vegas simulation  |  Final mean removal 60 nm")
ax.legend(frameon=False)
ax.grid(axis="y",alpha=.2)
fig.text(.01,-.04,"*Outer film removed locally, inner film intact. Scar coverage varies with depth.",fontsize=9)
fig.savefig(root/"patch_comparison.png",dpi=160,bbox_inches="tight")
