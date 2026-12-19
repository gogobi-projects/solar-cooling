"""Perturb only Nov 18-20 ambient RH, holding the two candidate pairs fixed."""
import numpy as np
import pandas as pd
from peaks import UNSEEN, climate, curve, energy, folder, hourly, optics_at, window, wl

x = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
site = climate(next(s for s in UNSEEN if s.startswith("NV/")))
weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
weights /= weights.sum()
grids = {r:optics_at(r,x,site,weights,41,.5) for r in (2.95,3.45,5.)}
rows = []
for shift in (-2,-1,-.5,0,.5,1,2):
    rh = site[2].copy()
    rh[321*24:324*24] = np.clip(rh[321*24:324*24]+shift/100,0,1)
    scenario = site[0],site[1],rh
    for escape,small in ((.125,3.45),(.18,2.95)):
        large_dc = hourly(grids[5.],5.,escape,scenario,x)[0]
        small_dc = hourly(grids[small],small,escape,scenario,x)[0]
        rows.append([shift,escape,small,(large_dc-small_dc).sum()])
data = pd.DataFrame(rows,columns=["rh_shift_pp","escape","small_nm","advantage_5nm_Wh_m2"])
print(data.pivot(index="rh_shift_pp",columns="escape",values="advantage_5nm_Wh_m2"))
data.to_csv(folder/"november.csv",index=False)
