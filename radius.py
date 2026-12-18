"""Isolate pore radius in the 75% outer-porosity design."""
import numpy as np
import pandas as pd
from durability import (NEW, SITES, climate, curve, energy, folder, project,
                        retained, simulate, tables, window, wl)


def run():
    x = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy(copy=True)
    sites = {s[:2]:climate(s) for s in SITES+NEW}
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    rows = []
    for radius in (2, 4, 6, 8, 10, 12):
        x[4] = radius
        grid = np.array([tables(x,f,weights,0) for f in np.linspace(0,1,21)])
        for key, site in sites.items():
            for j in (0, 1, 2):
                light = np.array([project(np.arange(91),t,site) for t in grid[:,j]])
                for lag in ([0,6] if j==1 else [0]):
                    dc, fill = simulate(light,site,radius,.5,x[5],x[6],retained if lag else None)
                    rows.append([key,radius,j/2,lag,dc,fill])
    data = pd.DataFrame(rows,columns=["site","radius_nm","escape","drying_h","kWh_m2","solar_fill"])
    prev = pd.read_csv(folder/"durability.csv").query("design=='wide' and wear_nm==0")
    paired = data.query("radius_nm==12").merge(prev,on=["site","escape","drying_h"],validate="one_to_one")
    assert len(paired)==28 and len(data)==168
    np.testing.assert_allclose(paired.kWh_m2_x,paired.kWh_m2_y,atol=1e-7,rtol=0)
    data.to_csv(folder/"radius.csv",index=False)
    p = data.pivot(index=["escape","drying_h","site"],columns="radius_nm",values="kWh_m2")
    print(p.idxmax(axis=1).unstack())
    print((100*(p.div(p[12],axis=0)-1)).groupby(level=[0,1]).mean().round(4))


if __name__ == "__main__":
    run()

