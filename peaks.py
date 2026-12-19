"""Inspect the Las Vegas, 3 h drying switch on matched numerical grids."""
from functools import partial

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from durability import climate, curve, energy, folder, project, retained, simulate, tables, window, wl
from unseen import UNSEEN

RADII = np.round(np.arange(2, 6.01, .05), 2)
NODES = np.array([2.,4.,6.])
ESCAPES = (.125,.18,.25)


def optics_at(r, design, site, weights, nfill, step):
    x = design.copy()
    x[4] = r
    angles = np.arange(0,90+step,step)
    grid = np.array([tables(x,f,weights,0,angle_step=step) for f in np.linspace(0,1,nfill)])
    return np.array([[project(angles,v,site) for v in grid[:,j]] for j in (0,2)])


def interpolate(r, nodes):
    # With fixed film geometry optical depth scales with r cubed. Check against
    # direct calculations at the two competing radii before accepting the sweep.
    x = NODES**3
    coeff = [np.prod((r**3-np.delete(x,i))/(v-np.delete(x,i))) for i,v in enumerate(x)]
    return sum(c*n for c,n in zip(coeff,nodes))


def hourly(light, radius, escape, site, design):
    solar = (1-escape)*light[0]+escape*light[1]
    return simulate(solar,site,radius,.5,design[5],design[6],partial(retained,tau=3),hourly=True)


def run():
    x = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    site = climate(next(s for s in UNSEEN if s.startswith("NV/")))
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    old = pd.read_csv(folder/"fifth_sweep.csv").query("site=='NV' and drying_h==3")
    rows = []
    for count, step in [(21,1),(41,.5),(81,.5)]:
        print("grid",count,step,flush=True)
        nodes = [optics_at(r,x,site,weights,count,step) for r in NODES]
        for radius in [2.75,5.]:
            direct = optics_at(radius,x,site,weights,count,step)
            approx = interpolate(radius,nodes)
            for escape in ESCAPES:
                exact = hourly(direct,radius,escape,site,x)[0].sum()
                fitted = hourly(approx,radius,escape,site,x)[0].sum()
                assert abs(exact-fitted) < .001, (exact,fitted)
                if count == 21 and escape != .18:
                    baseline = old.query("radius_nm==@radius and escape==@escape").kWh_m2.item()
                    np.testing.assert_allclose(exact,1000*baseline,atol=1e-6,rtol=0)
        for radius in RADII:
            light = interpolate(radius,nodes)
            for escape in ESCAPES:
                dc, _ = hourly(light,radius,escape,site,x)
                rows.append([count,step,radius,escape,dc.sum()])
    data = pd.DataFrame(rows,columns=["fill_points","angle_step","radius_nm","escape","Wh_m2"])
    data.to_csv(folder/"peaks.csv",index=False)
    for key, group in data.groupby(["fill_points","escape"]):
        peaks = group.iloc[find_peaks(group.Wh_m2.to_numpy())[0]]
        print(key, list(zip(peaks.radius_nm,peaks.Wh_m2.round(4))))
    for escape in ESCAPES:
        subset = data.query("fill_points==81 and escape==@escape")
        r1 = subset.query("radius_nm<3.75").nlargest(1,"Wh_m2").radius_nm.item()
        r2 = subset.query("radius_nm>=3.75").nlargest(1,"Wh_m2").radius_nm.item()
        sky, ground, rh = site
        out = pd.DataFrame({"local_hour":pd.date_range("2001-01-01", periods=8760, freq="h"),
                            "rh":rh,"air_C":sky[3],"poa_W_m2":sky[1]+sky[2]})
        for name,r in [("small",r1),("large",r2)]:
            dc, fill = hourly(interpolate(r,nodes),r,escape,site,x)
            out[name+"_nm"],out[name+"_Wh"],out[name+"_fill"] = r,dc,fill
        out["delta_Wh"] = out.large_Wh-out.small_Wh
        days = out.groupby(out.local_hour.dt.day_of_year).delta_Wh.sum()
        print(escape,r1,r2,days.sum(),days.nlargest(5).to_dict())
        out.to_csv(folder/f"hours_{escape}.csv",index=False)


if __name__ == "__main__":
    run()
