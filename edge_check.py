"""Follow up edge maxima, keeping the original grid for the main comparison."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from climate import climate, curve, energy, folder, magnesium_fluoride, window, wl
from correlation import SILICA, sweep
from unseen import UNSEEN

KEY = ["case","model","site","drying_h"]


def cases():
    x = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    wet, broad = x.copy(), x.copy()
    wet[5], broad[6] = 27, 1.5
    return {"silica":(x,SILICA), "MgF2":(x,magnesium_fluoride()),
            "wettable":(wet,SILICA), "broad":(broad,SILICA)}


def original():
    silica = pd.read_csv(folder/"unseen.csv").assign(case="silica")
    return pd.concat([silica,pd.read_csv(folder/"material_sweep.csv")], ignore_index=True)


def run():
    old = original()
    peaks = old.loc[old.groupby(KEY).kWh_m2.idxmax()]
    edges = peaks[peaks.radius_nm.isin([2,14])]
    assert len(edges) == 11
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    sites = {s[:2]:climate(s) for s in UNSEEN}
    jobs = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for (case,model,bound), records in edges.groupby(["case","model","radius_nm"]):
            x, host = cases()[case]
            radii = np.arange(14,24.01,.5) if bound == 14 else np.arange(1,2.01,.25)
            selected = {k:sites[k] for k in records.site.unique()}
            job = pool.submit(sweep,model,selected,weights,x,records.drying_h.unique(),host,radii)
            jobs.append((case,job))
        rows = [[case,*r] for case,job in jobs for r in job.result()]
    new = pd.DataFrame(rows,columns=["case","model","site","radius_nm","drying_h","kWh_m2","solar_fill"])
    overlap = new.merge(old,on=KEY+["radius_nm"],validate="one_to_one")
    assert len(overlap)==11
    np.testing.assert_allclose(overlap.kWh_m2_x,overlap.kWh_m2_y,atol=1e-7,rtol=0)
    new.to_csv(folder/"edge_sweep.csv",index=False)
    maxima = new.loc[new.groupby(KEY).kWh_m2.idxmax()]
    check = edges.merge(maxima,on=KEY,suffixes=("_old","_new"))
    check["recovered_pct"] = 100*(1-check.kWh_m2_old/check.kWh_m2_new)
    print(check[KEY+["radius_nm_old","radius_nm_new","recovered_pct"]].to_string(index=False))


if __name__ == "__main__":
    run()
