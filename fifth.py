"""Test a fifth-root response by changing only the fraction of scattered light lost."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from durability import climate, curve, energy, folder, project, retained, simulate, tables, window, wl
from unseen import TIMES, UNSEEN

ESCAPE = (1/16, 1/8, 1/4, 1/2, 1)
RADII = np.arange(1, 14.01, .25)


def evaluate(radius, sites, weights, design):
    x = design.copy()
    x[4] = radius
    grid = np.array([tables(x,f,weights,0) for f in np.linspace(0,1,21)])
    # The optical response is affine in escape fraction at fixed fill.
    # Recompute temperature and moisture for each escape fraction.
    np.testing.assert_allclose(grid[:,1], (grid[:,0]+grid[:,2])/2, atol=1e-12, rtol=0)
    rows = []
    for code, site in sites.items():
        endpoints = [np.array([project(np.arange(91), v, site) for v in grid[:,j]])
                     for j in (0,2)]
        for escape in ESCAPE:
            light = endpoints[0] + escape*(endpoints[1]-endpoints[0])
            for tau in TIMES:
                lag = partial(retained, tau=tau) if tau else None
                dc, fill = simulate(light,site,radius,.5,x[5],x[6],lag)
                rows.append([code,tau,escape,radius,dc,fill])
    return rows


def summarize(data):
    matrix = data.pivot(index=["site","drying_h","escape"], columns="radius_nm", values="kWh_m2")
    assert matrix.shape == (60,53) and np.isfinite(matrix).all().all()
    best = matrix.idxmax(axis=1).unstack()
    assert best.min().min() > RADII.min() and best.max().max() < RADII.max()
    rows = []
    for (site,tau), group in matrix.groupby(level=[0,1]):
        opt = best.loc[site,tau].to_numpy()
        slope = np.polyfit(np.log(ESCAPE), np.log(opt),1)[0]
        for i, escape in enumerate(ESCAPE):
            prediction = opt[3]*(escape/.5)**(-.2)
            closest = RADII[np.argmin(abs(RADII-prediction))]
            powers = group.loc[site,tau,escape]
            def penalty(radius):
                return 100*(1-powers[radius]/powers.max())
            rows.append([site,tau,escape,opt[i],slope,prediction,closest,penalty(closest),penalty(opt[3])])
    summary = pd.DataFrame(rows, columns=["site","drying_h","escape","best_nm","slope",
        "fifth_nm","nearest_nm","fifth_loss_pct","unchanged_loss_pct"])
    print(best.to_string())
    print(summary.groupby(["site","drying_h"]).slope.first().round(4))
    print(summary.query("escape!=.5")[["fifth_loss_pct","unchanged_loss_pct"]].agg(["mean","max"]))
    summary.to_csv(folder/"fifth_summary.csv",index=False)


def run():
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    sites = {s[:2]:climate(s) for s in UNSEEN}
    design = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(evaluate,r,sites,weights,design) for r in RADII]
        rows = []
        for i, job in enumerate(jobs,1):
            rows.extend(job.result())
            if i % 10 == 0:
                print(i, "radii complete", flush=True)
    data = pd.DataFrame(rows, columns=["site","drying_h","escape","radius_nm","kWh_m2","solar_fill"])
    old = pd.read_csv(folder/"unseen.csv").query("model=='independent'")
    pairs = data.query("escape==.5").merge(old,on=["site","drying_h","radius_nm"],validate="one_to_one")
    assert len(pairs)==300
    np.testing.assert_allclose(pairs.kWh_m2_x,pairs.kWh_m2_y,atol=1e-8,rtol=0)
    data.to_csv(folder/"fifth_sweep.csv",index=False)
    summarize(data)


if __name__ == "__main__":
    run()
