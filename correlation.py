"""Debye covariance sensitivity. Correlation lengths are assumed, not measured."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from durability import (NEW, SITES, SILICA, climate, curve, energy, folder, project,
                        retained, simulate, tables, window, wl)

MODELS = {"independent": None, "volume_match": 6**(-1/3), "long": 1.0}


def factors(x, scale, order=12, host=SILICA):
    if scale is None:
        return (1, 1)
    # Exponential covariance volume 8*pi*a^3 versus sphere volume 4*pi*r^3/3.
    # Use the cube-mean radius of the volume-weighted distribution.
    length = scale*x[4]*np.exp(1.5*np.log(x[6])**2)
    k = 2*np.pi*host.real/wl
    mu, weights = np.polynomial.legendre.leggauss(order)
    phase = weights*(1+mu**2)*3/8
    shape = sum(w/(1+2*(k*length)**2*(1-c))**2 for c,w in zip(mu,phase))
    return tuple(6*scale**3*(1-v)*shape for v in x[:2])


def sweep(model, sites, weights, design, times=(0, 1, 6, 12), host=SILICA, radii=None):
    x = design.copy()
    rows = []
    if radii is None:
        radii = np.arange(2, 14.01, .5)
    for radius in radii:
        x[4] = radius
        correction = factors(x, MODELS[model], host=host)
        np.testing.assert_allclose(correction, factors(x, MODELS[model], 24, host), atol=1e-11, rtol=0)
        grid = np.array([tables(x, f, weights, 0, correction, host)[1] for f in np.linspace(0,1,21)])
        for key, site in sites.items():
            light = np.array([project(np.arange(91), t, site) for t in grid])
            for tau in times:
                lag = partial(retained, tau=tau) if tau else None
                dc, fill = simulate(light,site,radius,.5,x[5],x[6],lag)
                rows.append([model,key,radius,tau,dc,fill])
        if radius in (2,6,10,14):
            print(model,radius,flush=True)
    return rows


def run():
    x = pd.read_csv(folder/"challengers.csv", index_col=0).loc["wide"].to_numpy()
    sites = {s[:2]:climate(s) for s in SITES+NEW}
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(sweep, name, sites, weights, x) for name in MODELS]
        rows = [row for job in jobs for row in job.result()]
    data = pd.DataFrame(rows, columns=["model","site","radius_nm","drying_h","kWh_m2","solar_fill"])
    assert len(data)==2100 and np.isfinite(data.iloc[:,2:]).all().all()
    old = pd.read_csv(folder/"radius.csv").query("escape==0.5")
    pairs = data.query("model=='independent'").merge(old,on=["site","radius_nm","drying_h"],
                                                    validate="one_to_one")
    assert len(pairs)==84
    np.testing.assert_allclose(pairs.kWh_m2_x,pairs.kWh_m2_y,atol=1e-7,rtol=0)
    data.to_csv(folder/"correlation.csv",index=False)
    p = data.pivot(index=["model","drying_h","site"],columns="radius_nm",values="kWh_m2")
    regret = 100*(1-p.div(p.max(axis=1),axis=0))
    summary = regret.groupby(level=[0,1]).max()
    print(summary.idxmin(axis=1))
    print("pooled",regret.max().idxmin(),regret.max().min())
    regret.to_csv(folder/"correlation_penalties.csv")


if __name__ == "__main__":
    run()
