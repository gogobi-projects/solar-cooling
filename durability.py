"""Scenario comparison, not a service-life model. Run after holdout.py."""
import numpy as np
import pandas as pd
from challengers import NEW
from climate import (SITES, WATER, climate, curve, energy, folder, illumination,
                     magnesium_fluoride, mixture, power, project, simulate, window, wl)
from optics import optics
from porosity import SILICA


def retained(fill, tau=6):
    # Instant wetting, exponential drying with time constant tau in hours.
    # Repeat the end of the year for spin-up, then apply the same recurrence in blocks.
    history = np.r_[fill[-240:], fill]
    out = np.empty_like(history)
    previous = 0.
    for start in range(0, len(history), 240):
        block = history[start:start+240]
        decay = np.exp(-np.arange(1, len(block)+1)/tau)
        wet = np.maximum.accumulate(block/decay)
        out[start:start+len(block)] = decay*np.maximum(previous, wet)
        previous = out[start+len(block)-1]
    return np.clip(out[-len(fill):], 0, 1)


def tables(x, fill, weights, wear, factors=(1, 1), host=SILICA, angle_step=1):
    depth = x[2:4].copy()
    depth[0] -= wear
    layers = [(mixture(v, fill, WATER, host), d) for v,d in zip(x[:2], depth)]
    # Independent spherical inclusions. Volume-weighted lognormal third moment.
    n = host.real
    moment = x[4]**3*np.exp(4.5*np.log(x[6])**2)
    relative = ((1-fill) + fill*WATER.real**2)/n**2
    contrast = ((relative-1)/(relative+2))**2
    attenuation = 2*(2*np.pi*n/wl)**4*moment*contrast
    angles = np.arange(0, 90 + angle_step, angle_step)
    result = np.zeros((3, len(angles), 4))
    for i, a in enumerate(angles[:-1]):
        r, t = optics(layers, a)
        path = sum(factor*v*d/np.sqrt(1-(np.sin(np.radians(a))/index.real)**2)
                   for factor,v,(index,d) in zip(factors,x[:2],layers,strict=True))
        scattered = t*(-np.expm1(-attenuation*path))
        for j, escape in enumerate((0, .5, 1)):
            lost = escape*scattered
            result[j,i,1] = weights @ (t-lost)
            heat = 1-r-lost-.5*(t-lost)*(wl>1100)
            result[j,i,2] = energy @ heat / energy.sum()
    return result


def run():
    test = np.zeros(8760)
    test[-1] = 1
    np.testing.assert_allclose(retained(test)[:12], np.exp(-np.arange(1,13)/6))
    designs = pd.concat([pd.read_csv(folder/f,index_col=0) for f in ("designs.csv","challengers.csv")])
    sites = {s[:2]:climate(s) for s in SITES+NEW}
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    refs = {}
    for key, site in sites.items():
        base = illumination([(magnesium_fluoride(),133.493)],weights,site)
        refs[key] = power(*base,site[0],.0035,1)[0].sum()/1000
    rows = []
    for name in ("limited","shared","wide"):
        x = designs.loc[name].to_numpy()
        for wear in (0, 25):
            grid = np.array([tables(x,f,weights,wear) for f in np.linspace(0,1,21)])
            cases = [(0,False),(1,False),(2,False),(1,True)] if not wear else [(1,False),(1,True)]
            for key, site in sites.items():
                for j, lag in cases:
                    light = np.array([project(np.arange(91),t,site) for t in grid[:,j]])
                    dc, fill = simulate(light,site,x[4],.5,x[5],x[6],retained if lag else None)
                    rows.append([key,name,wear,j/2,6 if lag else 0,dc,100*(dc/refs[key]-1),fill,
                                 (1-x[0])**2,(1-x[0])**3])
            print(name,wear,flush=True)
    results = pd.DataFrame(rows,columns=["site","design","wear_nm","escape","drying_h","kWh_m2",
                                       "gain_pct","solar_fill","relative_E2","relative_E3"])
    old = pd.read_csv(folder/"holdout.csv").query("step==1 and scenario=='fit' and spectrum=='global'")
    check = results.query("escape==0").merge(old,on=["site","design"],validate="one_to_one")
    assert len(check)==13 and len(results)==126
    np.testing.assert_allclose(check.kWh_m2_x,check.kWh_m2_y,atol=1e-7,rtol=0)
    results.to_csv(folder/"durability.csv",index=False)


if __name__ == "__main__":
    run()
