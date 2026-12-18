"""Shared versus local design. Fixed spectrum and equilibrium pore stress tests."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from climate import (SITES, WATER, climate, curve, energy, folder, illumination, magnesium_fluoride,
                     mixture, pore_fill, power, simulate, window, wl)
from optics import optics

NAMES = ["outer_void", "inner_void", "outer_nm", "inner_nm", "radius_nm", "contact_deg", "gsd"]
LOW = np.array([.4, .05, 70, 60, 2, 20, 1.25])
HIGH = np.array([.65, .4, 240, 240, 8, 70, 1.8])
ORIGINAL = np.array([.65, .25, 160.682, 120.672, 4, 27, 1.5])
ANGLES = np.arange(0, 91, 5)


def compact_spectrum(weights):
    points = np.arange(0, len(wl), 8)
    bins = np.searchsorted((wl[points][1:]+wl[points][:-1])/2, wl)
    metrics = [weights, energy/energy.sum(), energy*(wl > 1100)/energy.sum()]
    return points, np.array([np.bincount(bins, w) for w in metrics])


def optical_grid(x, mesh):
    points, weights = mesh
    angles = np.repeat(ANGLES[:-1], len(points))
    wavelengths = np.tile(wl[points], len(ANGLES)-1)
    result = []
    for fill in np.linspace(0, 1, 5):
        layers = [(np.tile(mixture(v, fill, WATER)[points], len(ANGLES)-1), d)
                  for v, d in zip(x[:2], x[2:4])]
        r, t = optics(layers, angles, wavelengths).reshape(2, len(ANGLES)-1, -1)
        light = t @ weights[0]
        heat = (1-r) @ weights[1] - .5*(t @ weights[2])
        result.append(np.vstack([np.r_[light, 0], np.r_[heat, 0]]))
    return np.array(result)


def prepare(site, weights):
    sky, ground, rh = site
    aoi, beam, diffuse, air, wind = sky
    ref = illumination([(magnesium_fluoride(), 133.493)], weights, site)
    dc, temp = power(*ref, sky, .0035, 1)
    # Approximate surface temperature during search. Re-solve for every finalist.
    mask = beam + diffuse > 0
    surface = (air + temp)/2
    ring = np.sin(2*np.radians(ANGLES))
    ring[-1] = 0
    incidence = np.interp(np.minimum(aoi[mask], 90), ANGLES, np.arange(len(ANGLES)))
    return (incidence, beam[mask], diffuse[mask], air[mask], wind[mask],
            rh[mask], surface[mask], ring/ring.sum(), dc.sum()/1000)


def estimate(x, table, prepared):
    angle, beam, diffuse, air, wind, rh, surface, ring, ref = prepared
    pos = 4*pore_fill(air, rh, surface, *x[4:])
    left = np.minimum(pos.astype(int), 3)
    channels = []
    for grid in table.transpose(1, 0, 2):
        hemispheric = grid @ ring
        def value(row):
            lo = np.minimum(angle.astype(int), len(ANGLES)-2)
            direct = grid[row, lo] + (angle-lo)*(grid[row, lo+1]-grid[row, lo])
            return beam*direct + diffuse*hemispheric[row]
        channels.append((1-pos+left)*value(left) + (pos-left)*value(left+1))
    light, heat = channels
    u = 20+5*wind
    p = .2*light
    dc = p*(1-.0035*(air-25+heat/u))/(1-.0035*p/u)
    return 100*(dc.sum()/1000/ref-1)


def fit(prepared, mesh, target, low=LOW, high=HIGH):
    def loss(z):
        x = low + z*(high-low)
        grid = optical_grid(x, mesh)
        return -np.mean([estimate(x, grid, prepared[i]) for i in target])
    starts = [(ORIGINAL-low)/(high-low), np.array([1,.6,.5,.45,1,1,0])]
    trials = [minimize(loss, start, bounds=[(0,1)]*7, method="L-BFGS-B",
                       options={"maxiter": 45, "ftol": 1e-9}) for start in starts]
    best = min((t for t in trials if t.success), key=lambda t: t.fun)
    return low + best.x*(high-low)


def run():
    weights = energy*wl*curve("Fig6_B_sim_enc.csv", 100)[window]
    weights /= weights.sum()
    sites = [climate(s) for s in SITES]
    prepared = [prepare(site, weights) for site in sites]
    mesh = compact_spectrum(weights)
    targets = {"shared": range(3), "AZ": [0], "FL": [1], "MN": [2]}
    designs = {"original": ORIGINAL}
    for name, indices in targets.items():
        designs[name] = fit(prepared, mesh, indices)
        print(name, designs[name].round(5), flush=True)
    pd.DataFrame.from_dict(designs, orient="index", columns=NAMES).to_csv(folder/"designs.csv")
    evaluate(designs, weights, sites, prepared)


def evaluate(designs, weights, sites, prepared):
    rows = []
    for name, x in designs.items():
        for code, site, prep in zip(SITES, sites, prepared):
            table = np.array([illumination([(mixture(v, fill, WATER), d)
                            for v, d in zip(x[:2], x[2:4])], weights, site)
                            for fill in np.linspace(0, 1, 21)])
            for scenario, r, contact, spread in [("as_fit", *x[4:]), ("common", 4, 27, 1.5),
                                                  ("wettable", 2, 20, 1.8)]:
                dc, fill = simulate(table, site, r, .5, contact, spread)
                coarse = simulate(table[::2], site, r, .5, contact, spread)[0]
                rows.append([name, code[:2], scenario, dc, 100*(dc/prep[-1]-1), fill,
                             100*(dc-coarse)/prep[-1]])
    results = pd.DataFrame(rows, columns=["design","site","scenario","kWh_m2","gain_pct",
                                         "weighted_fill","grid_effect_pp"])
    assert np.isfinite(results.iloc[:, 3:]).all().all()
    results.to_csv(folder/"transfer.csv", index=False)
    print(results.pivot(index=["scenario","site"],columns="design",values="gain_pct").round(5))


if __name__ == "__main__":
    run()

