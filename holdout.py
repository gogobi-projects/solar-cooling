"""Cross-evaluate frozen, locally fitted and alternate-bound designs."""
import numpy as np
import pandas as pd

from challengers import NEW
from climate import (SITES, WATER, climate, curve, energy, folder, magnesium_fluoride,
                     mixture, power, project, simulate, window, wl)
from optics import optics


def spectral_tables(stack, spectra, step):
    angles = np.arange(0, 90, step)
    result = np.zeros((2, len(angles)+1, 4))
    for k, a in enumerate(angles):
        r, t = optics(stack, a)
        result[:, k, 1] = spectra[:, 0] @ t
        result[:, k, 2] = spectra[:, 1] @ (1-r) - .5*(spectra[:, 2] @ t)
    return np.r_[angles, 90], result


def responses(tables, site):
    angles, (global_table, direct_table) = tables
    original = project(angles, global_table, site)
    aoi, beam = site[0][:2]
    correction = np.array([beam*np.interp(aoi, angles, diff)
                           for diff in (direct_table-global_table).T[1:3]])
    return np.stack([original, original+correction])


def run():
    direct = np.loadtxt(folder/"ASTMG173.csv", skiprows=2, delimiter=",", usecols=3)[window]
    incident = direct*np.gradient(wl)
    incident[[0,-1]] *= .5
    flux = np.stack([energy/energy.sum(), incident/incident.sum()])
    eqe = curve("Fig6_B_sim_enc.csv", 100)[window]
    current = flux*wl*eqe
    spectra = np.stack([current/current[0].sum(), flux, flux*(wl>1100)], axis=1)
    designs = pd.concat([pd.read_csv(folder/f, index_col=0) for f in ("designs.csv","challengers.csv")])
    sites = {s[:2]:climate(s) for s in NEW + SITES[:1]}
    previous = pd.read_csv(folder/"transfer.csv")
    rows = []
    for step in (1, .5):
        control = spectral_tables([(magnesium_fluoride(),133.493)], spectra, step)
        refs = {key:[power(*light, site[0], .0035, 1)[0].sum()/1000
                     for light in responses(control,site)] for key,site in sites.items()}
        for name in ["shared","wide","limited","original",*[s[:2] for s in NEW]]:
            if step < 1 and name in ("original","wide","limited"):
                continue
            x = designs.loc[name].to_numpy()
            tables = [spectral_tables([(mixture(v, f, WATER), d) for v,d in zip(x[:2],x[2:4])],
                                      spectra, step) for f in np.linspace(0,1,21)]
            for key, site in sites.items():
                if name in sites and name != key:
                    continue
                if key == "AZ" and (name != "shared" or step < 1):
                    continue
                lights = np.array([responses(t, site) for t in tables])
                for i, spectrum in enumerate(("global","direct_beam")):
                    for scenario, r, angle, spread, coupling in [
                        ("fit", *x[4:], .5), ("wet", 2, 20, 1.8, 0)]:
                        if step < 1 and scenario == "wet":
                            continue
                        dc, fill = simulate(lights[:,i], site, r, coupling, angle, spread)
                        coarse = simulate(lights[::2,i], site, r, coupling, angle, spread)[0]
                        ref = refs[key][i]
                        gain = 100*(dc/ref-1)
                        if key == "AZ" and i == 0 and scenario == "fit":
                            prior = previous.query("site=='AZ' and scenario=='as_fit' and design=='shared'")
                            np.testing.assert_allclose(gain, prior.gain_pct.item(), atol=1e-8)
                        rows.append([key,name,spectrum,scenario,step,dc,ref,gain,fill,100*(dc-coarse)/ref])
            print(step,name,flush=True)
    out = pd.DataFrame(rows,columns=["site","design","spectrum","scenario","step","kWh_m2",
                                      "reference","gain_pct","solar_fill","fill_grid_pp"])
    assert len(out)==100 and np.isfinite(out.iloc[:,4:]).all().all()
    out.to_csv(folder/"holdout.csv",index=False)


if __name__ == "__main__":
    run()
