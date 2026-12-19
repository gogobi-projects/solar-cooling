"""One-factor transfer tests, using the coefficients fitted to the wide silica stack."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from climate import WATER, climate, curve, energy, folder, magnesium_fluoride, mixture, window, wl
from correlation import MODELS, SILICA, sweep
from durability import tables
from scaling import RADII, features
from unseen import TIMES, UNSEEN

KEYS = ["model", "site", "drying_h"]


def dry_scattering(host, spread, weights):
    # Dry Rayleigh prefactor, averaged over the reference photon response.
    n = host.real
    contrast = ((1 - n**2)/(1 + 2*n**2))**2
    return np.exp(4.5*np.log(spread)**2) * (weights @ ((n/wl)**4 * contrast))


def predict(cases, sites, weights):
    previous = pd.read_csv(folder/"predictions.csv").set_index(KEYS)
    rows = []
    for case, (x, host) in cases.items():
        factor = dry_scattering(host,x[6],weights)/dry_scattering(SILICA,1.15,weights)
        print("Cubic multiplier", case, factor)
        for s in UNSEEN:
            inputs = features(s, TIMES, weights, x, sites[s[:2]])
            for (site, tau), block in inputs.items():
                for model in MODELS:
                    old = previous.loc[(model,site,tau)]
                    coefficients = old[["cubic","linear_fill","quadratic_fill"]].to_numpy()
                    radius = RADII[np.argmin(block @ coefficients)]
                    if case == "MgF2":
                        assert old.rule == radius
                    adjusted = coefficients * [factor, 1, 1]
                    corrected = RADII[np.argmin(block @ adjusted)]
                    rows.append([case,model,site,tau,radius,old.rule,corrected])
    return pd.DataFrame(rows,columns=["case",*KEYS,"rule_nm","unchanged_nm","corrected_nm"])


def score(raw, predictions):
    columns = ["case",*KEYS]
    p = raw.pivot(index=columns,columns="radius_nm",values="kWh_m2")
    assert p.shape == (108,25) and np.isfinite(p).all().all()
    scores = predictions.set_index(columns).loc[p.index].copy()
    scores["best_nm"] = p.idxmax(axis=1)
    scores["fixed_nm"] = 6.5
    scores["error_nm"] = abs(scores.rule_nm-scores.best_nm)
    for method in ("rule","unchanged","fixed","corrected"):
        selected = np.array([p.loc[k,r] for k,r in scores[method+"_nm"].items()])
        scores[method+"_loss_pct"] = 100*(1-selected/p.max(axis=1))
    scores.to_csv(folder/"material_scores.csv")
    print(scores.groupby(level="case").mean().round(6).to_string())


def run(rescore=False):
    wide = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    wet = wide.copy()
    wet[5] = 27
    broad = wide.copy()
    broad[6] = 1.5
    mg = magnesium_fluoride()
    cases = {"MgF2":(wide,mg), "wettable":(wet,SILICA), "broad":(broad,SILICA)}
    np.testing.assert_allclose(mixture(0, .5, WATER, mg), mg)
    np.testing.assert_allclose(mixture(1, 1, WATER, mg), WATER)
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    np.testing.assert_allclose(tables(wide,.25,weights,0), tables(wide,.25,weights,0,host=SILICA))
    sites = {s[:2]:climate(s) for s in UNSEEN}
    predictions = predict(cases,sites,weights)
    if rescore:
        score(pd.read_csv(folder/"material_sweep.csv"), predictions)
        return
    frames = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for case, (design, host) in cases.items():
            print(case, flush=True)
            jobs = [pool.submit(sweep, model, sites, weights, design, TIMES, host) for model in MODELS]
            rows = [row for job in jobs for row in job.result()]
            frame = pd.DataFrame(rows,columns=[*KEYS[:2],"radius_nm","drying_h","kWh_m2","solar_fill"])
            frame["case"] = case
            frames.append(frame)
    data = pd.concat(frames,ignore_index=True)
    data.to_csv(folder/"material_sweep.csv",index=False)
    score(data,predictions)


if __name__ == "__main__":
    run()
