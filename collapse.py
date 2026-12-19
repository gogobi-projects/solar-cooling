"""Test a one-scale power law against the full weather-dependent surrogate."""
import numpy as np
import pandas as pd

from climate import SITES, climate, curve, energy, folder, window, wl
from correlation import NEW, MODELS, SILICA
from edge_check import cases, KEY, original
from material_transfer import dry_scattering
from scaling import features, TRAIN, RADII
from unseen import TIMES, UNSEEN

GRID = np.unique(np.r_[np.geomspace(.02,100,90),RADII])
LEVEL = .01


def normalize(block, b, c):
    moisture = (b*block[:,1]+c*block[:,2])/(b+c)
    # Saturated hours leave a common offset even at large radius. Subtracting
    # a constant preserves every pairwise difference in the loss function.
    moisture = moisture[:len(GRID)] - moisture[-1]
    assert moisture[0] > LEVEL > moisture[-1] and np.all(np.diff(moisture) < 1e-12)
    log_m = np.log(np.maximum(moisture,1e-100))
    length = np.exp(np.interp(np.log(LEVEL),log_m[::-1],np.log(GRID[::-1])))
    return length, moisture


def run(reference=100):
    radii = np.unique(np.append(GRID,reference))
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    coeff = pd.read_csv(folder/"predictions.csv").groupby("model")[["cubic","linear_fill","quadratic_fill"]].first()
    inputs = cases()
    # Fit a single log slope in the low-moisture tail, using training weather only.
    training = []
    for station in SITES+NEW:
        blocks = features(station, TRAIN, weights, inputs["silica"][0], radii=radii)
        for block in blocks.values():
            for _, b, c in coeff.to_numpy():
                length, m = normalize(block,b,c)
                keep = (m>=.0001) & (m<=.10)
                training.extend(zip(np.log(GRID[keep]/length), np.log(m[keep]/LEVEL)))
    u, v = np.array(training).T
    exponent = -(u@v)/(u@u)
    print("fitted exponent", exponent, flush=True)
    assert exponent > 0
    rows = []
    for station in UNSEEN:
        site = climate(station)
        for case, (x, host) in inputs.items():
            factor = dry_scattering(host,x[6],weights)/dry_scattering(SILICA,1.15,weights)
            for (key,tau), block in features(station,TIMES,weights,x,site,radii).items():
                for model in MODELS:
                    a, b, c = coeff.loc[model].to_numpy()
                    length, m = normalize(block,b,c)
                    pi = a*factor*(length/10)**3/(LEVEL*(b+c))
                    z = RADII/length
                    simple = pi*z**3 + z**(-exponent)
                    detailed = pi*z**3 + m[np.searchsorted(GRID,RADII)]/LEVEL
                    continuous = length*(exponent/(3*pi))**(1/(3+exponent))
                    rows.append([case,model,key,tau,length,pi,exponent,continuous,
                                 RADII[simple.argmin()],RADII[detailed.argmin()]])
    scores = pd.DataFrame(rows,columns=[*KEY,"scale_nm","pi","exponent","continuous_nm",
                                        "simple_nm","detailed_nm"]).set_index(KEY)
    p = original().pivot(index=KEY,columns="radius_nm",values="kWh_m2").loc[scores.index]
    assert p.shape==(144,25) and np.isfinite(p).all().all()
    scores["best_nm"] = p.idxmax(axis=1)
    scores["fixed_nm"] = 6.5
    for method in ("simple","detailed","fixed"):
        choice = scores[method+"_nm"]
        scores[method+"_error_nm"] = abs(choice-scores.best_nm)
        selected = np.array([p.loc[k,r] for k,r in choice.items()])
        scores[method+"_loss_pct"] = 100*(1-selected/p.max(axis=1))
    prior = pd.read_csv(folder/"material_scores.csv").set_index(KEY)
    np.testing.assert_array_equal(scores.loc[prior.index,"detailed_nm"],prior.corrected_nm)
    scores.to_csv(folder/("collapse.csv" if reference==100 else "collapse_200.csv"))
    metrics = scores.filter(regex="error_nm|loss_pct")
    print(metrics.groupby(level="case").mean().round(6).to_string())
    print(metrics.agg(["mean","max"]).round(6).to_string())


    return scores


if __name__ == "__main__":
    base = run()
    alternate = run(200)
    np.testing.assert_array_equal(base.detailed_nm,alternate.detailed_nm)
    print("Changed choices", (base.simple_nm != alternate.simple_nm).sum())
    print("Largest change", abs(base.simple_nm - alternate.simple_nm).max())
