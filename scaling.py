"""Fit only to correlation.csv. Predict from weather before opening unseen.csv."""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from climate import SITES, climate, curve, energy, folder, illumination, magnesium_fluoride, pore_fill, power, window, wl
from correlation import MODELS, NEW, retained
from unseen import TIMES, UNSEEN

RADII = np.arange(2,14.01,.5)
TRAIN = (0,1,6,12)


def features(station, times, weights, x, site=None, radii=RADII):
    if site is None:
        site = climate(station)
    sky, _, rh = site
    light = illumination([(magnesium_fluoride(),133.493)], weights, site)
    dc, temp = power(*light, sky, .0035, 1)
    air = sky[3]
    surface = (air+temp)/2
    counts = dc/dc.sum()
    result = {}
    for tau in times:
        rows = []
        for radius in radii:
            fill = pore_fill(air,rh,surface,radius,*x[5:])
            if tau:
                fill = retained(fill,tau)
            rows.append([(radius/10)**3, counts@fill, counts@(fill**2)])
        result[station[:2],tau] = np.array(rows)
    return result


def center(values):
    return values-values.mean(axis=0)


def matrix(filename):
    return pd.read_csv(folder/filename).pivot(
        index=["model","site","drying_h"], columns="radius_nm",values="kWh_m2")


def predict():
    data = matrix("correlation.csv")
    x = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    train, test = {}, {}
    for s in SITES+NEW:
        train.update(features(s,TRAIN,weights,x))
    for s in UNSEEN:
        test.update(features(s,TIMES,weights,x))
    assert not {k[0] for k in train}.intersection(k[0] for k in test)
    penalties = 100*(1-data.div(data.max(axis=1),axis=0))
    simple = penalties.groupby("drying_h").mean()
    rows = []
    for model in MODELS:
        y = np.concatenate([center(penalties.loc[(model,site,tau)].to_numpy())
                            for site,tau in train])
        coefficients, _ = nnls(np.vstack([center(block) for block in train.values()]), y)
        print(model, coefficients)
        for (site,tau), block in test.items():
            rule = RADII[np.argmin(block@coefficients)]
            by_time = RADII[np.argmin([np.interp(tau, TRAIN, simple[r]) for r in RADII])]
            rows.append([model,site,tau,rule,by_time,6.5,*coefficients])
    predictions = pd.DataFrame(rows,columns=["model","site","drying_h","rule","time_only","fixed",
                                             "cubic","linear_fill","quadratic_fill"])
    predictions.to_csv(folder/"predictions.csv",index=False)


def score():
    predictions = pd.read_csv(folder/"predictions.csv")
    test = matrix("unseen.csv")
    assert test.shape == (36,25) and np.isfinite(test).all().all()
    indexed = predictions.set_index(["model","site","drying_h"]).loc[test.index].copy()
    indexed["best"] = test.idxmax(axis=1)
    for method in ("rule","time_only","fixed"):
        chosen = np.array([test.loc[key,r] for key,r in indexed[method].items()])
        indexed[method+"_loss_pct"] = 100*(1-chosen/test.max(axis=1))
        print(method,"MAE nm",abs(indexed[method]-indexed.best).mean(),
              "mean/worst %",indexed[method+"_loss_pct"].agg(["mean","max"]).to_list())
    print(indexed.groupby("site")[["rule_loss_pct","time_only_loss_pct","fixed_loss_pct"]].mean())
    indexed.to_csv(folder/"prediction_scores.csv")


if __name__ == "__main__":
    predict()
    score()
