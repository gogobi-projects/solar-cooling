"""Frozen-rule transfer test. Change only the layer porosities and thicknesses."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from correlation import MODELS, climate, curve, energy, folder, sweep, window, wl
from unseen import TIMES, UNSEEN

KEYS = ["model", "site", "drying_h"]


def score(data):
    rules = pd.read_csv(folder/"predictions.csv").set_index(KEYS)
    assert rules.index.is_unique and len(rules) == 36
    rows = []
    for name, group in data.groupby("geometry"):
        table = group.pivot(index=KEYS, columns="radius_nm", values="kWh_m2")
        assert table.shape == (36, 25) and np.isfinite(table).all().all()
        result = rules.loc[table.index, ["rule", "time_only", "fixed"]].copy()
        result["geometry"] = name
        result["best_nm"] = table.idxmax(axis=1)
        for method in ("rule", "time_only", "fixed"):
            chosen = np.array([table.loc[key, r] for key, r in result[method].items()])
            result[method+"_loss_pct"] = 100*(1-chosen/table.max(axis=1))
        result["error_nm"] = abs(result.rule-result.best_nm)
        rows.append(result.reset_index())
    return pd.concat(rows, ignore_index=True)


def run():
    designs = pd.concat([pd.read_csv(folder/file, index_col=0)
                         for file in ("designs.csv", "challengers.csv")])
    sites = {s[:2]:climate(s) for s in UNSEEN}
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    frames = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in ("shared","limited"):
            x = designs.loc["wide"].to_numpy(copy=True)
            x[:4] = designs.loc[name].to_numpy()[:4]
            print(name, x, flush=True)
            jobs = [pool.submit(sweep, model, sites, weights, x, TIMES) for model in MODELS]
            frame = pd.DataFrame([row for job in jobs for row in job.result()],
                                 columns=["model","site","radius_nm","drying_h","kWh_m2","solar_fill"])
            frame["geometry"] = name
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == 1800
    results = score(data)
    print(results.groupby("geometry")[["error_nm","rule_loss_pct","fixed_loss_pct",
                                      "time_only_loss_pct"]].agg(["mean","max"]).to_string())
    data.to_csv(folder/"architecture.csv", index=False)
    results.to_csv(folder/"architecture_scores.csv", index=False)


if __name__ == "__main__":
    run()
