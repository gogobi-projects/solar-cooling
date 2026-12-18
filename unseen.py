"""Evaluate a fixed set of unseen cities and drying times with the full model."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from correlation import MODELS, climate, curve, energy, folder, sweep, window, wl

UNSEEN = ["AK/Anchorage.Intl.AP.702730","NV/Las.Vegas-McCarran.Intl.AP.723860","MA/Boston-Logan.Intl.AP.725090"]
TIMES = (0, 3, 9, 12)


def run():
    x = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    sites = {s[:2]: climate(s) for s in UNSEEN}
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(sweep, name, sites, weights, x, TIMES) for name in MODELS]
        rows = [row for job in jobs for row in job.result()]
    data = pd.DataFrame(rows, columns=["model","site","radius_nm","drying_h","kWh_m2","solar_fill"])
    assert len(data)==900 and np.isfinite(data.iloc[:,2:]).all().all()
    data.to_csv(folder/"unseen.csv",index=False)


if __name__ == "__main__":
    run()
