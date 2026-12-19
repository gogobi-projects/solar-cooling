"""Phoenix search and Las Vegas replay. Assumed uniform outer film removal."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from transfer import (SITES, climate, prepare, compact_spectrum, optical_grid, estimate,
                      LOW, HIGH, NAMES, curve, energy, folder, wl, window)
from wear import init_worker, state


def designs():
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    mesh = compact_spectrum(weights)
    site = prepare(climate(SITES[0]),weights)
    base = pd.read_csv(folder/"designs.csv",index_col=0).loc["AZ"].to_numpy()
    lo, span = LOW[:4], HIGH[:4]-LOW[:4]

    def fit(nodes, coeff):
        def loss(z):
            x = np.r_[lo+span*z,base[4:]]
            scores = []
            for d in nodes:
                y = x.copy()
                y[2] -= d
                scores.append(estimate(y,optical_grid(y,mesh),site))
            return -np.average(scores,weights=coeff)
        starts = [(base[:4]-lo)/span,[.75,.65,.85,.42]]
        trials = [minimize(loss,z,bounds=[(0,1)]*4,method="L-BFGS-B",
                           options={"ftol":1e-10}) for z in starts]
        best = min((t for t in trials if t.success),key=lambda t:t.fun)
        return np.r_[lo+span*best.x,base[4:]]

    clean = fit([0],[1])
    shift = clean.copy()
    shift[2] += 30
    assert shift[2] <= HIGH[2]
    return dict(clean=clean,shift=shift,optimized=fit(range(0,61,15),[1,4,2,4,1]))


def run():
    stacks = designs()
    print(stacks,flush=True)
    pd.DataFrame.from_dict(stacks,orient="index",columns=NAMES).to_csv(folder/"compensation_designs.csv")
    # Shifted and clean geometries coincide for the same remaining thickness.
    with ProcessPoolExecutor(max_workers=3,initializer=init_worker) as pool:
        tasks = {(name,d):pool.submit(state,stacks[name],d,True)
                 for name in ("clean","optimized")
                 for d in range(-30 if name=="clean" else 0,61,5)}
        daily = {f"{name}_{d}":job.result() for (name,d),job in tasks.items()}
    np.savez_compressed(folder/"compensation_daily.npz",**daily)


if __name__ == "__main__":
    run()
