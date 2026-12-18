"""Fit the wider and restricted designs only on the initial three cities."""
import numpy as np
import pandas as pd
from climate import SITES, climate, curve, energy, folder, window, wl
from transfer import NAMES, compact_spectrum, fit, prepare

NEW = ["WA/Seattle-Tacoma.Intl.AP.727930","HI/Honolulu.Intl.AP.911820","CO/Denver.Intl.AP.725650","TX/Houston-Bush.Intercontinental.AP.722430"]


def run():
    weights = energy*wl*curve("Fig6_B_sim_enc.csv", 100)[window]
    weights /= weights.sum()
    mesh = compact_spectrum(weights)
    train = [prepare(climate(s), weights) for s in SITES]
    designs = {}
    for label, bounds in {
        "wide": ([.40, .05, 50, 50, 2, 15, 1.15], [.75, .40, 275, 275, 12, 80, 1.9]),
        "limited": ([.40, .05, 70, 60, 2, 20, 1.4], [.55, .40, 240, 240, 6, 50, 1.8]),
    }.items():
        designs[label] = fit(train, mesh, range(3), *map(np.array, bounds))
        print(label, designs[label], flush=True)
    for s in NEW:
        designs[s[:2]] = fit([prepare(climate(s), weights)], mesh, [0])
        print(s[:2], designs[s[:2]], flush=True)
    pd.DataFrame.from_dict(designs, orient="index", columns=NAMES).to_csv(folder/"challengers.csv")


if __name__ == "__main__":
    run()
