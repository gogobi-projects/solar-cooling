"""Exploratory follow-up using new angles and a paired thickness stress test."""
import csv

import numpy as np
from scipy.optimize import minimize

from joint import differences, folder, grid, materials, response

profile = (.65, 0)*3
training = (0, 20, 40, 55, 70)
fresh = (7, 17, 27, 37, 47, 57, 67)


def refine(start):
    mesh = grid(6)
    def sampled(p, fill):
        return [n[mesh[0]] for n in materials(p, fill)]
    control = response(sampled(None, 0), [133.493], training, mesh)
    states = [sampled(profile, fill) for fill in (0, .25, .5)]
    def objective(d):
        scores = []
        for layers in states:
            gain, half, full = differences(response(layers, d, training, mesh), control)
            scores.extend([gain, half/8, full/8])
        scores = np.array(scores)
        return np.logaddexp.reduce(-20*scores)/20
    fit = minimize(objective, start, bounds=[(30, 300)]*6, method="L-BFGS-B")
    print(fit.message, fit.x, fit.fun, flush=True)
    return fit.x


def run():
    with (folder / "joint.csv").open() as source:
        row = next(r for r in csv.DictReader(source) if r["design"] == "six")
    initial = np.array([float(row[f"layer_{i}_nm"]) for i in range(1, 7)])
    d = refine(initial)
    mesh = grid(1)
    rng = np.random.default_rng(812)
    errors = rng.uniform(-.03, .03, (100, 1)) + rng.normal(0, .01, (100, 6))
    rows = []
    states = [(fill, materials(profile, fill)) for fill in (0, .25, .5, .75, 1)]
    control = materials(None, 0)
    for sample, error in enumerate(np.vstack([np.zeros(6), errors])):
        reference = response(control, [133.493*(1+error[0])], fresh, mesh)
        for fill, layers in states:
            delta = differences(response(layers, d*(1+error), fresh, mesh), reference)
            rows.append([sample, fill, *delta, *d])
    with (folder / "refined.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["sample", "fill", "photon_delta_pp", "heat_saved_half_W_m2",
                         "heat_saved_full_W_m2", *[f"nominal_{i}_nm" for i in range(1, 7)]])
        writer.writerows(rows)


if __name__ == "__main__":
    run()
