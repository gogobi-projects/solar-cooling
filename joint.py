"""Search for simultaneous photon and heat improvements vs a matched MgF2 film."""
import csv

import numpy as np
from scipy.optimize import differential_evolution

from optics import folder, optics, sun, validate, wl
from porosity import ANGLES, materials

# Trapezoid weights on the native ASTM grid. Keep the two bands separate.
energy = sun * np.gradient(wl)
energy[[0, -1]] *= .5
photons = energy * wl * (wl <= 1100)
photons /= photons.sum()
infrared = energy * (wl > 1100)


def grid(step):
    indices = np.arange(0, len(wl), step)
    bins = np.searchsorted((wl[indices][1:] + wl[indices][:-1])/2, wl)
    weights = np.stack([np.bincount(bins, w) for w in (photons, energy, infrared)])
    return indices, weights


def response(indices, thickness, angles, mesh):
    points, weights = mesh
    layers = list(zip(indices, thickness, strict=True))
    results = []
    for angle in angles:
        r, t = optics(layers, angle, wl[points])
        results.append([weights[0] @ t, weights[1] @ (1-r), weights[2] @ t])
    return np.mean(results, axis=0)


def differences(candidate, control):
    current, absorbed, ir = candidate - control
    # 200 W/m² at unit photon transmission. Film absorption always heats the module.
    # Positive relief means less heat. Both cases include increased useful-band heat.
    relief = 200*current - absorbed
    return np.array([100*current, relief + 0.5*ir, relief])


def optimize(profile):
    mesh = grid(12)
    points = mesh[0]
    def subset(p, fill):
        return [n[points] for n in materials(p, fill)]

    control = response(subset(None, 0), [133.493], ANGLES, mesh)
    states = [subset(profile, fill) for fill in (0, .5)]
    def objective(d):
        margins = []
        for indices in states:
            delta = differences(response(indices, d, ANGLES, mesh), control)
            margins.extend([delta[0], delta[1]/10])
        return -min(margins)

    result = differential_evolution(objective, [(30, 300)]*len(profile),
                                    seed=811, popsize=6, maxiter=32, polish=False)
    return result.x


def run():
    validate()
    designs = {
        "MgF2": (None, [133.493]),
        "single": ((.5,), [159.815]),
        "graded": ((.65, .25), [160.682, 120.672]),
    }
    for name, profile in [("pair", (.65, .25)), ("six", (.65, 0)*3)]:
        designs[name] = profile, optimize(profile)
        print(name, designs[name][1], flush=True)
    mesh = grid(1)
    assert np.isclose(energy.sum(), np.trapezoid(sun, wl))
    held = (10, 20, 35, 50, 55, 65, 70)
    rows = []
    for group, angles in [("train", ANGLES), ("held", held)]:
        for bias in (-3, 0, 3):
            factor = 1 + bias/100
            reference = response(materials(None, 0), [133.493*factor], angles, mesh)
            for name, (profile, d) in designs.items():
                for fill in (0, .25, .5, .75, 1):
                    result = response(materials(profile, fill), np.array(d)*factor, angles, mesh)
                    delta = differences(result, reference)
                    rows.append([name, group, bias, fill, *delta, *d, *([""]*(6-len(d)))])
    with (folder / "joint.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["design", "angles", "bias_pct", "fill", "photon_delta_pp",
                         "heat_saved_half_W_m2", "heat_saved_full_W_m2",
                         *[f"layer_{i}_nm" for i in range(1, 7)]])
        writer.writerows(rows)


if __name__ == "__main__":
    run()
