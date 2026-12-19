"""Frozen-design water sensitivity analysis. Run after refine.py."""
import csv

import numpy as np

from joint import differences, folder, grid, materials, response
from optics import film, wl
from porosity import SILICA, porous
from refine import fresh, profile


def mixture(void, fill, water, host=SILICA):
    solid = (host**2 - 1) / (host**2 + 2)
    liquid = (water**2 - 1) / (water**2 + 2)
    polar = (1 - void)*solid + void*fill*liquid
    return np.sqrt((1 + 2*polar)/(1 - polar))


def run():
    water = film("H2O")
    assert np.all(water.imag >= 0) and 1.32 < water.real[wl == 550].item() < 1.35
    np.testing.assert_allclose(mixture(1, 1, water), water)
    np.testing.assert_allclose(mixture(.65, .25, 1.33), porous(.65, .25))
    baseline = np.loadtxt(folder / "refined.csv", delimiter=",", skiprows=1)
    assert baseline.shape == (505, 11)
    d = baseline[0, 5:]
    assert np.all(baseline[:, 5:] == d)
    mesh = grid(1)
    rng = np.random.default_rng(812)
    errors = rng.uniform(-.03, .03, (100, 1)) + rng.normal(0, .01, (100, 6))
    fills = (0, .25, .5, .75, 1)
    variants = {"dispersion": water.real, "complex": water}
    states = {(name, fill): [mixture(v, fill, index) for v in profile]
              for name, index in variants.items() for fill in fills}
    control = materials(None, 0)
    rows, angles, weighted = [], [], []
    cosine = np.cos(np.radians(fresh))
    for sample, error in enumerate(np.vstack([np.zeros(6), errors])):
        ref_d = [133.493*(1 + error[0])]
        ref = response(control, ref_d, fresh, mesh)
        controls = [response(control, ref_d, [a], mesh) for a in fresh]
        actual = d*(1 + error)
        for j, fill in enumerate(fills):
            old = baseline[5*sample + j]
            assert tuple(old[:2]) == (sample, fill)
            if sample == 0 or fill == 0:
                original = differences(response(materials(profile, fill), actual, fresh, mesh), ref)
                np.testing.assert_allclose(original, old[2:5], atol=1e-9)
            rows.append([sample, fill, "constant", *old[2:5]])
            for name in variants:
                layers = states[name, fill]
                delta = differences(response(layers, actual, fresh, mesh), ref)
                if fill == 0:
                    np.testing.assert_allclose(delta, old[2:5], atol=1e-9)
                rows.append([sample, fill, name, *delta])
                if name == "complex":
                    individual = []
                    for angle, reference in zip(fresh, controls):
                        value = response(layers, actual, [angle], mesh)
                        individual.append(differences(value, reference))
                        if sample == 0:
                            angles.append([fill, angle, *individual[-1]])
                    np.testing.assert_allclose(np.mean(individual, axis=0), delta, atol=1e-9)
                    weighted.append([sample, fill, *np.average(individual, axis=0, weights=cosine)])
    metrics = ["photon_delta_pp", "heat_saved_half_W_m2", "heat_saved_full_W_m2"]
    for filename, fields, data in [
        ("water.csv", ["sample", "fill", "model"], rows),
        ("water_cosine.csv", ["sample", "fill"], weighted),
        ("water_angles.csv", ["fill", "angle_deg"], angles),
    ]:
        with (folder / filename).open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(fields + metrics)
            writer.writerows(data)


if __name__ == "__main__":
    run()
