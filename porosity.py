"""Optical screening of porous silica. Run with NumPy 2+ and SciPy."""
import csv

import numpy as np
from scipy.optimize import minimize

from optics import film, folder, magnesium_fluoride, metrics, validate

ANGLES = (0, 30, 45, 60)
SILICA = film("SiO2")
PROFILES = {
    "MgF2": None,
    "single": (0.5,),
    "graded": (0.65, 0.25),
    "three": (0.65, 0.45, 0.2),
    "mirror": (0.65, 0, 0.65, 0),
}


def porous(void, filled):
    """Lorentz-Lorenz mixing. Water is a lossless index perturbation only."""
    silica = (SILICA**2 - 1) / (SILICA**2 + 2)
    water = (1.33**2 - 1) / (1.33**2 + 2)
    mixed = (1 - void)*silica + void*filled*water
    return np.sqrt((1 + 2*mixed)/(1 - mixed))


def materials(profile, filled):
    if profile is None:
        return [magnesium_fluoride()]
    return [porous(void, filled) for void in profile]


def evaluate(indices, thickness, angles=ANGLES):
    stack = list(zip(indices, thickness, strict=True))
    return np.mean([metrics(stack, angle, 0) for angle in angles], axis=0)


def fit(profile):
    indices = materials(profile, 0)
    count = len(indices)

    def objective(d):
        photons, ir, _ = evaluate(indices, d)
        # Retain the original optimistic cooling credit for the mirror.
        return -photons - (0.014*ir if profile == PROFILES["mirror"] else 0)

    starts = [[d]*count for d in (70, 130, 250)]
    fits = [minimize(objective, x, method="L-BFGS-B", bounds=[(30, 300)]*count)
            for x in starts]
    return min((result for result in fits if result.success), key=lambda r: r.fun).x


def run():
    validate()
    np.testing.assert_allclose(porous(0, 0), SILICA)
    np.testing.assert_allclose(porous(1, 0), 1)
    np.testing.assert_allclose(porous(1, 1), 1.33)
    rng = np.random.default_rng(811)
    errors = rng.uniform(-.03, .03, (1000, 1)) + rng.normal(0, .01, (1000, 4))
    rows = []
    for name, profile in PROFILES.items():
        d = fit(profile)
        print(name, d.round(3), flush=True)
        for fill in (0, .25, .5, .75, 1):
            indices = materials(profile, fill)
            for angle in range(0, 76, 5):
                values = metrics(list(zip(indices, d)), angle, 0)
                rows.append([name, fill, "angle", angle, *values, *d, *([""]*(4-len(d)))])
            if fill == 0:
                for sample, error in enumerate(errors):
                    values = evaluate(indices, d*(1 + error[:len(d)]))
                    rows.append([name, fill, "draw", sample, *values, *d, *([""]*(4-len(d)))])
    with (folder / "porosity.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["design", "pore_fill", "test", "angle_deg_or_draw", "transmission_pct",
                         "ir_reflected_W_m2", "film_absorption_W_m2", "nominal_1_nm",
                         "nominal_2_nm", "nominal_3_nm", "nominal_4_nm"])
        writer.writerows(rows)


if __name__ == "__main__":
    run()
