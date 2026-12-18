"""Four-layer exploratory search, followed by full-resolution checks."""
import csv
import numpy as np
from scipy.optimize import differential_evolution
import optics as model


def search():
    low, high = model.film("SiO2"), model.film("TiO2")
    mg = model.magnesium_fluoride()
    angles = (0, 30, 45, 60)
    controls = {a: model.metrics([(mg, 133)], a, 0) for a in angles}
    # Integrate the full spectrum into bins before sampling the optical response.
    wavelengths = model.wl
    grid = np.arange(350, 2496, 15)
    indices = np.searchsorted(wavelengths, grid)
    widths = np.gradient(wavelengths)
    bins = np.searchsorted((grid[1:]+grid[:-1])/2, wavelengths)
    weights = model.sun * widths
    photons = np.bincount(bins, weights*wavelengths*(wavelengths <= 1100))
    infrared = np.bincount(bins, weights*(wavelengths >= 1205))
    coarse = [n[indices] for n in (low, high, low, high)]
    def objective(d):
        scores = []
        for angle in angles:
            r, t = model.optics(list(zip(coarse, d)), angle, wavelengths[indices])
            # Optimistic screening proxy: credit all additional IR reflection.
            scores.append(100*(t @ photons)/photons.sum() + .014*(r @ infrared))
        return -np.mean(scores)

    fit = differential_evolution(objective, [(30, 300)]*4, seed=811, popsize=10, maxiter=65, tol=1e-6)
    print("SiO2/TiO2 twice, nm:", fit.x)
    rows = []
    stack = list(zip([low, high, low, high], fit.x))
    for angle in angles:
        for bias in (-3, 0, 3):
            result = model.metrics(stack, angle, bias)
            delta = np.subtract(result, controls[angle])
            rows.append([angle, bias, *fit.x, *delta])
    with (model.folder / "search.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["angle_deg", "bias_pct", "L1_nm", "H1_nm", "L2_nm", "H2_nm",
                         "delta_photons_pp", "delta_IR_W_m2", "delta_absorption_W_m2"])
        writer.writerows(rows)
    print("Mean changes versus nominal MgF2:", np.mean(rows, axis=0)[-3:])


if __name__ == "__main__":
    search()
