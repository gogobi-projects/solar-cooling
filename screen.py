"""Exploratory spectral budget. Run with Python and NumPy >= 2.0."""
import csv
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
wavelength, flux = np.loadtxt(folder / "ASTMG173.csv", delimiter=",", skiprows=2,
                              usecols=(0, 2), unpack=True)
assert np.all(np.diff(wavelength) > 0)
assert 999 < np.trapezoid(flux, wavelength) < 1002
infrared = wavelength >= 1100
usable = (wavelength >= 350) & (wavelength <= 1100)
photons = flux[usable] * wavelength[usable]  # hc cancels in the ratio


def budget(edge, angle, bias, heat_fraction=0.5, conductance=25):
    # Approximate interference-filter shift, not a multilayer solution.
    cosine = np.cos(np.radians(angle))
    shift = np.sqrt(1 - (np.sin(np.radians(angle)) / 1.8)**2)
    onset = edge * (1 + bias) * shift
    reflection = 0.8 / (1 + np.exp((onset - wavelength) / 10))
    loss = np.trapezoid(photons * reflection[usable], wavelength[usable])
    loss /= np.trapezoid(photons, wavelength[usable])
    rejected = np.trapezoid((flux * reflection)[infrared], wavelength[infrared])
    cooling = rejected * cosine * heat_fraction / conductance
    gain = (1 - loss) * (1 + 0.0035 * cooling) - 1
    return onset, 100 * loss, cooling, 100 * gain


if __name__ == "__main__":
    with (folder / "screen.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["edge_nm", "angle_deg", "thickness_bias_pct", "effective_edge_nm",
                         "photon_loss_pct", "cooling_K", "relative_power_change_pct"])
        for edge in range(1100, 1401, 5):
            for angle in (0, 30, 45, 60):
                for bias in range(-5, 6):
                    values = budget(edge, angle, bias / 100)
                    writer.writerow([edge, angle, bias, *values])
    for angle in (0, 45, 60):
        for bias in (-0.03, 0, 0.03):
            print(1250, angle, bias, np.round(budget(1250, angle, bias), 4))
