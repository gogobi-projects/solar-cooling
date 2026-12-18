"""Screen thin films on semi-infinite glass. Requires NumPy 2+."""
import csv
from io import StringIO

import numpy as np

from screen import flux, folder, wavelength

window = (wavelength >= 350) & (wavelength <= 2495)
wl = wavelength[window]
sun = flux[window]


def film(name):
    table = (folder / f"{name}.yml").read_text(encoding="utf8").split("data: |")[1]
    rows = [line for line in table.splitlines() if line.startswith("        ")]
    x, n, k = np.loadtxt(StringIO("\n".join(rows)), unpack=True)
    x *= 1000
    assert x.min() <= wl.min() and x.max() >= wl.max() and np.all(np.diff(x) > 0)
    return np.interp(wl, x, n + 1j * k)


def magnesium_fluoride():
    # Dodge (1984), ordinary ray, wavelengths in micrometres.
    square = (wl / 1000)**2
    terms = [(0.48755108, 0.04338408), (0.39875031, 0.09461442), (2.3120353, 23.793604)]
    return np.sqrt(1 + sum(a * square / (square - b*b) for a, b in terms))


def optics(layers, angle, wavelengths=wl):
    """Unpolarized power R and T via characteristic matrices, air to glass."""
    sine = np.sin(np.radians(angle))
    result = np.zeros((2, wavelengths.size))
    for p_wave in (False, True):
        def admittance(index):
            normal = np.sqrt(index**2 - sine**2)
            return index**2 / normal if p_wave else normal

        air, glass = admittance(1), admittance(1.52)
        electric, magnetic = 1, glass
        for index, thickness in reversed(layers):
            phase = 2 * np.pi * thickness * np.sqrt(index**2 - sine**2) / wavelengths
            c, s = np.cos(phase), -1j * np.sin(phase)
            y = admittance(index)
            electric, magnetic = c*electric + s*magnetic/y, s*y*electric + c*magnetic
        denom = air*electric + magnetic
        result[0] += abs((air*electric - magnetic)/denom)**2 / 2
        result[1] += glass/air * abs(2*air/denom)**2 / 2
    assert np.isfinite(result).all() and result.sum(axis=0).max() <= 1 + 1e-9
    return result


def validate():
    for angle in (0, 30, 45, 60):
        r, t = optics([], angle)
        np.testing.assert_allclose(r + t, 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(optics([(2.4, 0)], angle), [r, t], atol=1e-12)
    np.testing.assert_allclose(optics([], 0)[0], (0.52/2.52)**2)
    match = np.sqrt(1.52)
    r, t = optics([(match, 550/(4*match))], 0)
    assert r[wl == 550].item() < 1e-20
    np.testing.assert_allclose(r+t, 1, atol=1e-12, rtol=0)


def metrics(layers, angle, bias):
    r, t = optics([(n, d*(1+bias/100)) for n, d in layers], angle)
    useful = wl <= 1100
    infrared = wl >= 1205
    photons = sun[useful]*wl[useful]
    throughput = np.trapezoid(photons*t[useful], wl[useful]) / np.trapezoid(photons, wl[useful])
    reflected = np.trapezoid(sun[infrared]*r[infrared], wl[infrared])
    absorbed = np.trapezoid(sun*(1-r-t), wl)
    return 100*throughput, reflected, absorbed


def run():
    validate()
    low, high, mg = film("SiO2"), film("TiO2"), magnesium_fluoride()
    angles = (0, 30, 45, 60)
    def score(d):
        return np.mean([metrics([(mg, d)], angle, 0)[0] for angle in angles])

    best = max(range(60, 161), key=score)
    designs = [("glass", []), ("MgF2", [(mg, best)])]
    for center in range(1400, 1751, 25):
        for order, pair in [("LH", (low, high)), ("HL", (high, low))]:
            layers = [(n, center/(4*np.interp(center, wl, n.real))) for n in pair]
            for pairs in (2, 4, 6):
                stack = layers * pairs
                if sum(d for _, d in stack) <= 2000 and max(d for _, d in stack) <= 300:
                    designs.append((f"{order}_{pairs}pairs_{center}", stack))
    rows = []
    for name, stack in designs:
        for angle in angles:
            for bias in (-3, 0, 3):
                rows.append([name, angle, bias, sum(d for _, d in stack), *metrics(stack, angle, bias)])
    with (folder / "optics.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["design", "angle_deg", "bias_pct", "nominal_nm", "photons_transmitted_pct",
                         "ir_reflected_W_m2", "film_absorption_W_m2"])
        writer.writerows(rows)
    print(len(designs), "designs including controls;", len(rows), "cases; MgF2 nm:", best)


if __name__ == "__main__":
    run()

