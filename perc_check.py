"""Compare the pilot with published simulated silicon PERC curves."""
from io import BytesIO
from urllib.request import urlopen

import numpy as np

from screen import budget, flux, folder, wavelength

SOURCE = (
    "https://raw.githubusercontent.com/HZBSolarOptics/pv_tandem/"
    "cafb1f8e6527f5bd2f6ec910ec7a8cd62ef5956e/examples/thermal/data_thermal/"
    "SEMSC_Subedi_ea_PERC_UVVisNIR_sim_2020_"
)


def curve(filename, scale):
    with urlopen(SOURCE + filename, timeout=30) as response:
        data = BytesIO(response.read())
    x, y = np.loadtxt(data, delimiter=",", skiprows=3, usecols=(0, 1), unpack=True)
    y = y / scale
    if not (np.all(np.diff(x) > 0) and np.all((y >= 0) & (y <= 1))):
        raise ValueError(f"Invalid curve in {filename}")
    return np.interp(wavelength, x, y, left=0, right=0)


def gain(loss, cooling):
    return 100 * ((1 - loss) * (1 + 0.0035 * cooling) - 1)


def run():
    eqe = curve("Fig6_B_sim_enc.csv", 100)
    reflectance = curve("Fig5b_sim.csv", 1)
    current = flux * wavelength * eqe
    total = np.trapezoid(current, wavelength)
    # Avoid overlap with the EQE tail and stay inside the reflectance data.
    band = (wavelength >= 1205) & (wavelength <= 2495)
    absorbed = flux[band] * (1 - reflectance[band])
    rows = []
    for edge in range(1100, 1401, 5):
        for angle in (0, 30, 45, 60):
            for bias in range(-5, 6):
                onset, _, cooling, original = budget(edge, angle, bias / 100)
                rejection = 0.8 / (1 + np.exp((onset - wavelength) / 10))
                loss = np.trapezoid(current * rejection, wavelength) / total
                avoided = np.trapezoid(absorbed * rejection[band], wavelength[band])
                revised = avoided * np.cos(np.radians(angle)) / 25
                rows.append((edge, angle, bias, original, gain(loss, cooling),
                             gain(loss, revised), revised))
    assert len(rows) == 2684 and np.isfinite(rows).all()
    header = "edge_nm,angle_deg,bias_pct,pilot_gain_pct,eqe_only_gain_pct,perc_gain_pct,perc_cooling_K"
    np.savetxt(folder / "perc_results.csv", rows, delimiter=",", header=header,
               comments="", fmt=["%d"] * 3 + ["%.9f"] * 4)


if __name__ == "__main__":
    run()
