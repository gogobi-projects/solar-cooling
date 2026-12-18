"""Fixed-design DC yield sensitivity. Requires pvlib, NumPy 2+, SciPy, pandas."""
from io import BytesIO
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pvlib

from joint import energy, folder, photons
from optics import film, magnesium_fluoride, optics, wl, window
from perc_check import SOURCE, curve
from refine import profile
from water import mixture

WEATHER = SOURCE.rsplit("/", 1)[0] + "/princeton_1223393_40.33_-74.66_tmy-2024.csv"


def weather():
    with urlopen(WEATHER, timeout=60) as remote:
        data = pd.read_csv(BytesIO(remote.read()), skiprows=2)
    times = pd.to_datetime(data[["Year", "Month", "Day", "Hour", "Minute"]], utc=True)
    assert len(times) == 8760 and times.dt.strftime("%m%d%H").nunique() == 8760
    assert (data[["DNI", "DHI", "GHI", "Wind Speed"]] >= 0).all().all()
    pos = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(times), 40.33, -74.66)
    zenith = pos.apparent_zenith.to_numpy()
    assert np.median(abs(zenith - data["Solar Zenith Angle"])) < 1
    aoi = pvlib.irradiance.aoi(30, 180, zenith, pos.azimuth.to_numpy())
    poa = pvlib.irradiance.get_total_irradiance(
        30, 180, zenith, pos.azimuth.to_numpy(), data.DNI.to_numpy(),
        data.GHI.to_numpy(), data.DHI.to_numpy(), albedo=data["Surface Albedo"].to_numpy())
    beam = poa["poa_direct"]
    diffuse = poa["poa_diffuse"]
    np.testing.assert_allclose(beam + diffuse, poa["poa_global"])
    print("kWh/m2 beam and diffuse", beam.sum()/1000, diffuse.sum()/1000)
    return aoi, beam, diffuse, data.Temperature.to_numpy(), data["Wind Speed"].to_numpy()


def angular_table(stack, weights, step):
    angles = np.arange(0, 90, step)
    values = []
    for angle in angles:
        r, t = optics(stack, angle)
        # If half the transmitted IR escapes, film absorption still counts in full.
        full = energy @ (1-r)
        half = full - .5*((energy*(wl > 1100)) @ t)
        values.append([photons @ t, weights @ t, half/energy.sum(), full/energy.sum()])
    return np.r_[angles, 90], np.array(values + [[0]*4])


def hourly(stack, weights, sky, step):
    aoi, beam, diffuse, _, _ = sky
    angles, table = angular_table(stack, weights, step)
    # Hemispherical isotropic diffuse approximation including ground.
    distribution = np.sin(2*np.radians(angles))
    hemispheric = np.average(table, axis=0, weights=distribution)
    direct = np.array([np.interp(aoi, angles, column) for column in table.T])
    return direct*beam + hemispheric[:, None]*diffuse


def power(light, absorbed, sky, beta, factor):
    # Solve P=P25*(1-beta*(T-25)), T=air+(absorbed-P)/U simultaneously.
    air, wind = sky[3:]
    conductance = factor*(20 + 5*wind)
    p25 = .2*light
    dc = p25*(1-beta*(air-25 + absorbed/conductance))/(1-beta*p25/conductance)
    temperature = air + (absorbed-dc)/conductance
    np.testing.assert_allclose(dc, p25*(1-beta*(temperature-25)), atol=1e-10)
    assert np.all(dc >= 0) and np.all(dc <= absorbed + 1e-8)
    return dc, temperature


def run():
    sky = weather()
    water = film("H2O")
    eqe = curve("Fig6_B_sim_enc.csv", 100)[window]
    weights = energy*wl*eqe
    weights /= weights.sum()
    nominal = np.loadtxt(folder / "refined.csv", delimiter=",", skiprows=1)[0, 5:]
    control = [(magnesium_fluoride(), 133.493)]
    base = hourly(control, weights, sky, 1)
    designs = {"six": (profile, nominal), "single": ((.5,), [159.815]),
               "graded": ((.65,.25), [160.682,120.672])}
    rows = []
    for name, (voids, d) in designs.items():
        for fill in (0, .25, .5, .75, 1):
            stack = [(mixture(v, fill, water), depth) for v, depth in zip(voids, d, strict=True)]
            test = hourly(stack, weights, sky, 1)
            for i, spectrum in enumerate(("flat", "PERC")):
                for j, ir in enumerate((.5, 1), 2):
                    for beta, factor in ((.0035, 1), (.0025, 1.3), (.005, .7)):
                        ref, t0 = power(base[i], base[j], sky, beta, factor)
                        dc, t1 = power(test[i], test[j], sky, beta, factor)
                        fixed = .2*test[i]*(1-beta*(t0-25))
                        gain = 100*(dc.sum()/ref.sum()-1)
                        thermal = 100*(dc-fixed).sum()/ref.sum()
                        cooling = np.average(t0-t1, weights=ref)
                        rows.append([name, fill, spectrum, ir, beta, factor, ref.sum()/1000,
                                     dc.sum()/1000, gain, thermal, cooling])
    results = pd.DataFrame(rows, columns=["design","fill","response","IR_absorbed","beta",
        "conductance_scale","control_kWh_m2","candidate_kWh_m2","gain_pct","thermal_pp","cooling_K"])
    assert len(results) == 180 and not results.isna().any().any()
    results.to_csv(folder / "annual.csv", index=False)
    print(results.query("response == 'PERC' and IR_absorbed == .5 and conductance_scale == 1")
          [["design","fill","gain_pct","thermal_pp","cooling_K"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
