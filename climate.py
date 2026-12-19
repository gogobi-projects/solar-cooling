"""Cross-climate sensitivity to equilibrium pore filling, not field validation."""
from io import StringIO
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pvlib
from scipy.optimize import minimize
from scipy.special import ndtr

from annual import angular_table, curve, energy, film, folder, magnesium_fluoride, power, window, wl
from water import mixture

SITES = ["AZ/Phoenix-Sky.Harbor.Intl.AP.722780","FL/Miami.Intl.AP.722020","MN/Minneapolis-St.Paul.Intl.AP.726580"]
ROOT = "https://energyplus-weather.s3.amazonaws.com/north_and_central_america_wmo_region_4/USA/"
WATER = film("H2O")


def climate(site):
    state, station = site.split("/")
    name = f"USA_{state}_{station}_TMY3"
    with urlopen(f"{ROOT}{state}/{name}/{name}.epw", timeout=60) as remote:
        data, meta = pvlib.iotools.read_epw(StringIO(remote.read().decode("latin1")), coerce_year=2001)
    assert len(data) == 8760 and data.index.is_unique
    for c, low, high in [("relative_humidity", 0, 100), ("temp_air", -70, 60),
                         ("wind_speed", 0, 70), ("ghi", 0, 1500), ("dni", 0, 1500), ("dhi", 0, 1500)]:
        assert data[c].between(low, high).all(), (site, c, data[c].max())
    # EPW irradiance integrates the hour beginning at the pvlib timestamp.
    times = data.index + pd.Timedelta(minutes=30)
    pos = pvlib.solarposition.get_solarposition(times, meta["latitude"], meta["longitude"])
    zen, az = pos.apparent_zenith.to_numpy(), pos.azimuth.to_numpy()
    aoi = pvlib.irradiance.aoi(30, 180, zen, az)
    poa = pvlib.irradiance.get_total_irradiance(
        30, 180, zen, az, data.dni.to_numpy(), data.ghi.to_numpy(), data.dhi.to_numpy(), albedo=.2)
    sky = (aoi, poa["poa_direct"], poa["poa_diffuse"], data.temp_air.to_numpy(), data.wind_speed.to_numpy())
    assert np.isfinite(sky).all()
    return sky, poa["poa_ground_diffuse"], data.relative_humidity.to_numpy()/100


def illumination(stack, weights, site, step=1):
    angles, table = angular_table(stack, weights, step)
    return project(angles, table, site)


def project(angles, table, site):
    sky, ground, _ = site
    aoi, beam, diffuse = sky[:3]
    theta = np.arange(.025, 90, .05)
    ring = np.sin(2*np.radians(theta))
    below = np.arccos(np.clip(1/np.tan(np.radians(theta))/np.tan(np.pi/6), 0, 1))/np.pi
    assert abs(np.average(below, weights=ring)-(1-np.cos(np.pi/6))/2) < 1e-5
    channels = []
    for col in (1, 2):
        values = table[:, col]
        samples = np.interp(theta, angles, values)
        light = beam*np.interp(aoi, angles, values)
        light += ground*np.average(samples, weights=ring*below)
        light += (diffuse-ground)*np.average(samples, weights=ring*(1-below))
        channels.append(light)
    return np.array(channels)


def pore_fill(air, rh, surface, radius, contact=27, spread=1.5):
    # Saturation pressure ratio via Magnus approximation; Kelvin threshold in nm.
    def vapor(t):
        return np.exp(17.625*t/(243.04+t))
    local = np.clip(rh*vapor(air)/vapor(surface), 1e-9, 1-1e-9)
    kelvin = -2*.072*18e-6*np.cos(np.radians(contact))*1e9/(8.314*(surface+273.15)*np.log(local))
    # Assumed volume-weighted lognormal pore radii, default geometric SD 1.5.
    return ndtr(np.log(kelvin/radius)/np.log(spread))


def simulate(table, site, radius, coupling, contact=27, spread=1.5, retention=None, hourly=False):
    sky, _, rh = site
    air = sky[3]
    surface = air.copy()
    hours = np.arange(len(air))
    for _ in range(40):
        fill = pore_fill(air, rh, surface, radius, contact, spread) if radius else np.zeros_like(air)
        if retention is not None:
            fill = retention(fill)
        position = fill*(len(table)-1)
        left = np.minimum(position.astype(int), len(table)-2)
        solar = table[left, :, hours] + (position-left)[:, None]*(
            table[left+1, :, hours]-table[left, :, hours])
        dc, temp = power(*solar.T, sky, .0035, 1)
        target = air + coupling*(temp-air)
        if np.max(abs(target-surface)) < 1e-5:
            if hourly:
                return dc, fill
            return dc.sum()/1000, np.average(fill, weights=sky[1]+sky[2])
        surface = (surface+target)/2
    raise RuntimeError("Moisture iteration failed")


def run():
    assert .45 < pore_fill(25, .8, 25, 4) < .6
    weights = energy*wl*curve("Fig6_B_sim_enc.csv", 100)[window]
    weights /= weights.sum()
    sites = [climate(s) for s in SITES]
    def loss(x):
        # Fit only to dry Phoenix. Use transformed porosity for scaling.
        stack = [(mixture(x[0]/100, 0, WATER), x[1])]
        solar = illumination(stack, weights, sites[0], 3)
        return -power(*solar, sites[0][0], .0035, 1)[0].sum()/1000
    best = minimize(loss, [50, 155], bounds=[(10, 65), (50, 260)], method="L-BFGS-B")
    assert best.success
    print("Phoenix single porosity percent and nm", best.x, flush=True)
    designs = {"single": [(best.x[0]/100, best.x[1])],
               "graded": [(.65, 160.682), (.25, 120.672)]}
    rows = []
    for code, site in zip(SITES, sites):
        base = illumination([(magnesium_fluoride(), 133.493)], weights, site)
        ref = power(*base, site[0], .0035, 1)[0].sum()/1000
        for name, layers in designs.items():
            table = np.array([illumination([(mixture(v, f, WATER), d) for v,d in layers],
                                           weights, site) for f in np.linspace(0, 1, 21)])
            for radius in (0, 2, 4, 8):
                for coupling in ((0, .5, 1) if radius else (0,)):
                    dc, fill = simulate(table, site, radius, coupling)
                    coarse = simulate(table[::2], site, radius, coupling)[0]
                    rows.append([code[:2], name, radius, coupling, fill, ref, dc,
                                 100*(dc/ref-1), 100*(dc-coarse)/ref, layers[0][0], layers[0][1]])
    result = pd.DataFrame(rows, columns=["state","design","median_radius_nm","thermal_coupling",
        "solar_weighted_fill","reference_kWh_m2","yield_kWh_m2","gain_pct","grid_change_pp",
        "outer_porosity","outer_nm"])
    assert len(result) == 60 and np.isfinite(result.select_dtypes("number")).all().all()
    print("max fill grid effect", result.grid_change_pp.abs().max())
    print(result.query("median_radius_nm == 4 and thermal_coupling == 1").iloc[:, :8].round(4))
    result.to_csv(folder / "climate.csv", index=False)


if __name__ == "__main__":
    run()
