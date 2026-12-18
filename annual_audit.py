"""Independent angular quadrature and energy-balance checks for annual.py."""
import numpy as np
import pandas as pd
import pvlib

from annual import (angular_table, curve, energy, film, folder, magnesium_fluoride,
                    mixture, power, profile, weather, window, wl)


def audit():
    results = pd.read_csv(folder / "annual.csv")
    keys = ["fill", "response", "IR_absorbed", "beta", "conductance_scale"]
    pairs = results.pivot(index=keys, columns="design", values="gain_pct")
    assert pairs.shape == (60, 3) and np.isfinite(pairs).all().all()
    print("graded minus six, percentage points")
    print((pairs.graded-pairs.six).groupby(level=0).agg(["min","max"]))
    print("PERC reference", results.query("response == 'PERC' and IR_absorbed == .5 and conductance_scale == 1").control_kWh_m2.unique())
    sky = weather()
    angles, beam, diffuse, air, wind = sky
    water = film("H2O")
    weights = energy*wl*curve("Fig6_B_sim_enc.csv", 100)[window]
    weights /= weights.sum()
    # Recover the exact ground term used by the isotropic transposition.
    from annual import WEATHER, BytesIO, urlopen
    with urlopen(WEATHER, timeout=60) as remote:
        data = pd.read_csv(BytesIO(remote.read()), skiprows=2)
    ground = data.GHI.to_numpy()*data["Surface Albedo"].to_numpy()*(1-np.cos(np.pi/6))/2
    assert np.all(ground <= diffuse + 1e-8)
    theta = np.arange(.0125, 90, .025)
    # Fraction of each ring around the panel normal below the horizon.
    below = np.arccos(np.clip(1/np.tan(np.radians(theta))/np.tan(np.pi/6), 0, 1))/np.pi
    ring = np.sin(2*np.radians(theta))
    np.testing.assert_allclose(np.average(below, weights=ring), (1-np.cos(np.pi/6))/2, atol=1e-5)

    def yield_for(stack, split):
        grid, table = angular_table(stack, weights, .25)
        channels = []
        for column in (1, 2):
            v = table[:,column]
            light = beam*np.interp(angles,grid,v)
            samples = np.interp(theta,grid,v)
            if split:
                light += ground*np.average(samples,weights=ring*below)
                light += (diffuse-ground)*np.average(samples,weights=ring*(1-below))
            else:
                light += diffuse*np.average(samples,weights=ring)
            channels.append(light)
        dc, temp = power(*channels, sky, .0035, 1)
        np.testing.assert_allclose((temp-air)*(20+5*wind)+dc, channels[1], atol=1e-9)
        return dc.sum()/1000

    d = np.loadtxt(folder / "refined.csv", delimiter=",", skiprows=1)[0,5:]
    base = results.query("response == 'PERC' and IR_absorbed == .5 and conductance_scale == 1")
    rows = []
    for split in (False, True):
        ref = yield_for([(magnesium_fluoride(),133.493)],split)
        for row in base.itertuples():
            voids, depths = {"six":(profile,d), "graded":((.65,.25),[160.682,120.672]),
                             "single":((.5,),[159.815])}[row.design]
            stack = [(mixture(v,row.fill,water),z) for v,z in zip(voids,depths,strict=True)]
            gain = 100*(yield_for(stack,split)/ref-1)
            rows.append([row.design,row.fill,split,row.gain_pct,gain,gain-row.gain_pct])
    check = pd.DataFrame(rows,columns=["design","fill","split","base_pct","audit_pct","change_pp"])
    print(check.groupby("split").change_pp.agg(["min","max"]))
    print(check.query("split and fill == .25"))
    assert check[~check.split].change_pp.abs().max() < .02
    check.to_csv(folder / "annual_audit.csv",index=False)
    print("pvlib", pvlib.__version__)


if __name__ == "__main__":
    audit()
