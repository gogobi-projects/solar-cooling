"""Check the original baseline and the double-sided 520 nm drying response."""
import pandas as pd
import numpy as np
from climate import WATER, folder, mixture, pore_fill, wl
from optics import optics

data = pd.read_csv(folder/"transfer.csv")
assert len(data) == 45 and not data.duplicated(["site","scenario","design"]).any()
old = pd.read_csv(folder/"climate.csv").query(
    "design == 'graded' and median_radius_nm == 4 and thermal_coupling == .5")
baseline = data.query("design == 'original' and scenario == 'common'")
np.testing.assert_allclose(old.gain_pct, baseline.gain_pct, atol=1e-8)
print(data.groupby("scenario").grid_effect_pp.apply(lambda x: x.abs().max()))

# Nielsen et al., Sci Rep 4, 6595 (2014). Approximate double-sided glass
# at normal incidence with incoherent internal reflections, no bulk loss.
def transmission(depth, fill):
    n = mixture(.117, fill, WATER)
    r, t = optics([(n, depth)], 0)
    index = np.flatnonzero(wl == 520).item()
    assert abs(r[index]+t[index]-1) < 1e-8
    return t[index]**2/(1-r[index]**2)

fill = pore_fill(25, .8, 25, 4)
print("assumed wet fraction", fill)
for depth in (100, 120, 140):
    dry = transmission(depth, 0)
    print(depth, "nm, drying change pp", 100*(dry-transmission(depth, fill)))
