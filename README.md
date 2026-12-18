# Solar cooling and nanoporous silica coatings

How much annual DC energy does a solar module lose if the coating's median pore radius is chosen with a simple rule? This repository compares that rule with an hourly simulation of a two-layer silica coating on glass.

The model combines thin-film optics, a Kelvin condensation threshold, an assumed drying time and three scattering approximations. The prediction rule balances a cubic radius term against two measures of water filling. Its coefficients were fit on seven typical weather years, one per city. The test cities are Anchorage, Boston and Las Vegas.

## Interpreting the results

The test compares 25 radii from 2 to 14 nm in 0.5 nm steps. Each of the 36 test conditions combines a city, a scattering model and a drying time. A penalty of 0.01% means one part in 10,000 of simulated annual DC energy relative to the best radius on that grid. All radii share the same weather within each comparison.

On the original geometry the rule selected the highest-yielding grid point in 29 of 36 cases. The 6.5 nm fixed baseline lost only 0.009% on average. This small margin matters when judging whether a more elaborate rule is worth using.

| Geometry | Outer / inner porosity | Outer / inner thickness (nm) |
| --- | --- | --- |
| wide (training geometry) | 75% / 30.7% | 204.6 / 134.6 |
| shared | 65% / 22.3% | 178.8 / 122.2 |
| limited | 55% / 14.4% | 162.8 / 110.6 |

The geometry test changes only those four parameters. It preserves the 80° contact angle, geometric standard deviation of 1.15 and frozen predictions. The new geometries reuse the same three test cities. Files with exact parameters are [designs.csv](designs.csv) and [challengers.csv](challengers.csv).

Across the two additional geometries, the rule picked the exact grid maximum in 48 of 72 cases and came within 0.5 nm in 70. Mean energy penalties were 0.000064% for shared and 0.000243% for limited. The fixed 6.5 nm choice beat the rule in three cases. See [scores](architecture_scores.csv) and [full sweep](architecture.csv).

## Reproduce the comparisons

From the repository directory, use Python with NumPy 2+, SciPy, pandas and pvlib. The following commands use uv. They replace generated result files. The first two commands score the included results without downloading weather data.

```sh
uv run --with pvlib --with "numpy>=2" python -c "import scaling; scaling.score()"
uv run --with pvlib --with "numpy>=2" python -c "import pandas as pd; import architecture as a; print(a.score(pd.read_csv('architecture.csv')).groupby('geometry').mean(numeric_only=True))"
```

To regenerate the seven-city training sweep, three-city test sweep, predictions and geometry comparison, run the following in order. The sweeps use up to three worker processes and require network access.

```sh
uv run --with pvlib --with "numpy>=2" python correlation.py
uv run --with pvlib --with "numpy>=2" python unseen.py
uv run --with pvlib --with "numpy>=2" python scaling.py
uv run --with pvlib --with "numpy>=2" python architecture.py
```

The earlier [protocol](PROTOCOL.md) describes the original spectral-filter pilot. The pore-radius studies address a later research question. The [radius figure](radius_sensitivity.png) shows the original seven-city sensitivity analysis.

## Evidence and limits

These are simulation-to-simulation comparisons. The drying times, correlation lengths, fraction of scattered light lost and pore structure are assumptions. The rule uses the same moisture physics as the full simulation. A fixed reference spectrum approximates hourly sunlight. Field measurements are needed to establish coating performance, mechanical lifetime and practical fabrication tolerances.

- [EnergyPlus weather](https://energyplus.net/weather) provides TMY3 files. Station identifiers appear in climate.py, challengers.py and unseen.py.
- [pvlib](https://github.com/pvlib/pvlib-python/blob/main/pvlib/data/ASTMG173.csv) supplies the ASTM G173 spectrum. The [PERC curves](https://github.com/HZBSolarOptics/pv_tandem/tree/cafb1f8e6527f5bd2f6ec910ec7a8cd62ef5956e/examples/thermal/data_thermal) are digitized simulations.
- [RefractiveIndex.INFO](https://github.com/polyanskiy/refractiveindex.info-database) supplies optical constants. The included YAML files carry source references.
- [Nielsen et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4194428/) measured water adsorption and desorption on a different film. [Debye random media](https://torquato.princeton.edu/research/multifunctional-materials/) motivate the correlation sensitivity cases.
