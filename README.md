# Solar cooling and nanoporous silica coatings

# chalked project

## Completed coating experiments

How much does a second silica layer help after abrasion? The answer depends on where the material disappears. In a ten-year Las Vegas simulation, redesigning the inner film gained 1.03 kWh/m² (0.023%) when fully stripped patches grew to 30% of the surface. The original design matched that output at 27.91% exposed area. Shallow scratches changed the ranking. These are modeled damage scenarios with prescribed wear. No service life was measured.

| Study | Main question |
| --- | --- |
| [Historical weather](historical.png) | Do pore-size rankings persist across years and humidity sources? |
| [Uniform thinning](compensation.md) | Does a thicker outer film pay for its lower initial output? |
| [Patch damage](patch_loss.md) | Does the same volume of material loss give the same result? |
| [Inner-layer redesign](redundancy.md) | Can the lower layer recover energy once exposed? |

![Simulated energy after outer-layer removal](redundancy.png)

### Reproduce the damage studies

Use Python with NumPy 2+, SciPy, pandas, matplotlib and pvlib. Run the following scripts in order from this folder. For example, run `uv run --with pvlib --with matplotlib --with "numpy>=2" python redundancy_plot.py` to check and plot the included daily results. Regeneration overwrites the corresponding tables and plots.

1. Run `historical.py` and `historical_check.py` for the weather comparison. The hourly reference files come from `peaks.py`.
2. Run `wear.py`, `wear_timing.py` and `wear_tolerance.py` for wear sensitivity.
3. Run `compensation.py`, `compensation_replay.py` and `compensation_robust.py`.
4. Run `patch_loss.py`, `patch_comparison.py` and `patch_check.py`.
5. Run `redundancy.py`, `redundancy_check.py`, `redundancy_plot.py` and `redundancy_control.py`.

Full simulations need internet access. The Las Vegas runs use ERA5 weather via [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) and the humidity check uses [Iowa Environmental Mesonet airport observations](https://mesonet.agron.iastate.edu/request/download.phtml). Raw weather caches are downloaded on demand by [historical.py](historical.py). The daily simulation archives are included for offline analysis.

## Original pore-radius study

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
