# Does thinning pay back the cost of starting thicker?

Under simulated uniform wear, yes if enough material disappears early. The effect is consistent with approaching the best optical thickness from above. The peak for the wear design remains slightly below the best fixed clean geometry in this sweep. There is no evidence here of self-repair.

![Las Vegas wear comparison](compensation.png)

## Experiment

Run compensation.py, compensation_replay.py and compensation_robust.py in order in the existing project environment with matplotlib. The first uses Phoenix typical weather, the transfer.py search approximation and two local starts per objective. It varies both void fractions and both thicknesses under the existing bounds with the same pore parameters. The clean objective uses intact films. The wear objective averages yield over 0 to 60 nm removed using five Simpson nodes. The simple control adds half that range to the clean outer film. See compensation_designs.csv.

The replay uses wear.py with Las Vegas 2015–2024 weather, 1 degree incidence spacing, 21 filling states, a three-hour drying time and half the scattered light lost. All designs receive the same absolute loss. Negative removal on the clean geometry represents added thickness. Daily DC energy is interpolated with shape-preserving cubics at the midpoint of each day. The constant case holds the loss fixed throughout. Other paths ramp over the first tenth, full period or last tenth of the record. These are scenarios. The historical weather supplies no measured erosion rate.

## Ten-year DC change relative to the clean design undergoing the same loss

| Total loss and timing | Extra 30 nm | Wear optimized |
|---|---:|---:|
| None | −0.104% | −0.115% |
| 60 nm early | +0.315% | +0.327% |
| 60 nm gradual | +0.102% | +0.101% |
| 60 nm late | −0.084% | −0.094% |

For gradual wear the optimized design first wins at 36 nm on a 1 nm reporting grid. At 60 nm it yields 4471.99 versus 4472.02 kWh/m² for the simple control. Changing snapshot spacing from 5 to 10 nm changes the optimized gain against clean by at most 0.0014 percentage points across all cases. This checks interpolation only.

## If timing is unknown

For each path and loss in 5 nm steps, compare every added thickness from 0 to 30 nm in 1 nm steps with the best of those 31 choices for that scenario. Minimize the largest percentage shortfall across scenarios. The best additions are 7, 17 and 22 nm when the maximum loss is 20, 40 and 60 nm respectively. For the 60 nm cap the 22 nm choice limits the modeled shortfall to 0.062% versus 0.314% with no addition. Both interpolation grids select 22 nm. Gradual wear alone selects 14 nm. These choices depend on the allowed thickness range and reuse the Vegas record for selection.

The next test should compare uniform erosion with localized film loss and increased haze at equal removed volume. Measure thickness maps and direct and total transmission before and after abrasion before interpreting a sub-percent energy difference as a field benefit.
