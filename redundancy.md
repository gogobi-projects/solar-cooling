# Can the inner silica layer take over after damage?

Only partly. With complete local removal growing from zero to 30% of the surface over ten years, the original coating loses 14.78 kWh/m² relative to its own intact output. The redesign recovers 1.03 kWh/m² of that deficit (7%) after paying for its lower initial output. The net gain over the equally damaged original is 0.0231%. All results are simulations.

![Design comparisons and payback](redundancy.png)

## Controlled comparison

The Phoenix search held the 175.69 nm outer layer at 65% porosity and kept pore parameters fixed. Only the inner thickness and porosity changed. The comparison is against the project's clean-optimized bilayer. We have no measured commercial reference. The 15% search objective approximates average exposure for linear growth to 30%. It selected 127.89 nm and 26.78% porosity versus 121.69 nm and 22.28% originally. Separate objectives used 5% and 30% exposure. A fourth maximized exposed performance with a 0.05% intact loss limit in the Phoenix approximation. That limit failed to transfer exactly, with a 0.05435% loss in Las Vegas.

| Damage during Las Vegas 2015–2024 replay | 15% design vs. original DC |
|---|---:|
| Intact | −0.0314% |
| Complete local loss growing to 10% | −0.0133% |
| Complete local loss growing to 30% | +0.0231% |
| Complete local loss growing to 60% | +0.0780% |
| First year only, ending at 30% | +0.0724% |
| Last year only, ending at 30% | −0.0260% |
| 90 nm scars growing to 30% | −0.0051% |
| Entire outer layer absent throughout | +0.3395% |

At 30% gradual exposure, cumulative payback occurs in September 2020. The 5% design was less sensitive to shallow damage. The 30% design was best for severe early exposure but lost 0.1255% when intact. No exposure probabilities were assumed.

## Reproduction and limits

Run redundancy.py, redundancy_check.py and redundancy_plot.py in order after the compensation and patch studies. The first mixes area-weighted light and heat before hourly moisture and power calculations (21 fill states, one-degree angles). The original intact daily record matched the previous study. An 11-state, two-degree replay reproduced the prior equal-area baseline and placed the linear break-even endpoint at 17.29% exposed. At a 30% endpoint, just 0.167% additional broadband rejection on the redesign's exposed regions erases the gain. Both coatings losing 1% locally still leaves a 0.0226% advantage. These are sensitivity calculations. They exclude scratch-edge scattering, changing wettability, inner-layer wear, mismatch and mechanical durability differences. Grid agreement does not establish field accuracy.

## Prior work and decision

[A double-layer study](https://link.springer.com/article/10.1007/s11082-024-07121-z) investigated a dense protective top film over porous silica in laser optics. [Fraunhofer CSP brush tests](https://www.csp.fraunhofer.de/content/dam/imws/csp/de/documents/Diagnostik/Test%20report%20V403_2018%20-%20Cleaning%20resistance%20of%20glass%20coatings.pdf#page=17) document uneven wear on coated solar glass. The focused search did not establish priority for the two-state objective. Double-layer abrasion resistance alone is established prior work.

Running redundancy_control.py on the fine grid gives equal ten-year output at 27.91% final exposure for the original versus 30% for the redesign. A reduction of 2.09 percentage points in exposed area would therefore match the modeled benefit if initial optics stay unchanged. If testing coupons, measure total and direct spectral transmission of intact stacks and matching inner-only witnesses, then map the depth and area distribution after abrasion. The energy margin is too small to justify a module trial from these simulations alone.
