# When does extra silica help?

A 22 nm addition to the Phoenix clean design buys little protection against deep localized loss. In the Las Vegas 2015–2024 replay, spreading the same amount of removal over different areas changes which coating wins. This tests optical consequences only. No wear rate or mechanical advantage is assumed.

![Damage patterns](patch_comparison.png)

## Gradual removal equivalent to 60 nm across the full surface

| Pattern | Final scar coverage, baseline / thicker | Ten-year DC change from adding 22 nm |
|---|---|---:|
| Uniform thinning | Entire surface | +0.0959% |
| 60 nm scars growing in area | 100% / 100% | +0.1051% |
| 90 nm scars | 66.7% / 66.7% | +0.0947% |
| 120 nm scars | 50% / 50% | +0.0606% |
| 150 nm scars | 40% / 40% | +0.0138% |
| Locally stripped outer layer | 34.2% / 30.4% | −0.0106% |

Even the 60 nm scars differ from uniform thinning during the ramp. A fraction of the surface immediately loses 60 nm as each patch forms. With 150 nm scars the thicker design produces 0.350% less energy than its own uniformly thinned counterpart. This penalty exceeds the original 0.096% benefit of adding material.

The fully stripped case depends on the assumed optical loss. With an extra 1% rejection on scars in both films, the thinner film has more affected area and the thicker film wins by 0.0068%. With equal final exposed areas of 30% instead of equal volume, the thicker film loses by 0.0527% on the coarser grid. Neither design has a dependable advantage in this regime.

## Checks and scope

Run patch_loss.py, patch_comparison.py and patch_check.py after the compensation study. The first mixes projected light and heat by area before solving hourly temperature, moisture and DC output. The 175.69 and 197.69 nm outer films both have 65% void fraction. Area times scar depth matches the prescribed mean removal each hour. The inner layer remains intact. The smooth control uses the existing daily interpolation. A second grid with 2 degree and 11 moisture samples reproduced the through-film result to 0.0001 percentage points and the 150 nm advantage to 0.0002 points.

For 150 nm scars, about 0.075% additional rejection on the thicker design's scarred area alone erases its gain. Linear interpolation between zero and 1% gave the estimate. A direct coarse run at 0.0748% left +0.000081% DC gain. Rejection scales both light and heat. This sensitivity is neither a measured haze threshold nor a calculation of scattering from scratch edges. The model omits lateral optical coupling, preferential wetting, electrical mismatch and changes in abrasion resistance.

[Fraunhofer CSP brush tests](https://www.csp.fraunhofer.de/content/dam/imws/csp/de/documents/Diagnostik/Test%20report%20V403_2018%20-%20Cleaning%20resistance%20of%20glass%20coatings.pdf#page=17) motivate testing uneven damage. The selected depths and coverage are hypothetical.

## Next experiment

Optimize the inner layer for two optical states, covered and locally exposed. Compare with the unchanged inner layer at equal initial yield tolerance and equal exposed area. Report the clean cost and the exposed fraction needed to recover it. For physical validation, pair thickness maps with direct and hemispherical transmission on the same regions before and after abrasion.
