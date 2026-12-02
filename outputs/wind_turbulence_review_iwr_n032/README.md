# Completed single-wind/turbulence GPU readback

Raw run: `outputs/wind_turbulence_pilot_iwr_n032/`, run by the user on compgpu7.
This is the 32³ periodic hydrodynamic pilot with 61 events through t=0.375,
one centered source enabled at t=0.25, continuing turbulence driving, and
batched online tracking. Numerical output is preserved unchanged.

## Verified

- All 2,902 primary fields match exactly between online and offline products.
- Source/input fingerprints match; catalog source geometry/activation and
  endpoint flags reproduce from the actual periodic query coordinates.
- Histograms reconstruct from the catalogs, including range/invalid counts.
- Reference replay reproduces every partition, decision, group ID, statistic,
  CSV row and final tracking counter. Fifty-seven of 61 local records are
  completely exact; four differ only in candidate scores by ≤3.553e-15, below
  the unchanged 1e-12 reproduction precision. GPU replay recorded 61 exact.
- Recorded final gas/driving states and interval counts agree. Full arrays
  are not retained, so local readback cannot independently repeat that check.
- Measured mass agrees with initial mass plus discrete source injection:
  maximum error 1.1921e-7 relative to initial box mass.

At the final event, expected mass is 1.0029841552 and measured mass is
1.0029841661. This validates prescribed mass accounting, not an energy budget.
`source_history.csv` records prescribed accumulated mechanical input, not
accumulated measured dissipated energy.

## Observed geometry and sampling

| Quantity | Result |
| --- | ---: |
| Group observations | 101 |
| Distinct geometric segments | 43 |
| Segments with continuations | 14 |
| Single-observation segments | 29 |
| Shared continuation relationships | 58 |
| Shared combination relationships | 3 |
| Gate-specific continuations / combinations | 12 / 3 |
| Final selected surface samples | 5,222 |
| Final grouped / ungrouped samples | 5,145 / 77 |
| Final retained groups | 2 |

T35 spans 41 observations from t=0.125 to 0.375 and contains 5,117 samples at
the final event. It exists before wind activation and remains the dominant
connected network afterward. T42 has 28 final samples. Neither label establishes
causal wind ownership or a unique physical shock.

At t=0.25 the source-selection rule excludes 13 detections inside the sphere;
the integrated wind input is still zero at that instant. Two selected upstream
endpoints overlap the enabled source. The downstream overlap peaks at 34 at
t≈0.2625. Both overlap counts are zero from t=0.3125 through the final event.
All endpoint positions are known. The flag counts expose early sampling
contamination; later zero overlap does not establish physically clean upstream
and downstream states.

## Figures

`wind_pilot_overview.png` shows:

1. All detections and those outside the active source sphere.
2. Current retained group counts, not counts of physical shocks.
3. Measured box mass against prescribed injection accounting.
4. Upstream/downstream source-overlap counts.

The dotted line marks activation. The overview was visually inspected.
`local_review.json` records the checks, per-event quality and fingerprints.

The companion animation in `outputs/wind_turbulence_animation_iwr_n032/`
shows 3D detections, density/pressure slices and group Mach histories. Initial,
last-OFF, activation, first-post-activation and final PNGs were inspected.
The near-source low-density region is visible afterward; the animation is
not an independent causal separation or physical wave classification.

Sixteen focused tests passed, including four new postprocessing controls.
No gas evolution, detector threshold, matcher rule, raw GPU output or physical
estimator was changed during this review. The bounded combined pilot is
complete. Stationarity, shock completeness, wind ownership, physical identity,
resolution convergence, periodic per-group power and energy remain unestablished.
