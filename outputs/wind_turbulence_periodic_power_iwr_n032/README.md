# Periodic per-group power: accepted saved-data reduction

Original run: `outputs/wind_turbulence_pilot_iwr_n032`, 32³, 61 events over
0–0.375, with the wind enabled at t=0.25. All quantities use code units.
This reduction changes no simulation, detection, partition or tracking record.
It measures instantaneous power after the run; it adds no energy integral.

## Result

- All 61 events pass exact online/offline catalog-reduction agreement.
- All 101 retained group observations have some usable power; 70 are fully
  usable under the stricter quality rule.
- All original selected samples are accounted once in disjoint retained-group
  or ungrouped rows. Duplicate physical grid cells are rejected.
- Five periodic translations at each of events 39, 42 and 60 preserve both
  measurements and representative source rows exactly. Row permutations pass
  at `rtol=atol=1e-12` for summation roundoff.
- No unresolved full cyclic columns, invalid normals or unknown endpoint
  positions occur. Source-overlap samples at events 40–49 are excluded from
  power where they represent patches.
- Twenty-three focused tests passed, including independent planar Mach-3
  heating, seam/quality controls and Phase-5 regressions.

At t=0.375:

| Population | Samples | Estimated area | Measured power | Usable estimated area |
| --- | ---: | ---: | ---: | ---: |
| T35 | 5,117 | 4.99134 | 3.61611 | 99.9585% |
| T42 | 28 | 0.02915 | 0.00253848 | 100% |
| Ungrouped | 77 | 0.08566 | 0.0423890 | 100% |

The retained groups sum to 3.61865 measured power; adding the separate
ungrouped contribution gives 3.66104. These sums include available usable
patches, with no extrapolation for missing area. T35 has two invalid-flux
representatives at the final event, so its measurement remains partial.

T35 existed before wind activation. Its dominant contribution cannot be
interpreted as wind-only heating, and the sum cannot be compared directly to
the prescribed wind input as a closed energy budget: turbulent driving and
the rest of the flow are present.

## Figure

![Instantaneous periodic group power, estimated area and coverage](periodic_group_power.png)

- **Top:** instantaneous measured dissipated power for each saved T segment.
  The dashed gray curve is the separate ungrouped contribution.
- **Middle:** estimated group area from original signed projected patches,
  joining contiguous runs across periodic seams. This is not display-mesh area.
- **Bottom:** fraction of estimated area with usable flux and endpoint data.
  It does not measure physical shock completeness.

The orange dotted line marks wind activation. Filled points satisfy the
stricter fully-usable rule; open points indicate partial measurements. Colors
match the existing segment views and can repeat. The figure was visually
inspected. No accumulated energy is plotted.

## Artifacts and limits

`group_power_history.csv` and `.json` contain per-group and ungrouped rows,
including sample/patch counts, validity exclusions, measured power and coverage.
`selected_power_summary.csv` contains available sums per event.
`verification.json` records controls, final rows, policy and input/source hashes.
Undefined values are JSON `null` or blank CSV fields, distinct from zero.

The per-group projected-patch estimator follows the existing Phase-5 method;
its assumptions are not independently validated for arbitrary turbulent shock
geometry. Closely adjacent, similarly oriented transitions can be combined.
Valid numerical data and high coverage do not establish physical identities,
wind ownership, complete shock detection, or a gas-energy budget.

Method and reproduction:
[PERIODIC_POWER.md](../../experiments/turbulence/PERIODIC_POWER.md).
