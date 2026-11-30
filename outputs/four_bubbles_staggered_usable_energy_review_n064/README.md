# Usable-surface energy alongside the strict diagnostic

This adds an integral of the measured power over usable surface patches to
the completed staggered four-bubble run. It uses the same catalog validity,
source exclusions, area weights, grouping and accepted continuations.
No coverage threshold is relaxed and no missing-area power is invented.

## Main result: G07

G07 is observed from t=0.13 to 0.20, with seven accepted continuation intervals.

| Quantity | Strict series | Usable-surface series |
| --- | ---: | ---: |
| Accumulated measured energy (code units) | 0 initialized | 0.0272925175 |
| Included duration | 0 | 0.069999993 |
| Fraction of observed duration included | 0% | 100% |
| Usable/estimated area integrated over included intervals | undefined | 99.871899% |

The strict zero is its initial value at its first eligible endpoint; it has
no included interval. The new energy integrates actual usable-subset power
at the observed endpoints. It does not recover the unknown contributions.
The subset may change between observations: this is not tracking the same
material patches. Area coverage does not bound energy error.

`combined_segment_energy.png` shows G07's measured power, both energy
results, and instantaneous area coverage. `group_power_and_energy.png`
shows all segments: solid energy curves use usable surfaces; dashed crosses
show the unchanged strict result. `segments_summary.csv` lists both energy
measures and area/time coverage for every segment.

## Checks and scope

- All 266 original run files remain unchanged.
- All original strict JSON values and CSV fields reproduce exactly.
- All additional fields match exactly between replays of the GPU run's
  online and offline-reference catalogs.
- Independent batch integration/coverage summation passes on 66 observations.
- The new series includes 42 intervals; the strict series still includes 27.
- All four combinations start fresh child integrals. Parent energy ledgers
  remain separate; distance-specific and conditional links carry no energy.
- 81 targeted tests pass, including exact half-area and changing-area
  integrals, missing and zero measurements, full-coverage equality, branch
  resets, corruption detection, and existing timing/diagnostic checks.
- A fresh nine-event 32³ CPU hydro run also passes production callback
  online/offline, batch and final-state checks. Its compact results are in
  `outputs/usable_surface_energy_validation_n032/`.

The new metric was evaluated from the saved 64³ GPU catalogs; no new 64³
hydro run was performed. The small CPU run separately exercises the updated
online writer. This is measured geometric-segment heating, not full shock
coverage, physical source ownership, or a complete gas-energy budget.

The offline-catalog replay is stored separately in
`outputs/four_bubbles_staggered_usable_energy_reference_n064/`.
`comparison_checks.json` records the final paired checks and branch ledger;
`verification.json` records the replay inputs and analysis source fingerprints.

Reproduce in a fresh directory:

```sh
python -m experiments.wind_bubble.review_group_power \
  outputs/four_bubbles_staggered_iwr_compgpu1_n064 \
  --output-dir outputs/usable_surface_review_n064_fresh
```

Use `--side offline_reference` with a separate output directory for the
second side. Future `--measure-group-power` runs write both series in
`online/tracking/power/`, with schema version 2 in its metadata.
