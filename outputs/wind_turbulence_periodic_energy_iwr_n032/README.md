# Periodic segment energy: accepted saved-data integration

Source run: `outputs/wind_turbulence_pilot_iwr_n032`, 32³, 61 events over
0–0.375. Wind activation is t=0.25. Inputs are the accepted periodic power
measurements and original catalogs, partitions and tracking deltas. All
quantities are in code units. This step runs after the simulation.

## Results

Exact online/offline energy-row comparisons passed for all 101 retained group
observations. Every instantaneous power row was reproduced exactly. The
independent scalar batch check and accepted-graph/parent-ledger checks passed.
There are 43 segment ledgers: 14 contain continuation intervals and 29 contain
only a single observation. Across segments, 58 usable-surface intervals and
23 strict intervals are included. Three accepted combinations initialize new
ledgers; fifteen distance-specific relationships carry no energy.

| Final present segment | Observed time | Usable-surface energy | Strict energy | Included usable time | Included strict time |
| --- | --- | ---: | ---: | ---: | ---: |
| T35 | 0.125–0.375 | 0.91087393 | 0.09634578 | 100% | 12.5000% |
| T42 | First seen at 0.375 | 0 (initialization) | 0 (initialization) | Undefined | Undefined |

T35 includes all 40 adjacent continuation intervals, spanning 0.25 time units.
Its usable estimated-area fraction integrated over those intervals is
99.8896%. The strict result covers five intervals spanning 0.03125003 time
units. It is smaller because most adjacent endpoint pairs fail the all-usable
rule, despite retaining useful measurements on almost all estimated area.

T42 has a valid power measurement but no measured time interval yet. Its
initialized zero is not a claim about earlier physical dissipation. T35
existed before the source turned on; its integral includes the background
network and cannot be called wind-only energy.

## Figure

![Periodic group power, accumulated measured dissipated energy and time coverage](periodic_group_energy.png)

1. **Top:** instantaneous group power. Filled points satisfy the strict quality
   rule; open points are partial measurements.
2. **Middle:** accumulated measured dissipated energy. Solid circles use
   available usable-surface power; dashed crosses apply strict endpoint
   quality. Lines join included adjacent intervals only. Gaps are excluded
   intervals; earlier ledger values are preserved.
3. **Bottom:** included duration divided by observed segment duration, with
   solid/dashed curves for the same two policies. A first observation has
   undefined coverage, rather than a fabricated percentage.

The orange line marks wind activation. Colors preserve the original T IDs
and can repeat. Parent energies stay in their own ledgers when a new segment
forms. Ungrouped samples have no energy curve. The PNG was visually inspected.

## Artifacts and checks

- `group_energy_history.json` / `.csv`: per-event measured power, energy
  increments, accumulated values, interval flags, exclusions, coverage and
  parent ledgers. Missing values are JSON `null` or blank CSV fields.
- `segment_energy_summary.json` / `.csv`: one terminal ledger per segment,
  including ended parents. This avoids summing cumulative values repeatedly
  across observations.
- `verification.json`: exact replay checks, independent batch results,
  policy, final present ledgers and input/source/output fingerprints.

Forty-two focused tests passed, including analytic integrals, periodic seam
controls, missing/zero power, changing coverage, branch resets, ended-ID
rejection and unbridged plot intervals. The batch checker retains the existing
Phase-5 arithmetic tolerances; online/offline row comparison is exact.

This is an integral of changing Eulerian measured subsets. It is not complete
physical shock energy, source-owned energy, a guaranteed lower bound, or a
conserved gas-energy budget. The periodic area prescription and geometric
identification retain their documented limitations. No simulation, detection,
grouping, tracking threshold or acceptance rule changed, and live power/energy
writing was not added.

Method and reproduction: [PERIODIC_ENERGY.md](../../experiments/turbulence/PERIODIC_ENERGY.md).
