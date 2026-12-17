# Instantaneous power on periodic groups

This step measures power from the accepted wind/turbulence pilot's original
surface catalogs and tracking partitions. It runs after the simulation. It
does not evolve gas, alter detections or group identities, or integrate energy.

## Calculation

Each accepted representative surface sample contributes its saved
thermalization flux multiplied by an estimated area. The area prescription
is the Phase-5 expression `dx² / max(abs(unit normal))`. It uses original
samples, not triangles from a visualization mesh.

The Phase-5 projected-column rule is applied separately to each group, with
one periodic adjustment. Adjacent cells at the last and first grid indices
belong to the same contiguous run. The representative is the occupied cell
immediately after a gap in that cyclic column. This avoids counting the
coordinate seam twice and preserves the same representative sample under a
whole-cell periodic translation, even when flux varies between samples.
Opposite normal signs and separated runs remain separate patches.

A completely occupied cyclic column has no unique run start. Its area is
flagged as unresolved rather than assigned an arbitrary representative.
Invalid normal geometry is also reported separately. Neither kind of unknown
area is included in a claimed coverage percentage.

Power uses only representatives with valid sampling, finite nonnegative
thermalization flux, known endpoint positions, and neither endpoint inside an
active injection sphere. The existing source flags and Phase-5 quality rules
are preserved. Missing power is undefined; an explicitly valid zero flux can
produce measured zero power.

Coverage is usable estimated patch area divided by all estimated patch area.
The stricter `fully_usable` flag also requires valid geometry and known,
source-free endpoints throughout the group's sample population. A rounded
coverage of 100% can therefore still have an open, partial-measurement marker.
Ungrouped samples receive a separate accounting row without a temporal ID.
Every original grid sample is assigned once; duplicate physical cells are
rejected. Patch deduplication remains per group and does not establish unique
physical shock ownership across groups.

## Controls and saved-data result

Twenty-three focused tests passed: the periodic reducer and review controls,
plus the unchanged Phase-5 power/energy regression tests. Controls cover
known planar area and power, every coordinate axis, seam-crossing transitions,
opposing normals, separated sheets, nonuniform flux/validity, row permutations,
unresolved cyclic columns, source overlap, missing values and valid zeros.
An actual periodic Mach-3 finder/catalog calculation agrees with independent
Rankine–Hugoniot irreversible heating within the existing `2e-4` planar-control
relative tolerance, including translations across the seam.

The accepted 32³ pilot reduction passed for all 61 events and 101 retained
group observations. All 101 have some usable power; 70 are fully usable.
Online and offline catalog reductions match exactly. Three selected events
also pass five periodic translations each, including exact representative-row
agreement, and a row-permutation check. No unresolved cyclic columns or
invalid normals occur in this pilot.

See [the saved result](../../outputs/wind_turbulence_periodic_power_iwr_n032/README.md)
for the inspected figure, final measurements and artifact descriptions.

```sh
python -m unittest tests.experiments.test_periodic_group_power \
  tests.experiments.test_periodic_power_review tests.experiments.test_group_power
python -m experiments.turbulence.review_periodic_power \
  outputs/wind_turbulence_pilot_iwr_n032 --output-dir NEW_POWER_DIRECTORY
```

## Interpretation and next boundary

These are instantaneous measured power estimates for geometric groups. The
dominant T35 group predates wind activation, so its power includes the
background network and cannot be called wind-only heating. The area estimator
can merge adjacent, similarly oriented transitions and depends on grouping.
High usable coverage is not evidence that every physical shock was detected
or accurately reconstructed. These results establish neither a conserved
gas-energy budget nor physical shock identity.

This saved-data power step is complete. Accumulated measured dissipated energy
along accepted continuations, with explicit gap and combination rules, is now
implemented as the separate [periodic energy review](PERIODIC_ENERGY.md).
The original power products remain unchanged. Live in-simulation power output
is not added by either saved-data review.
