# Staggered four-bubble GPU run: copied-data review

Run: `outputs/four_bubbles_staggered_iwr_compgpu1_n064/`.
64³, JAX 0.6.2 GPU, 21 events over t=0–0.20. Strengths are
[1.5, 1, 0.75, 0.75]; starts are [0, 0.02, 0.04, 0.06].

## Copy and workflow checks

All 266 copied files are present and readable in the checked products. All
126 primary NPZ files were compared online/offline. Tracking and energy were
rechecked locally, including original sample fingerprints and independent
segment-energy summation. All 21 times match their requests within 1e-6;
maximum absolute difference is 4.05e-7. Recorded analysis-source hashes match
the local checkout. Original copied files were not modified.

The final gas-state comparison passed on the GPU. The full final state was
not copied, so the local review does not independently repeat that check.
The smallest detected-surface boundary clearance is 0.06666 domain units,
or 4.27 cells. This is a clearance measurement, not proof of zero boundary
influence. `copy_checks.json` contains the complete copied-file fingerprints.

## Actual power and energy measurements

- 66 group observations belong to 17 geometric continuation segments.
- 39 observations meet the strict integration-eligibility rule.
- 27 adjacent accepted continuation intervals contribute energy.
- Four accepted combinations occur at t=0.11, 0.12, 0.13 and 0.16.
- Every combination starts a new integral and preserves its parent segment
  references and last energies separately. No trapezoid crosses a combination.
- No accepted separation occurs in this run.

The first combinations are G00+G01 -> G04 at 0.11, G04+G02 -> G06 at
0.12, and G06+G03 -> G07 at 0.13. At 0.16, G09+G10+G11+G13 -> G14.
These are accepted geometric associations, not independently measured
physical collision times or physical source ownership.

Examples of accumulated measured energy: G00 has 0.0110213 over a covered
0.06000 time units before its combination; G05 has 0.00301976 over 0.09000.
Parent energy stays in its original segment record; it is not transferred
into the child and must not be counted again through the relationship ledger.
All quantities use the simulation's code units.

## Important remaining limitation

The largest combined segment, G07, continues from t=0.13 to 0.20. At
0.13–0.19, its usable flux covers 99.7085–99.9722% of its estimated area.
Only 2–19 representative patches per event lack a usable flux. No unknown
endpoints or source overlaps occur in this segment during these events.
Nevertheless, the current rule requires every representative patch to be
usable, so none of these endpoint observations is integration-eligible.

G07 becomes eligible only at t=0.20, where its measured power is 0.386971.
Its cumulative measured energy initializes to zero with zero covered duration;
this does **not** mean that it produced no heat. It has no accepted integration
interval under the strict policy. Do not replace missing contributions by
zero, silently relax the criterion, or present this as a complete heating budget.

The next bounded decision is how to report energy over partially measured
surfaces alongside the strict complete-patch diagnostic, with explicit area
and time coverage. This can be investigated using these saved catalogs;
no new hydro simulation is needed for that accounting decision.

## Figures and tables

- `group_power_and_energy.png`: measured per-group power, accepted-segment
  cumulative energy and flux-covered area fraction. Filled power markers are
  eligible endpoints; open power markers are partial measurements.
- `density_context_comparison.png`: XY density slices at the same physical
  position (z=0.5078125), times and logarithmic color scale. Top: the earlier
  unequal-strength simultaneous run. Bottom: staggered activation. Different
  source ages make bubble sizes and interaction patterns asymmetric. The
  staggered sources have injected less energy at a common time; this is not
  a matched integrated-energy or convergence experiment. The solver dt_max
  also differs slightly between the original run durations/event counts.
- `measurement_review.json` and `segments_summary.csv`: actual measurements,
  parent ledgers and per-segment integration coverage.
- `verification.json`: replay check; `copy_checks.json`: copy/integrity audit.

Reproduce the power replay and its figure with:

```sh
python -m experiments.wind_bubble.review_group_power \
  outputs/four_bubbles_staggered_iwr_compgpu1_n064 \
  --output-dir outputs/four_bubbles_staggered_power_review_n064_fresh
```

This review confirms workflow agreement and the declared branch rules. It
does not establish complete shock detection or a complete physical energy
budget. No production policy, source configuration or tracking decision was
changed during review.
