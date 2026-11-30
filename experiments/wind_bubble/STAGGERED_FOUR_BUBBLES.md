# Phase 5: unequal strengths and staggered starts

The 30 November meeting requested a four-source experiment with unequal
strengths and activation times, followed by per-group power and energy along
accepted continuations. Updating to the upstream turbulent setup is Phase 6
and is deliberately deferred until this experiment is reviewed.

## Fixed experiment

Keep the tetrahedral positions, injection radius 0.0625, ambient state, wind
speed 10, source-budget reference and shock/group/tracking criteria. Use:

| Source | Strength | Start time | Active duration to t=0.20 |
| --- | ---: | ---: | ---: |
| S1 | 1.5 | 0.00 | 0.20 |
| S2 | 1.0 | 0.02 | 0.18 |
| S3 | 0.75 | 0.04 | 0.16 |
| S4 | 0.75 | 0.06 | 0.14 |

Use 64 cubed cells and 21 diagnostics over t=0 to 0.20. Sources stay on after
they start. At an activation time, the stored state precedes that source's
first nonzero injection interval. Solver steps land on source starts even
if they fall between diagnostics. The CFL source predictor uses the same
activation gate. Explicit delayed starts require adaptive integration.
All-zero or omitted starts retain the existing injection calculation.

The sum of the eventual source strengths remains four; the time-integrated
input is lower than if all sources were active from t=0. Metadata records
active durations and the prescribed integrated mass and mechanical-energy
coefficients. These are not measurements of the net gas-energy change under
the existing state-dependent EI prescription. Catalog selection and endpoint
quality flags conservatively use all four configured source spheres, even
before their sources activate.

## Per-group power: validate before interpreting

The optional `--measure-group-power` uses the current callback catalog and
its current grouping. It adds no dense device transfer and does not use the
smoothed visualization mesh.

For every group, each surface sample proposes an orientation-corrected patch
area `dx^2 / max(abs(unit normal))`. Samples with the same signed dominant axis
and transverse grid coordinates are deduplicated only within a contiguous
axial run. Distinct runs retain distinct sheets, avoiding the historical
single-shell assumption that a whole projected column has only one patch.
Adjacent same-oriented sheets without an empty cell remain a limitation.

Power sums `thermalization_flux * patch_area` for representative samples with
valid state sampling, known endpoints, valid finite flux, and endpoints
outside every source sphere. Other samples remain in the catalog and are
counted in coverage/quality columns. Retained groups plus a separate
ungrouped row account for every catalog sample exactly once. A group with
no usable flux has an undefined power (`null`), rather than zero. An
explicitly valid zero flux remains a measured zero; the current catalog's
positive-flux validity flag is respected.

The full detector-to-power path is also checked against the independently
calculated irreversible internal-energy jump of an exact Mach-3 planar shock.
Analytic geometry checks cover exact axis/oblique projected planes, two separated
same-oriented sheets, opposing sheets, partition additivity, invalid/source
endpoint handling, and constant-flux spherical-shell area refinement. The
sphere fixture's relative area errors at 32/64/128 are approximately
9.68%, 4.35%, 1.86%. These are controlled geometry checks, not convergence
measurements of the wind-bubble physics or evidence of complete detection.

## Temporal energy rules

The original strict series keeps the following rules and field values:

- A shared one-to-one continuation inherits its segment's measured energy.
  Use the actual elapsed time and a trapezoid only when both endpoint power
  measurements are fully usable. Record accumulated covered duration.
- Do not bridge invalid intervals or missing observations. A segment with
  no usable measurement has undefined energy. Its first usable measurement
  initializes zero accumulated measured energy, with zero covered duration.
- A shared combination closes the parent segments. The child starts a new
  integral at zero if usable; parent segment IDs and their last measured
  energies are recorded separately. Do not transfer parent energy or invent
  a trapezoid across the combination interval.
- A separation also starts fresh child integrals; do not duplicate parent
  energy. Distance-specific and delayed conditional links carry no energy.

The result is a measured energy per accepted geometric continuation segment,
not a unique source-owned or complete physical-shock energy. Parent energy
columns are a relationship ledger and must not be repeatedly summed into a
global total.

### Additional energy measured over usable surface patches

Power-output schema 2 also records `cumulative_usable_surface_energy`.
On an accepted adjacent continuation, it trapezoid-integrates the existing
`measured_power` whenever both endpoints contain usable patches. It does not
require a minimum coverage fraction or scale the power to fill missing area.
Invalid or source-overlapping patches remain excluded by the same reducer.
Combinations and separations reset this integral too, while
`accepted_parent_usable_surface_energies` preserves the parent ledger.

Each row reports `usable_surface_covered_duration`, the segment's observed
duration, and their ratio (`usable_surface_time_fraction`). Over included
intervals, usable area and estimated group area are trapezoid-integrated
separately; their ratio is `usable_surface_area_time_fraction`. Missing time
is described by the time fraction, not silently included in the area ratio.
No-power events remain undefined; an explicitly valid zero power is usable.

This is an Eulerian integral of the measured subset at each event. Samples
can change through time; it does not follow the same material patches.
Area coverage is not an error bound on energy, since the unmeasured patches
can have different fluxes. Neither series establishes complete physical
shock detection or a full gas-energy budget.

## Local checks completed

72 targeted tests passed in the local JAX 0.6.2 CPU environment, including
activation budgets, the detector-to-power reference, area refinement,
combination/separation accounting, timing, existing online diagnostics and
existing single-bubble temporal energy checks.

`outputs/four_bubbles_staggered_power_cpu_smoke_n032/equivalence.json`
records a nine-event small CPU run, with starts 0/0.01/0.02/0.03 and t-end
0.08. Its primary catalogs/histograms/slices, all tracking records, per-group
power and segment energies agree online/offline; independent batch tracking,
batch power reduction, independently summed segment energies and final state
checks pass. This is a workflow smoke test, not the 64 cubed collision result.

Focused tests:

```sh
"$THESIS_PY" -m unittest \
  tests.experiments.test_source_activation \
  tests.experiments.test_group_power \
  tests.experiments.test_four_bubbles \
  tests.experiments.test_streaming_products \
  tests.time_stepping.test_callback_timing
```

## GPU run after commit and push

Preserve remote outputs before pulling. Leave the stash saved; do not apply
it over outputs now tracked by Git.

```sh
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before staggered four-source run" -- outputs/
git pull --ff-only
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
# Set CUDA_VISIBLE_DEVICES to a free working GPU on this host.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment
```

After the environment check and focused tests pass, use a fresh output path:

```sh
"$THESIS_PY" -m experiments.wind_bubble.run_four_bubbles \
  --num-cells 64 --num-analysis 21 --t-end 0.20 \
  --source-strengths 1.5 1 0.75 0.75 \
  --source-start-times 0 0.02 0.04 0.06 \
  --track-shocks --measure-group-power --verify-offline --require-gpu \
  --output-dir outputs/four_bubbles_staggered_iwr_n064
cat outputs/four_bubbles_staggered_iwr_n064/equivalence.json
```

Power products are under `online/tracking/power/`: `history.csv`, one JSON
per event (including an empty initial event), and `metadata.json`. Original
primary products and the existing group history retain their schemas.

## Review and completion gate

Require complete metadata, all 21 times, final-state agreement, exact
histograms and tracking records, power/energy agreement and batch checks.
Then inspect slices/surfaces, source flags, boundary clearance, per-group
area/power coverage and integration duration. Check branch resets and parent
ledgers on actual combinations. Compare the common t<=0.16 window with the
simultaneous unequal-strength run without claiming equal integrated source
input. The completed 64³ GPU run is now saved in
`outputs/four_bubbles_staggered_iwr_compgpu1_n064/`. All 21 online/offline
events, 66 group observations, power/energy and batch checks pass. The local
review is in `outputs/four_bubbles_staggered_power_review_n064/`.

The review confirms 39 integration-eligible observations, 27 integrated
intervals and four accepted combinations, all with fresh child integrals.
That strict review identified G07's missing accepted intervals despite
99.7–100% flux-area coverage. Schema-2 replays of the saved online and offline
catalogs now agree exactly and retain every original strict JSON/CSV value.
They provide 42 usable-surface intervals alongside 27 strict intervals.
G07's seven usable-surface intervals cover t=0.13–0.20 and yield 0.0272925
code units, with 100% observed-time coverage and 99.8719% integrated-area
coverage. Its strict result still has zero covered duration. All four
combination resets and parent ledgers pass. The replay is in
`outputs/four_bubbles_staggered_usable_energy_review_n064/`, with the separate
offline-catalog replay in `outputs/four_bubbles_staggered_usable_energy_reference_n064/`.

81 targeted tests pass. The additional nine-event 32³ CPU hydro run verifies
both diagnostics online/offline and against batch summation; its compact
checks are in `outputs/usable_surface_energy_validation_n032/`. No new GPU
hydro run was required for the saved 64³ sequence. This completes the bounded
coverage-reporting change; scientific conclusions must retain the measured
surface and time scope described above.

After copying the completed GPU run locally, produce the power/coverage review:

```sh
python -m experiments.wind_bubble.review_group_power \
  outputs/four_bubbles_staggered_iwr_n064 \
  --output-dir outputs/four_bubbles_staggered_power_review_n064
```

The saved earlier simultaneous unequal-strength case was replayed as an
additional branch-accounting exercise in
`outputs/four_bubbles_unequal_power_baseline_n064/`: 71 group observations,
43 eligible power observations, 25 integrated intervals, and five combination
children. It is a baseline accounting check, not the new staggered experiment.
