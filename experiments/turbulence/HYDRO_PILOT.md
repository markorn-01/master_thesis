# Phase 6 first integration: upstream driving in the thesis hydro core

## Accepted startup execution path

Use `experiments.turbulence.run_separated_pilot` for the next source-free hydro
turbulence experiments. Its compact 32³ GPU run through t=0.10 at five events is
accepted for execution consistency: all 235 saved-field comparisons are exact,
the recorded final gas and event-level driving states are exact, and both modes
report interval counts [3,6,8,10] (27 steps). No barrier, step observer or full
online event capture is enabled. Readback verifies all 32 source fingerprints
and reconstructs all ten per-event Mach/density histograms from sparse catalogs.

Evidence: `outputs/hydro_separated_compact_iwr_n032/`, GPU JAX 0.6.2 / Python
3.12.16, run commit `bf91dba6809d4d83f379eb1b5a7ebcc639e9054f`.
The recorded final-state/driver comparisons were made during execution; their
full arrays are not retained in compact output and cannot be recomputed from
saved catalogs. Complete intermediate online gas states were not compared.

This closes the startup execution mismatch for this new runner/configuration,
not the earlier callback workflow. Those failed runs and the failed compiler
barrier remain preserved below. It is not stationary turbulence, physical
convergence, periodic shock completeness, grouping/tracking validation, an
energy-budget result or a performance benchmark. The static periodic-boundary
audit below now confirms missing/biased samples; opt-in correction and validation
are needed before longer box runs. The unsplit configured-dt_max limitation
remains separately documented.

## Scope and provenance

Import the five turbulence-driving source/license files from
https://github.com/leo1200/astronomix at commit
`09ca814980ec1f170f94febbfcd577b06ae762d3` without modification. Their exact
SHA-256 values and scope are recorded in
`astronomix/_modules/_turbulence_driving/UPSTREAM.json`. The separate
Astronomix and TurbGen MIT notices are retained there too.

This is a **component import**, not an upgrade of the whole solver to upstream
0.6.6. The downloaded upstream copy differs in 46 common Python files, adds
57, and lacks 50 thesis-only files, including our shock finder. The full
upstream dependency declaration requires JAX >=0.9.2,<0.10. The imported pure-JAX
component works in the existing validated JAX 0.6.2 environment, as checked
below; no installation or environment change was needed for this step.

Keep the existing FV hydro numerical core, shared analyzer, callback schedules,
wind strengths/start times, grouping and measured-energy implementations.
The new driving is opt-in and mutually exclusive with legacy turbulent forcing.
Existing runs leave it off. No MHD or full-core migration is part of this change.

## Adapter

The imported component maintains temporally correlated random Fourier modes,
with wave numbers 1–3 and a natural solenoidal/compressive mixture. Its state
is a separate `LoopState.driving_state`, leaving the legacy forcing fields
unchanged. After a hydro step the driver applies the upstream velocity kick
and bulk-momentum correction, followed by a ghost-boundary refill. The kick
leaves primitive density and pressure unchanged; it changes kinetic energy.
Subsequent hydro evolution can thermalize that kinetic energy.

Adaptive steps are limited to half the driving-pattern update interval, in
addition to CFL, diagnostics and source activation constraints. Fixed steps
must already obey that limit. Configuration finalization fills the driving
box/dimensions from the actual hydro grid.

The first supported adapter is single-device, native-JAX, 3D Cartesian,
ideal-gas FV hydro, in memory, forward mode, starting at t=0. Disk restart,
multi-device execution and differentiation are not ported/validated and are
rejected by this entry path. The imported component contains more general
facilities; their presence is not evidence of adapter validation.

## Pilot and interpretation

`run_hydro_pilot` starts a unit periodic box with density 1, pressure 0.05,
zero velocity, gamma=5/3, no winds and no magnetic field. Defaults are 32³,
five events over t=0–0.10, configured dt_max=0.005, driving velocity parameter 2,
seed 42, amplitude factor 1 and no automatic amplitude adjustment. This
velocity parameter does not guarantee the achieved speed or Mach number.
An adiabatic box heats as energy is injected, so its sound speed can evolve.
The nominal driving turnover time is 0.25; this is a short startup test,
not a stationary turbulent state or turbulence-scaling experiment.

The per-step trace subsequently exposed that the current unsplit FV CFL branch
does not apply `params.dt_max` (the split branch applies it conditionally).
Consequently the configured value above is not an enforced step bound in this
pilot. The separate driving half-interval cap, CFL and analysis schedule still
limit steps. The 16³ CPU trace starts with dt=0.0125. This behavior is preserved
for the paired diagnostic, not silently corrected while comparing the previous
setup. Trace reports include observed maximum dt separately from the setting.

The writer reuses primary surface catalogs, histograms and density/pressure
slices with an explicitly empty source list. No central injection sphere is
excluded. `flow_history.csv` records mass, kinetic/internal/total gas energy,
density/pressure extrema, volume RMS speed, RMS local Mach and net momentum.
The RMS local Mach is sqrt(mean(|v|²/(gamma P/rho))); it is a flow statistic,
distinct from the individual surface shock Mach estimates.

The current finder uses local **nonperiodic** sampling and excludes boundary
cells even though gas evolution is periodic. Online/offline agreement here
tests execution consistency, not complete periodic shock detection. Periodic
finder sampling and group association across box faces must be reviewed
before claiming complete turbulent-box surfaces, histories or heating budgets.
No group tracking or accumulated measured dissipated energy is enabled here.

## Checks completed locally

84 targeted tests pass: imported 3D acceleration fields against the saved C++
TurbGen reference (three spectral/projection cases), exact component hashes,
one-step hydro/kick agreement, driving timestep limit, zero-amplitude control,
invalid settings, callback timing, source activation, existing two/four-source
writers, shared analyzer, group power, streaming products and usable-surface
energy, plus analytic flow-summary and empty-source catalog checks.

Two CPU hydro runs using JAX 0.6.2 completed at 16³ and 32³, five events each:

| Check | 16³ | 32³ |
|---|---:|---:|
| Maximum relative mass drift over events | 1.31e-6 | 4.59e-6 |
| Online/offline scalar maximum absolute difference | 0 | 0 |
| Histograms, catalogs and slices | match | match |
| Flow histories | match | match |
| Final gas arrays | exact | exact |
| Finite positive density/pressure | pass | pass |

Compact artifacts are in
`outputs/hydro_turbulence_component_validation_cpu_n016/` and
`outputs/hydro_turbulence_component_validation_cpu_n032/`. Full gas snapshots
are held only by the small offline verification run and are not written.
These tests do not establish complete detection, convergence, or developed
turbulence. The resolution results must not be presented as a convergence
measurement based on two short pilots.

## Commands

From the thesis repository root, using its validated environment:

```sh
"$THESIS_PY" -m unittest \
  tests.physics_modules.test_turbulence_driving \
  tests.experiments.test_hydro_turbulence_pilot \
  tests.time_stepping.test_callback_timing \
  tests.experiments.test_source_activation

"$THESIS_PY" -m experiments.turbulence.run_hydro_pilot --preflight-only

# After selecting a free GPU; use a fresh output directory.
"$THESIS_PY" -m experiments.turbulence.run_hydro_pilot \
  --num-cells 32 --num-analysis 5 --t-end 0.10 \
  --verify-offline --require-gpu \
  --output-dir outputs/hydro_turbulence_pilot_iwr_n032

cat outputs/hydro_turbulence_pilot_iwr_n032/equivalence.json
cat outputs/hydro_turbulence_pilot_iwr_n032/checks.json
```

The upstream clone under `.codex-build/` is ignored. The imported component,
licenses, adapter, runner and tests are ordinary tracked thesis files once
committed, so GPU machines do not need that clone to run this pilot. Next:
repeat this bounded pilot on a GPU, review the periodic analysis boundaries,
then prepare the wind-in-turbulence experiment. A full upstream solver upgrade
remains a separate integration decision and has not happened here.

## GPU comparison failure: inspect saved products first

The first reported 32³ GPU trial reached all five events in both workflows,
but the strict comparison stopped at `slice_0002.npz: pressure`: 50/1024
values exceeded rtol=1e-6, atol=1e-8, with maximum reported violating absolute
difference 2.08616e-7. Identical printed counts/medians do not establish full
agreement. The cause and later-field differences are not established by that
first assertion. Do not report this trial as passed or silently widen tolerances.

Inspect all saved products without another simulation:

```sh
python -m experiments.turbulence.audit_pilot_comparison \
  outputs/hydro_turbulence_pilot_iwr_n032
```

This writes `comparison_audit.json` and prints every failing field, including
histogram/discrete changes, non-finite pattern changes, scalar/flow histories,
and floating errors relative to the unchanged strict bounds. Original outputs
and metadata are not changed. A failed run without `equivalence.json` has no
completed final-state comparison; saved slices cannot establish full-state
agreement. The readback audit is diagnostic and does not change acceptance.

The copied GPU products have now been audited in
`outputs/hydro_turbulence_pilot_iwr_n032/`. All 235 saved array/table fields
were checked: 23 fail the original strict policy; histograms, grid indices
and validity flags are exact, and all global flow histories pass. At t=0.10
one downstream sampling distance changes by 0.25 cell and its density ratio
changes by about 0.142%, despite the same detected cell. Smaller differences
also occur in normals, Mach, flux and positions. The cause of that discrete
sampling change is not established by exported catalogs alone. The next
focused check must compare full evolving states and replay analysis on the
same input states; this readback is not an accepted equivalence result.

## Focused state/analysis separation check

The pilot now has an explicit `--audit-verification` mode, requiring
`--verify-offline`, at most 32³ cells and at most nine events. No physics,
driving, sampling or acceptance tolerance is changed. The additional checks
are:

1. Capture every complete physical state analyzed in the online callback.
2. Compare those states, per gas variable at every event, with the independent
   stored-state evolution, including the final gas arrays.
3. Run standalone analysis on exactly the captured online states; record
   input hashes to verify identical input lineage. Repeat that standalone
   analysis with the same compiled function and the same arrays.
4. Repeat stored-state evolution with the same compiled setup, comparing
   all states, final arrays and solver iteration counts.
5. Write every result before any final strict assertion. A mismatch leaves
   failed metadata and a failed `equivalence.json`, together with the
   complete `verification_detailed.json`; it is not converted into a pass.

There are three short hydro evolutions (one online, two stored-state controls)
and four sets of diagnostic outputs (online, independent offline, and two
standalone replays). Repeated analysis lines in the log are expected. Complete
states are saved under `validation_states/` with a hash manifest. These are
validation-only storage/transfers and must not count as compact online output
or an online performance benchmark.

Capturing states changes the compiled recording graph. A passing instrumented
run does not retroactively make the original GPU run pass or alone establish
why that run differed. The initial failed output is preserved separately.
The state checks distinguish different inputs from differences in analysis
of identical inputs; they do not identify a compiler optimization by name.

Local validation: 16 focused tests pass, including deliberate early-state
and identical-input analyzer errors in the same test, verifying that both
failures are reported even when final states agree. A five-event 16³ CPU
run passes all full-state, lineage, identical-input and repeatability checks;
its artifacts are in `outputs/hydro_turbulence_verification_cpu_n016/`.

After committing/pushing, use a fresh GPU output path:

```sh
"$THESIS_PY" -m experiments.turbulence.run_hydro_pilot \
  --num-cells 32 --num-analysis 5 --t-end 0.10 \
  --verify-offline --audit-verification --require-gpu \
  --output-dir outputs/hydro_turbulence_verification_iwr_n032

cat outputs/hydro_turbulence_verification_iwr_n032/equivalence.json
```

Read `evolving_states_match` and `identical_input_analysis_matches` separately,
then the two repeatability flags and `findings`. A false overall result is a
diagnostic outcome, not permission to relax the policy automatically.

## Per-step evolution trace

The copied GPU audit establishes different evolving inputs and matching analysis
of identical inputs. It does not record intermediate step clocks or driver state.
Use `--trace-evolution` with `--verify-offline --audit-verification` for the next
bounded diagnostic (at most 32³ and nine events).

An optional `step_observer` in the in-memory time integrator records, after each
step, the actual start/end time, dt, OU pattern index, complete OU phases, driving
key and amplitude, and unpadded gas arrays immediately after hydro and after the
driving kick. The same observer is used for online and stored-state evolution,
including the stored-state repeat. Ordered callbacks are synchronized before
switching output directories. Without the observer, no per-step recording is
added. No driving, hydro, shock-finding equation, or tolerance is changed.

`step_trace/<workflow>/steps.csv` is a readable timestep history. Associated
`step_*.npz` files retain the actual arrays, with hashes in
`step_trace/manifest.json`. `step_trace_comparison.json` records schedule, pattern,
driving-state, post-hydro and post-kick agreement separately, including the first
nonexact step and the first step that fails the original tolerance. Step counts
are also checked against the stored integrator iteration counts. The existing
`equivalence.json` keeps its strict comparisons and includes a trace summary;
its `passed` flag remains the existing state/product acceptance result.

This observer changes the compiled recording graph. A passing trace cannot make
the earlier uninstrumented run pass, and a first differing substep does not by
itself identify a compiler optimization. In particular, equal event times do not
prove equal intermediate timesteps, and equal OU indices do not prove equal OU
phases or gas updates. The separate checks distinguish these possibilities.

This is a short diagnostic, not a benchmark. It transfers and saves complete
gas arrays each step, so its runtime, memory and disk usage must be excluded from
compact-output and performance claims. Use a fresh output directory:

```sh
"$THESIS_PY" -m experiments.turbulence.run_hydro_pilot \
  --num-cells 32 --num-analysis 5 --t-end 0.10 \
  --verify-offline --audit-verification --trace-evolution --require-gpu \
  --output-dir outputs/hydro_turbulence_step_trace_iwr_n032

cat outputs/hydro_turbulence_step_trace_iwr_n032/equivalence.json
```

The comparison files are saved before the final strict assertion. Keep failed
runs as evidence and inspect their trace rather than relaxing tolerances.

## Compact hydro/driving boundary control

The GPU step trace made the online trajectory match the previous stored-state
trajectory exactly at all five saved events. A full per-step observer is too
expensive to treat as the normal compact workflow. The next bounded control is
an opt-in `--hydro-driving-barrier` (`SimulationConfig.turbulence_driving_barrier`,
default false). Immediately before the driving kick it applies
`jax.lax.optimization_barrier` to the hydro gas array. JAX 0.6.2 documents this as
a value-preserving compiler boundary that blocks operations/fusion across it.
It performs no host callback, transfer or output. It does not promise exact
agreement between different whole-program compilations; this is a candidate to
test, not an established fix. Performance and differentiation are not validated.
The imported upstream driver, physics, numerical thresholds and acceptance
tolerances are unchanged. The existing unsplit `dt_max` behavior is preserved.

Run the control and candidate in fresh processes, on the same selected GPU:

```sh
"$THESIS_PY" -m experiments.turbulence.check_driving_boundary \
  --num-cells 32 --require-gpu \
  --output-dir outputs/hydro_driving_boundary_iwr_n032

cat outputs/hydro_driving_boundary_iwr_n032/boundary_comparison.json
```

Each child uses five events through t=0.10 with only `--verify-offline`; neither
`--audit-verification` nor `--trace-evolution` is enabled. No full online event
states or per-step states are captured. Offline reference snapshots still live
on device for the verification, but are not saved as gas files. The final full
online gas state is transferred for its explicit comparison.

The compact verifier now writes all saved-product comparisons and the final
full-state comparison before asserting, including a failed `equivalence.json`.
It does not claim that intermediate complete gas states were compared.
`boundary_comparison.json` distinguishes a completed experiment from a successful
candidate: a strict failure in the control does not skip the candidate. Missing
results or unrelated exceptions mark the paired experiment incomplete. Both
passing is not evidence that the boundary is necessary; a candidate failure is
not accepted. No default is changed automatically.

Local 16³ CPU controls pass for both settings, with 235 saved-field comparisons
and exact final gas states. This verifies the paired workflow on CPU; it does
not establish that the candidate removes the GPU mismatch. Artifacts are in
`outputs/hydro_driving_boundary_cpu_n016/`.

## Separate hydro evolution from analysis

The paired 32³ GPU boundary test failed in both cases. Readback found the same
23 failed fields, identical online final hashes across control/candidate, and
identical offline final hashes across control/candidate. All saved fields are
also exact across cases within each workflow. The barrier is not an observed
fix and stays disabled.

The next opt-in runner is `experiments.turbulence.run_separated_pilot`. It
compiles one hydro-advance executable without analysis, observers or snapshot
buffers. The host calls that executable to reach each analysis time, then calls
a separately compiled version of the same single-state analyzer. Both online
and retained-state reference runs reuse the same hydro executable. Online
analysis occurs between intervals; the reference retains states in device memory
and analyzes them after evolution. Compact files are written in both cases.

The entire padded `LoopState` is preserved on device between intervals, including
the OU phases, pattern index, random key and amplitude state. It is initialized
once per realization; it must not be reconstructed from just the gas state.
Absolute simulation time is carried between calls. This experimental helper
uses the existing integrator core and is in-memory continuation, not a port of
the public disk/restart interface. It supports the fresh, source-free, adaptive
hydro pilot only. It rejects the step observer and barrier candidates.

Normal mode records actual times, compact products, final full-state agreement,
event-level driving-carry agreement and per-interval iteration counts. It does
not capture complete intermediate online states. Optional `--audit-verification`
adds event-state capture, identical-input analyzer replays and a repeated
retained-state run, outside the already compiled hydro executable. It adds no
per-step recording. CPU audit and compact outputs match exactly for all saved
fields in the 16³ check. Forty-nine relevant tests pass, including a deliberate
reseed error, a zero-driving control and continuation compatibility with the
existing solver in double precision before the first OU pattern switch.

This changes dispatch and compilation boundaries. It is not guaranteed to
reproduce the old whole-program trajectory bit-for-bit: an 8³ float32 probe
showed small differences beyond the old strict policy, and a double-precision
probe diverged near an OU pattern switch (recorded in the CPU audit artifacts).
Neither is relabeled an equivalence pass. No forcing equation or threshold was
changed. Equal seed values alone do not establish equal finite-precision
stochastic trajectories across different clocks/compiled programs.

Sharing an executable is intentional execution/data-handling validation; it is
not independent validation of hydro physics. The old failed results remain
failed. The unsplit dt_max behavior, nonwrapping shock-finder limitation and
short startup scope remain. Host dispatch/synchronization introduces a new cost
that needs fresh measurement; previous benchmark timings do not cover this mode.
Neither performance nor stationary turbulence is established by this check.

After selecting a free GPU, test the normal compact mode first:

```sh
"$THESIS_PY" -m experiments.turbulence.run_separated_pilot \
  --num-cells 32 --num-analysis 5 --t-end 0.10 \
  --verify-offline --require-gpu \
  --output-dir outputs/hydro_separated_compact_iwr_n032

cat outputs/hydro_separated_compact_iwr_n032/equivalence.json
```

If the compact check fails, keep its detailed report; do not enable extra
recording and present that result as a fix to compact execution.

## Periodic-boundary shock audit

`experiments.turbulence.audit_periodic_shocks` tests one known Mach-5 planar RH
jump with a smooth expansive return, creating a consistent periodic initial
field. It does not evolve hydro or claim a global steady solution. A second
case broadens the jump over two cells as a controlled numerical profile. The
test rolls these fields across all three axes and the periodic seam, including
transverse translations. It checks zones, surface masks, normals, refined
positions, primary profile Mach, sampled pressure/density, sampling distances
and thermalization flux at the original domain cells.

The 32³ CPU audit compares 42 native cases with 42 wrapped-halo controls. All
positive controls pass, and five targeted unit tests pass. The unchanged native
finder misses the sharp shock at the seam. Even an interior plane has only
900 samples instead of 1024, because its transverse outermost cells are removed.
For a two-cell ramp one cell from the seam, median Mach is 1.96968 instead of 5.
A sharp shock near the opposite edge can have correct Mach but a half-cell
position error. Native masks fail translation equivalence as well.

The halo control periodically copies twelve cells around the field, uses the
unchanged primary analyzer at the same spacing, and crops back to the original
box. It recovers 1024 samples, the known refined plane, Mach 5 and sampled
density ratio 25/7 in all cases; translated masks and primary surface fields
agree. Two halo widths also agree in a broadened-seam unit check. This control
does not yet modify the production analyzer, exported endpoints, grouping or
tracking. It is not validation for arbitrary oblique/curved shocks, mixed
boundaries, stationary turbulence, alternative Mach estimators or performance.

Evidence and inspected figure: `outputs/periodic_shock_audit_cpu_n032/`.
Reproduce on CPU:

```sh
python -m unittest tests.experiments.test_periodic_shock_audit
python -m experiments.turbulence.audit_periodic_shocks \
  --resolutions 32 --output-dir outputs/periodic_shock_audit_new
```

## Opt-in periodic analysis

The separated runner now accepts `--periodic-analysis`. It periodically copies
sixteen cells around the physical state before running the existing detector
and bounded samplers, then crops every output grid back to the physical box.
Surface counts are recomputed after cropping, so halo copies are not counted.
The halo covers the current ray searches, candidate offsets and interpolation
probes; changes to those stencil bounds require reviewing the halo bound.
Hydro evolution and forcing are unchanged. The old nonwrapping analysis remains
the default, including for the existing wind-bubble runners.

This mode currently requires an unpadded Cartesian 3D hydro grid with at least
16 cells per axis, periodic gas boundaries on all axes and no wind sources.
The device helper returns the primary Mach/flux and sampled states; its periodic
sample tuple additionally includes the actual center, downstream and upstream
query coordinates in padded array-index units. The host adapter also crops its
existing diagnostic alternatives and uses minimum-image radial distances.
Those alternatives have not received the same periodic validation as the
primary estimator. No Mach relation or detection threshold was changed.

Periodic catalogs use schema 4. Positions and sampling endpoints are wrapped
into `[0,L)` on each axis, with `*_unwrapped` fields preserving the local ray
image. They use the sampler's actual float32 query coordinates, converted to
float64 before subtracting the halo origin. Rebuilding endpoints from distances
on the CPU introduced small coordinate errors; the initial failed readback is
retained alongside the corrected report. Numerical sampling validity remains
separate from geometry validity. No rows are removed merely for crossing the
coordinate cut. The history's boundary-clearance field is distance to that cut,
not distance to a physical wall.

Six new targeted tests and the existing regression checks cover seam and
corner translations, all three axes, sharp/broadened planar jumps, physical-grid
cropping, endpoint interpolation and the unchanged legacy analyzer interface.
On one saved 32³ pilot state at t=0.10, native analysis finds 1382 samples and
periodic analysis finds 1495, including 137 in the outermost grid layer. These
are detected sample counts, not counts of physical shock objects. Independent
NumPy interpolation at all 1495 valid exported endpoints recovers pressure and
density within the unchanged relative/absolute tolerances `1e-6`/`1e-8`.
The input is from the earlier GPU step-trace experiment, not a full state from
the accepted compact run (which did not save complete intermediate states).
See `outputs/periodic_analysis_saved_pilot_cpu_n032/`.

The 16³ CPU separated compact run passes all 260 saved-field comparisons, exact
histogram counts, exact final gas and driving carry, and equal interval step
counts `[2,3,4,5]`. Its final gas hash also matches the earlier native-analysis
CPU control. Complete intermediate online states were not recorded. Evidence:
`outputs/hydro_periodic_compact_cpu_n016/`. This is startup workflow validation,
not stationary turbulence, physical convergence or performance validation.

This halo implementation has a temporary memory cost: at 32³, the analyzer
operates on 64³ grids. Nine additional fixed-shape coordinate grids transfer to
the host before sparse packing. Periodic grouping, tracking, meshing and
per-group energy remain unported; the writer rejects periodic tracking/power
requests rather than silently applying Euclidean distances across the seam.

After committing and pushing, run one normal compact GPU check before extending
the duration or resolution. Use a fresh output directory:

```sh
"$THESIS_PY" -m experiments.turbulence.run_separated_pilot \
  --num-cells 32 --num-analysis 5 --t-end 0.10 \
  --periodic-analysis --verify-offline --require-gpu \
  --output-dir outputs/hydro_periodic_compact_iwr_n032

cat outputs/hydro_periodic_compact_iwr_n032/equivalence.json
```

### Accepted periodic GPU startup check

`outputs/hydro_periodic_compact_iwr_compgpu1_n032/` records the successful normal
compact run on compgpu1 GPU 1, revision
`1cb98838cb9daec3f92d4a6a16ff7a5f9c2d6f34`, JAX 0.6.2. All 260 saved-field
comparisons pass; local readback finds every saved field exactly equal. The
recorded final gas and driving carry are exact, and both workflows use interval
step counts `[3,6,8,10]`. The reported 11 targeted GPU tests passed. All 33
recorded implementation fingerprints match local sources after copying.
Histograms reconstruct from the catalogs, and periodic coordinates obey the
stored wrapping convention. There are 1495 final surface samples, including
137 in the outermost layer, with valid sampling and known endpoint positions.

This completes the small GPU execution/output check of the periodic option.
It does not establish stationary turbulence or physical completeness. Complete
intermediate online gas states were not captured; the local copy review does
not independently repeat the recorded final full-state comparison. Before
adding periodic grouping/tracking, extend the source-free pilot duration at
fixed resolution and inspect flow histories and the evolving shock population.

The bounded extension and its stability controls are now documented in
[`EVOLUTION.md`](EVOLUTION.md). The cold setup fails locally near t=0.25 even
without shock analysis; a distinct warmer-pressure control completes to t=0.50
on CPU. Use that document's explicit setup and validation scope rather than
assuming the short startup pass establishes long-time gas stability.

The distinct warmer 32³ control has also passed the 21-event t=0.50 GPU check
and local copied-product review: all 980 saved fields match exactly, with exact
recorded final gas/driving carry and 409 matching solver steps. Evidence is in
`outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control/` and its
sibling evolution-review directory. The internal-energy increase and changing
Mach/sample histories do not establish stationary turbulence; the cold-case
instability and periodic grouping/tracking remain separate open work.
