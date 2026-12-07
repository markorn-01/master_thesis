# Bounded Phase 6 finish plan

## Current meeting instructions — 7 December 2026

These instructions supersede the earlier completion/stop statements below;
the 32³/64³ checkpoints remain historical pilot evidence.

- Thesis production simulations and their final figures/results must use
  **at least 256³ cells**, following the meeting with Tobias. Plan to rerun
  the thesis simulation cases at that resolution; do not present the existing
  low-resolution pilots as the final production application. Small unit and
  analytic regression controls remain useful for development.
- Investigate and optimize the tracking/power/energy overhead before the
  production reruns. Profile the current batched four-wind path by stage,
  preserve grouping/association/quality rules, and verify unchanged products.
  Measure improvements with the same workflow benchmark; do not infer a GPU
  speedup from an instrumented local replay or from changing cadence/criteria.
- Check GPU memory and surface-catalog/neighbor-query growth for 256³ before
  launching long production runs. The existing small-grid stored-state
  verification cannot simply be expanded into retaining every 256³ state.
- For meetings and the thesis, use selected-time views with **detected surface
  samples and observed groups side by side**, rather than relying on GIFs.
  Keep the same camera, bounds and event time so that grouping is visible.
- Explain the algorithm with short pseudocode, explicit criteria and code
  references. Refactor costly steps into named, reviewable reductions; keep
  display geometry separate from the samples used for power/energy.
- Colors identify connected geometric groups and their accepted temporal
  segments. They are **not** a classifier of wind-produced versus background
  shocks. Spatial grouping uses periodic distance <= 1.5 grid spacings,
  signed-normal angle <= 60 degrees, and a retained size >= 20 samples.
  Near-source selection is a separate display query within periodic radius
  0.125; it does not change grouping or establish source ownership.

Initial investigation on 7 December: instrumented local replay of all 73
saved 32³ four-wind catalogs reproduced partitions, tracking decisions and
statistics, and exact energy records (candidate-score roundoff <= 3.56e-15).
Temporal matching took 3.643 s of 6.957 s receiving time (52.4%); power
reduction took 1.691 s (24.3%); scalar energy accumulation took 0.009 s
(0.13%). Nested neighbor support and patch geometry account for most of
those two stages. Prioritize reuse of searches across gates, array operations
in support aggregation, and patch-geometry reduction before low-level integral
optimization. Evidence: `outputs/phase6_four_wind_host_profile_n032/profile.json`.
These are instrumented Mac CPU replay measurements, excluding catalog reads
and comparisons, **not** GPU timings or an allocation of the 10.60 s overhead.
No production algorithms, acceptance rules, or tolerances changed in this audit.

The authorized host optimizations, exact old/new replay comparison, and
256³ memory/benchmark commands are documented in `HOST_OPTIMIZATION.md`.
The historical baseline manifest stays unchanged. `HOST_REDUCTIONS.json`
explicitly versions the optimized host files and the subsequent bounded-memory
profile sampler; all other historical
source/evidence fingerprints remain enforced. This is a new implementation
version with the same grouping/association/quality rules.

Checked locally on 7 December: complete old/new host writer replays reproduce
all partitions, tracking records and energy exactly, including one excluded
warmup and three measured repetitions per version. Medians fall from
6.128 to 4.568 s at 32³ and 53.735 to 36.943 s at 64³ (1.34×/1.45× host
speedup). The 56-test focused suite, a small full memory-probe command, and
the diagnostics/tracked benchmark command with reference verification pass.
Evidence: `outputs/phase6_host_optimization/`. **The actual 256³ GPU memory
probe and production benchmark remain pending.** Do not substitute these
local replays for the required GPU measurements.

The first 256³ GPU probe subsequently failed in the analyzer, before tracking,
requesting one 21.07 GiB allocation. Profile candidates are now processed
sequentially with unchanged selection/tie/validity rules. See
`HOST_OPTIMIZATION.md` and `outputs/phase6_streamed_profile_memory/` for the
failure and local regression/memory evidence. A successful 256³ GPU rerun and
production benchmark are still required; no GPU fit is inferred from CPU plans.

Approved scope: freeze the functioning pipeline, complete one defined
multi-wind turbulent application, finish presentation/cost evidence, and write
the results and limitations together. Further feature work must serve one of
these completion criteria.

## 1. Frozen baseline

Baseline commit: `27763732624fdd84fbae9a728f03a615ed03cadb`.
`outputs/phase6_frozen_baseline_2026_12_02/baseline.json` pins 59 source
fingerprints and eight accepted evidence files. Existing source-free,
single-wind, periodic-power/energy and visualization implementations remain
unchanged. New application adapters are explicit additions.

Separate the claims:

| Claim | Existing evidence | Limit |
| --- | --- | --- |
| Execution consistency | Live 32³ single-wind GPU run: 2,902 exact primary comparisons, 61 exact tracking/energy events; fresh local readback | Not independent hydro physics or complete-trajectory validation |
| Geometric tracking | Periodic controlled motions/branches and saved-catalog replay | Connected groups may contain several sheets; IDs are geometric segments |
| Measured dissipation | Planar heating controls, periodic area controls, independent scalar integration/branch checks | Usable changing subsets, not complete shock energy, wind ownership or a conserved gas-energy budget |
| Performance | Three-mode source-free 32³ benchmark, optimized tracking 3.03× faster than reference | Not the cost of the new four-source full workflow or general scaling |
| Physical interpretation | Gas/surface context, coverage and unresolved cases shown explicitly | No stationary turbulence, all-shock completeness or unique source ancestry claim |

Freeze grouping radius 1.5 cells, signed-normal angle 60°, minimum retained
size 20, physical temporal gates 1.5/64 and 2.5/64, maximum five partners,
shared-only inheritance, branch resets and existing quality rules. No
periodic delayed-support model or detector tuning is added for this application.

## 2. One fixed application

Use the Phase-5 tetrahedral positions:

| Source | Position | Strength | Absolute start |
| --- | --- | ---: | ---: |
| S1 | (0.375, 0.375, 0.375) | 1.5 | 0.25 |
| S2 | (0.625, 0.625, 0.375) | 1.0 | 0.27 |
| S3 | (0.625, 0.375, 0.625) | 0.75 | 0.29 |
| S4 | (0.375, 0.625, 0.625) | 0.75 | 0.31 |

Periodic ideal-gas hydrodynamics, initial density 1 and pressure 0.50,
gamma 5/3, CFL 0.4, driving velocity 2, seed 42. Driving continues throughout.
Injection radius is 0.0625; terminal speed 10. Run 0–0.45 with 73 diagnostic
events (interval 0.00625). Active source ages at the end are the same
0.20/0.18/0.16/0.14 as the Phase-5 staggered experiment. Nominal base mass
parameter is 0.1 at 32³, consistent with the accepted Phase-6 single-wind
pilot; this is not a matched-source-budget comparison against Phase 5.

The main run is 32³. One 64³ control uses the same fixed setup, schedule and
per-source **discrete** mass/mechanical coefficients from the 32³ metadata.
Correct the mass parameter for discrete mask-volume differences; do not
mistake changed injection for resolution behavior. Higher-resolution IDs need
not match the 32³ IDs. The control assesses changes in measured geometry,
fragmentation and coverage; two resolutions do not establish convergence.

Save normal compact products and live tracking/power/energy. Add two XY and
two XZ density/pressure/velocity planes through the source levels 0.375 and
0.625 to interpret the detected surfaces. These are slices, not projections.
Source positions/strengths/activation remain separate from shock identities.
Only active injection spheres are excluded; endpoint overlap flags are per
source and their union controls power validity.

### Acceptance and interpretation

- Finite positive flow and the unchanged prescribed discrete-mass health bound.
- Original within-run strict primary/final-state/driving checks, exact discrete
  histograms/indices, reference tracking replay, power reduction and independent
  energy/branch bookkeeping. Check the additional planes too.
- Validate copied fingerprints and complete event counts.
- Inspect the fixed pre-activation, intermediate and final events near
  t=0.24375, 0.35 and 0.45, plus accepted branches where present.
- Report retained/gray samples, component sizes, dominant-group fraction,
  continuation lengths, gate-specific relations, source-overlap exclusions,
  usable area/time coverage and measured segment power/energy.
- Assess whether each source neighborhood remains a separate component or
  joins an extended network. Use the same fixed diagnostic neighborhoods at
  both resolutions; a neighborhood does not assign physical wind ownership.
- A merged network, isolated fragments or no accepted combination are valid
  outcomes. No required number of groups, matching IDs, desired collision time
  or desired energy curve is an acceptance condition.

If execution fails, diagnose that failure once before changing numerical
parameters. Preserve failed evidence. If execution passes but physical
separation is insufficient, document the specific under-segmentation or
association limitation rather than extending the algorithm indefinitely.

## 3. Presentation and cost evidence

After accepting the application, create one synchronized spatial/measurement
animation and one slice/context figure using the fixed events above. Original
points remain the measurement reference. Add periodic display smoothing only
if the selected surfaces cannot be interpreted adequately; test it against
raw samples and known close-sheet/seam cases, and reject unsupported triangles.
Display geometry never supplies measurement area or heating.

Run one final benchmark of this exact configuration: diagnostics versus the
same diagnostics plus batched tracking and live power/energy. Compile once,
one excluded warmup, three measured repetitions per mode; compare gas/driving
hashes, primary products and repeated energy records outside timings. Report
runtime, output payload and qualified GPU/host memory measures. No new
optimization is necessary for acceptance; remaining overhead is a result.

## 4. Write and stop expanding

Write methods, the application result, controlled validation, performance and
limitations together. Distinguish reproducibility from physical truth, group
connectivity from unique shock identity, and accumulated measured energy from
complete/source-owned dissipation. Include the cold-case stability limit and
the lack of established stationarity/convergence where relevant.

Completion requires the accepted main/control application, inspected figures,
one final cost comparison, and a consistent thesis results/limitations draft.
MHD, general solver migration, arbitrary restart/multi-GPU support, new ancestry
algorithms, automatic wind attribution and parameter surveys are out of scope.

## Checked checkpoint on 2 December 2026

- Baseline frozen; all 59 source and eight evidence fingerprints still match.
- Actual 32³ application and matched-budget 64³ control passed on CPU through
  all 73 events. Both have 3,539 exact primary field comparisons, exact extra
  planes/final states/driving, reference tracking and fresh power/energy checks.
- Fixed context views and synchronized 73-frame animations were inspected.
  Original points plus gas slices are the selected display for this application;
  no new periodic mesh is required to show the measured separation limits.
- The final 32³ CPU benchmark passed: three measured repetitions per fresh
  worker after one excluded warmup, with checks outside timings. Medians are
  64.89 s (diagnostics) and 73.51 s (tracking plus live power/energy), or 13.3%
  added runtime. These are CPU measurements; GPU and 64³ costs are unmeasured.
- Results and limitations are drafted together in
  `reports/phase6_four_wind_results.tex`. Curated reports and figures are in
  `outputs/phase6_four_wind_preparation/`.

The 64³ control retains compact near-source segments alongside an extended
pre-wind network. This supports a bounded geometric application, not unique
wind attribution or complete physical separation. No new algorithm or
parameter search is planned to make this result look like four isolated objects.

## Checked GPU completion on 3 December 2026

The fixed 32³ application, matched-budget 64³ control and three-repetition
32³ benchmark completed on `compgpu1`. The benchmark device was an NVIDIA
TITAN Xp, using JAX 0.6.2. Copied source/product fingerprints, both application
readbacks, reference tracking, fresh power/energy reductions and independent
scalar/branch accounting passed without changing rules or tolerances.

Both application runs have 3,539 exact primary comparisons and 73 exact
source-plane events. Final gas/driving equality was checked on the GPU;
complete final arrays were not copied for an independent local comparison.
Local association-score reproduction differs by at most 3.56e-15 within the
existing 1e-12 bound; partitions, decisions and group statistics reproduce.

The GPU control has 20,467 final selected samples, 13 retained groups and
161 gray samples. The dominant pre-wind segment contains 94.2% of selected
samples. Four compact near-source segments have accepted durations of
0.181/0.131/0.119/0.100. Their proximity does not establish source ownership
or independently identify them as forward/reverse physical shocks.

GPU benchmark medians are 9.13 s for diagnostics and 19.73 s with tracking
and live energy: 10.60 s or 116.1% added time, excluding compilation/warmup.
This is the measured final-configuration overhead; no further optimization
cycle is required for acceptance. The earlier CPU timings remain separate.

Final GPU figures, checked animation and curated reports are in
`outputs/phase6_four_wind_gpu_validation/`. The thesis results/limitations
draft now uses these GPU measurements. The bounded experiment and evidence
work is complete; remaining work is reviewing and integrating the draft and
figures into the thesis. No additional runs, parameter surveys or algorithms
are planned within this finish plan.
