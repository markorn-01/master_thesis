# Longer periodic hydro evolution

## Purpose

Extend the accepted 32³ periodic startup check from t=0.10 to t=0.50, retaining
the 0.025 analysis interval (21 events). Keep ideal adiabatic hydrodynamics,
seed 42, driving velocity parameter 2, the same imported driver and primary
shock analyzer. The nominal driving correlation time is
`L/(k_driving * velocity) = 1/(2*2) = 0.25`; it is not a measurement of the
evolving flow's eddy time. Two such times do not establish stationarity.

## CPU preflight findings

| Case | Initial pressure | CFL | Outcome |
| --- | ---: | ---: | --- |
| 16³ coarse smoke test | 0.05 | 0.4 | Nonfinite flow before the t=0.20 output |
| 32³ intended extension | 0.05 | 0.4 | Nonfinite flow before the t=0.25 output |
| 32³ smaller-timestep control | 0.05 | 0.2 | Nonfinite flow before the t=0.25 output |
| 32³ warmer control | 0.50 | 0.4 | Completes t=0.50; all 980 saved-field comparisons pass |

A separate hydro-only reproduction, with the same initial conditions and
analysis-event boundaries but no shock-finder calls, also becomes nonfinite at
the t=0.25 target. The last valid recorded state is at t≈0.225. This establishes
that the failure occurs without shock analysis; it does not identify the first
invalid internal update or establish a precise stability mechanism. The
configured dt_max still has the previously documented unsplit-branch limitation.

`--cfl` now exposes the existing solver's CFL safety factor. Its default remains
0.4, and its actual value is recorded. No pressure floors, positivity switches,
driving equations, solver algorithms, detector thresholds or acceptance
tolerances were changed. Lowering CFL alone did not solve this cold-case
failure. The earlier short GPU startup pass remains valid within its scope.

The warmer control changes the physical initial pressure by a factor of ten;
its initial sound speed is higher by sqrt(10). It is a different, less strongly
supersonic setup, not a repair of the cold setup or a matching continuation of
the t=0.10 GPU realization. Its 21-event CPU check passes all 980 saved-field
comparisons (every saved field is exact), exact final gas/driving carry and 409
matching solver steps. Maximum recorded relative mass error is about 5.48e-6,
within the unchanged 1e-5 flow-health limit. No full intermediate online states
were captured. GPU replication of this longer warmer control has now passed;
the recorded result and local copy review are described below.

## Review figure

`python -m experiments.turbulence.review_evolution RUN --output-dir NEW_DIR`
reads histories and histogram files without running hydro. It checks matching
event times, finite positive gas measurements, missing-value conventions,
sample accounting, fixed histogram bins and the existing mass-health limit.
It writes a six-panel PNG and a JSON summary with input hashes:

1. Whole-box kinetic and internal gas energies. Internal energy contains
   reversible compression and heating; it is not the measured shock-flux integral.
2. Gas RMS local Mach, `sqrt(mean(v² rho/(gamma P)))`, with volume weighting.
3. Minimum and maximum gas density, showing the developing density contrast.
4. Detected surface-cell samples and numerically valid distribution samples.
5. Median and 16th–84th percentile shock Mach values.
6. Median and 16th–84th percentile directly sampled density ratios.

The last two panels count surface samples equally; they are not area weighted
or error bars. Missing measurements stay missing. Positive density ratios
above the uniform ideal-gas RH compression limit are not silently removed:
these remain direct ratios from the existing sampler in an inhomogeneous,
unsteady flow, not proof of an individually resolved RH shock. Histogram range
overflow is checked separately and remains included in percentile summaries.

The warmer CPU example has a peak of 6272 detected samples, declining to 3790
at t=0.50. Gas RMS local Mach peaks and then decreases while gas internal energy
keeps increasing. This is measured evolution of an adiabatically heated box;
it is not evidence of statistically stationary turbulence or the cause of
every individual change in detection count.

## Evidence and GPU replication

Curated reports, metadata and CSV histories are in
`outputs/hydro_turbulence_extension_cpu/`. Complete raw CPU outputs are retained
locally under ignored `.codex-build/turbulence_evolution_runs/`; they are not
included in the curated reports. The recorded full saved-product comparisons
were performed before curation. Reproduce into fresh directories to regenerate
raw sparse catalogs, slices and histogram files.

Figures and summaries:

- `outputs/hydro_turbulence_evolution_review_iwr_n032_t010/`: accepted short GPU run.
- `outputs/hydro_turbulence_evolution_review_cpu_n032_t050_warm_control/`: longer CPU control.

After committing/pushing and selecting a free GPU, replicate the warmer case:

```sh
"$THESIS_PY" -m experiments.turbulence.run_separated_pilot \
  --num-cells 32 --num-analysis 21 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 \
  --periodic-analysis --verify-offline --require-gpu \
  --output-dir outputs/hydro_turbulence_evolution_iwr_n032_t050_warm_control

cat outputs/hydro_turbulence_evolution_iwr_n032_t050_warm_control/equivalence.json

"$THESIS_PY" -m experiments.turbulence.review_evolution \
  outputs/hydro_turbulence_evolution_iwr_n032_t050_warm_control \
  --output-dir outputs/hydro_turbulence_evolution_review_iwr_n032_t050_warm_control
```

Do not launch the original cold t=0.50 case as a validated long-run setup.
Resolving its stability, periodic group tracking and performance measurement
are separate outstanding tasks.

The GPU run at revision `4a4722eede675c08ff745ef9841a3a94c498fe53` is recorded in
`outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control/`, with
its overview in the corresponding `hydro_turbulence_evolution_review_...`
directory. It passes all 980 saved-field comparisons, exact recorded final
gas/driving carry and 409 matching steps. Local readback finds every saved
field exactly equal, all 33 implementation fingerprints matching, canonical
periodic coordinates and all histograms reconstructed from the sparse samples.
The maximum mass-relative error over saved events is 5.96e-8. Complete
intermediate online gas states remain unavailable.

Measured GPU sample count peaks at 6272 at t=0.25 and ends at 3790. Median
shock Mach peaks at about 2.671 at t=0.20 and falls to about 1.835 at t=0.50.
The gas RMS local Mach peaks at about 1.669 at t=0.25 and ends at about 1.114,
while internal gas energy rises from 0.750 to 2.361. These histories show
evolution rather than established statistical stationarity. They do not prove
physical shock completeness or identify the cause of each detection change.
The next spatial review can use the saved density slices and surface catalogs
without another simulation, before porting grouping/tracking across the seam.

## Synchronized spatial review

`experiments.turbulence.animate_spatial` now pairs a 3D detected-sample view with
the saved XY density slice and nearby shock samples. The 21-event warmer GPU
animation is in
`outputs/hydro_turbulence_spatial_iwr_compgpu1_n032_t050_warm_control/`.
It has 21 decoded frames at 2 fps, fixed box/camera/color scales and previews at
t=0, 0.10, 0.25 and 0.50. No simulation or shock finder was rerun. Thirteen
focused spatial-selection and evolution-review tests pass.

The right overlay selects a periodic slab within ±0.5 cell of the saved plane
z=0.515625, not a projection of all 3D points or an exact mesh intersection.
The grayscale background uses the actual saved density slice, without display
smoothing. Shared Mach colors saturate above 6, with clipped-color counts
reported; values are not removed from the data. Invalid Mach remains visible
as magenta crosses. Every surface sample is displayed for this run.
The peak full-box event has 6272 samples and 170 selected slab samples; the
final event has 3790 and 136 respectively. Those different populations must
not be compared as if the slice contained all detections.

```sh
python -m experiments.turbulence.animate_spatial \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  --fps 2 --output-dir outputs/hydro_turbulence_spatial_repeat
```

The renderer uses canonical periodic sample positions, draws no connecting
edges and assigns no temporal identities. The next grouping work must use
periodic neighbor distances before adapting the existing temporal tracker;
this movie does not enable that functionality.

## Periodic spatial grouping

The next bounded step is now implemented and checked on the saved sequence;
see [`GROUPING.md`](GROUPING.md). The existing signed-normal graph accepts an
explicit periodic box while retaining its Euclidean default and frozen
1.5-cell/60°/20-sample settings. All 105 translation checks pass, and independent
all-pairs edge checks pass at t=0.10, 0.25 and 0.50. Twenty-seven focused/legacy
tests pass. Group-colored spatial animations use frame-local size-rank colors,
not temporal identities. At t=0.50, ordinary distances give 10 displayed groups
and periodic distances give 4. At peak activity, the rule forms one large
connected network, which must not be interpreted as one proven physical shock.
Spatial grouping alone assigns no temporal relations. The adjacent-matching
extension is described below; the remaining tracking stages are separate work.

## Bounded periodic adjacent matching

The adjacent-event matcher and maximum-five extension now accept explicit
periodic geometry; see [`MATCHING.md`](MATCHING.md). Fifty-two focused/legacy
tests, 35 saved-data translation checks and seven all-pairs support checks pass.
At the original physical gates, five continuation decisions agree across both
gates and twelve additional decisions pass the larger gate only. Unmatched
groups remain explicit; this matching stage alone assigns no persistent IDs. The old delayed-motion
stage rejects periodic results until it is ported. Spatial grouping plus
adjacent matching should therefore not be described as a completed periodic
temporal tracker.

## Conservative segment review

The checked saved associations now feed conservative T segment IDs and
sample-count/Mach histories; see [`SEGMENT_HISTORY.md`](SEGMENT_HISTORY.md).
Only one-to-one continuations accepted at both gates inherit IDs. The 36
group observations produce 31 segments: four segments have accepted temporal
intervals, and 27 have only one observation. The longest spans three events.
The 21-frame animation retains persistent segment colors and explicitly leaves
unsupported intervals disconnected. Thirty-six focused/legacy tests pass;
all 21 causal prefixes and original-row accounting checks pass. This adds a
reviewable saved-data history, not complete physical shock tracking or a
validated periodic online energy workflow.

## Cadence sensitivity result

The new warmer 32³ GPU sequence has 81 events at interval 0.00625. All 3,680
saved online/offline field comparisons pass and are exact on local readback.
Tracking all observations is compared with every fourth observation of this
same trajectory, using identical spatial partitions at common times. There
are 16 common-endpoint connections with dense sampling versus four with
decimation, including all four coarse pairs and twelve additional dense pairs.
The longest accepted span grows from about 0.050 to 0.375. This establishes
cadence sensitivity under the fixed method; it does not establish physical
shock identity. The long segment is the dominant connected network, while
many small segments remain short. See [`TRACKING_CADENCE.md`](TRACKING_CADENCE.md)
and the copied comparison's `local_review.json` for checks and limitations.
