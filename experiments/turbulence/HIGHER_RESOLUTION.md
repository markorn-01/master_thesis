# Bounded 64³ periodic tracking check

## Purpose and status

The 32³ three-mode GPU comparison is complete: batched support reduces the
median complete-workflow time from 83.813 s to 27.654 s while preserving the
reference results. This next step checks the same workflow on a more detailed
flow. It is one validation run, not another optimization or timing benchmark.

The GPU run, copied-data review and animation are complete. The run is in
`outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events/`; the review
and animation are in its sibling `hydro_periodic_tracking_batched_review_...`
and `hydro_periodic_tracking_batched_animation_...` directories.

All 3,680 primary fields match exactly in local readback. All 537 reviewed
fingerprints match, and reference replay reproduces partitions, decisions,
IDs and statistics. Candidate-score roundoff is at most 1.777e-15, below the
unchanged 1e-12 reproduction precision. The GPU run records exact final gas
and driving carry, equal interval iteration counts and all 81 tracking records
exact. The recorded maximum mass relative error is 1.1921e-7.

There are 348 group observations across 129 segments: 73 have continuations
and 56 appear at one event only. T40 persists from t≈0.175 to 0.50 and is the
dominant connected network, not an independently established single physical
shock. At the final event, 21,706 of 21,840 samples belong to 14 retained
groups; 134 remain outside retained groups. Different counts from 32³ do not
establish convergence or improved physical identities.

The animation decodes to 81 frames at 2 fps, lasting 40.5 s. Initial,
combination, middle and final previews were visually inspected. This bounded
higher-resolution execution/output/tracking check is complete. There is no
new timing, stationarity, completeness, periodic energy or convergence claim.
Wind-in-turbulence integration is the subsequent task. Its explicit new runner,
local checks and pending GPU command are in [WIND_PILOT.md](WIND_PILOT.md).

The preparation record is retained below for reproducibility.
`outputs/hydro_tracking_n064_preparation/` contains the two configuration plans
and their comparison. Only `num_cells` differs between the current 32³ and
64³ plans. Eighteen focused existing runner, backend-integration and batched
support tests pass. No numerical implementation or acceptance threshold changes.

## Fixed setup

- 64³ physical cells, periodic hydrodynamics, no magnetic field or wind sources.
- Initial density 1, pressure 0.50, gamma 5/3; driving velocity 2, seed 42.
- CFL 0.4; 81 events from t=0 to 0.50, nominal interval 0.00625.
- Same separated hydro executable, periodic analyzer and 16-cell halo.
- Explicit batched support, checked against reference saved-catalog replay.
- Same grouping radius in cell widths, minimum sample count, normal-angle
  cutoff and two association gates. Association gates retain their existing
  domain-coordinate values; they are not rescaled when resolution changes.

The analyzer operates on 96³ cells including its periodic halo. Offline
verification retains 81 gas states on device, with about 424.7 MB of raw
five-variable float32 state payload, in addition to padded states, solver,
analysis, compilation and tracking allocations. This payload is not a GPU
peak estimate or a memory-feasibility guarantee. Complete gas snapshots are
not written to disk.

Increasing resolution changes the finite-resolution flow and the physical
distance covered by a cell-based grouping radius. Equal seeds do not imply
pointwise agreement across resolutions. The check compares online and offline
paths within the 64³ run; it does not require the 32³ groups or IDs to recur.

## GPU command

Commit and push the preparation, then choose a working free GPU. On that host:

```sh
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before 64-cubed turbulence check" -- outputs/
git switch phase6/hydro-turbulence
git pull --ff-only

export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Set CUDA_VISIBLE_DEVICES to the free GPU index before the following commands.
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment &&
"$THESIS_PY" -m experiments.turbulence.run_tracked_pilot \
  --num-cells 64 --num-analysis 81 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --periodic-analysis --track-shocks --support-backend batched \
  --verify-offline --require-gpu \
  --output-dir outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events

cat outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events/equivalence.json
```

Use a fresh output directory and keep failed reports. Do not retry with
weakened tolerances or changed physics to turn a failed check into a pass.
The runner's 64³ verification limit permits this configuration.

## Review after copying the completed run

```sh
python -m experiments.turbulence.review_tracked_run \
  outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events \
  --output-dir outputs/hydro_periodic_tracking_batched_review_iwr_n064_t050_81events

python -m experiments.turbulence.animate_tracked_run \
  outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events --fps 2 \
  --output-dir outputs/hydro_periodic_tracking_batched_animation_iwr_n064_t050_81events
```

The animation displays the saved online group IDs on original 3D detections,
an XY density slice with nearby samples, and group sample-count/Mach histories.
It introduces no new grouping or smooth mesh reconstruction.

## Finish this step when

1. The GPU run completes with finite positive flow and the existing mass check.
2. Primary products and histogram counts pass the unchanged comparison policy;
   final gas/driving states and interval iteration counts agree as recorded.
3. Batched online tracking agrees with reference saved-catalog replay.
4. Copied fingerprints, products and tracking replay pass local review; the
   81-frame animation decodes and initial, interaction and final views are
   inspected.

Report fragment persistence, combinations and dominant-network behavior from
the measured output, without prescribing a desired number of groups. A pass
completes this higher-resolution workflow check. It does not establish physical
shock identity, stationary turbulence, convergence, general runtime scaling,
periodic per-group power or accumulated energy. Full intermediate online gas
states are not captured; final-state equality cannot establish equality of
the entire trajectory. Wind-in-turbulence integration is the subsequent task.
