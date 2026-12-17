# Full-interval online periodic tracking check

## Completed GPU result

The compgpu1 GPU32 run is complete in
`outputs/hydro_periodic_tracking_iwr_n032_t050_81events/`.
Its 81-event primary/tracking comparisons pass. Local readback finds all
3,680 saved primary fields exact and reproduces all partitions, IDs,
relationships and statistics. The original GPU comparison reports all 81
tracking records exact; local replay has four candidate-score records with
roundoff ≤3.553e-15, below the existing reproduction tolerance. No tracking
acceptance rule changed.

The local review is in
`outputs/hydro_periodic_tracking_review_iwr_n032_t050_81events/`.
The completed animation is in
`outputs/hydro_periodic_tracking_animation_iwr_n032_t050_81events/`:
81 decoded frames at 2 fps, duration 40.5 seconds. Initial, combination and
final previews were visually inspected. This bounded integration/visualization
step is complete for the tested configuration.

There are 144 group observations across 54 segments: 19 have continuations
and 35 appear at one event only. T35 is observed continuously from t=0.125
to 0.50 (61 observations). It represents the dominant connected geometric
network, not one independently established physical shock. Per-group power,
energy measurements and tracking performance remain outside this check.

The next bounded measurement compares diagnostics alone with diagnostics plus
live tracking on this same setup. See [TRACKING_BENCHMARK.md](TRACKING_BENCHMARK.md)
for the benchmark, verification policy and GPU command. The first GPU cost
measurement and its local host profile are now complete, as recorded there;
the next target is speeding up neighbor-support construction without changing
the accepted model.

## Bounded objective

Extend the accepted live-tracking integration from 25 events through t=0.15
to 81 events through t=0.50 on the same 32³ periodic hydrodynamic setup.
The analysis interval remains approximately 0.00625. Pressure 0.50, seed 42,
CFL 0.4, driving velocity 2, the solver, periodic analysis and all tracking
rules remain unchanged. No power/energy measurement or new clustering is added.

The prepared schedule and the physical settings checked in
`outputs/hydro_online_tracking_long_run_preparation/setup_comparison.json`
match the accepted untracked 81-event cadence experiment. This preparation
comparison establishes setup agreement; the completed result is recorded above.

## Preparation completed

- The 81-event runner preflight passes.
- 21 tests pass: four animation-membership/causality checks, six live-writer
  controls and eleven periodic incremental-history controls.
- `animate_tracked_run.py` accepts the copied, validated 25-event GPU run.
  Its output is in `outputs/hydro_online_tracking_animation_preflight_n032_t015/`.
  The GIF decodes to 25 frames at 2 fps (12.5 seconds).
- Initial, combination and final previews were visually inspected.

The animation first applies the saved-run readback review, including the
recorded source/input fingerprints, primary-product comparisons and replay of
the incremental tracker. It then displays the **saved online** partitions and
segment IDs. Replay is a verification phase; it does not supply replacement
identities or modify the GPU output.

## Run on a working free GPU

Commit/push the preparation. Preserve untracked remote outputs if needed,
then pull on `phase6/hydro-turbulence`. Select a currently free GPU before
launching; a previously selected slot is not a reservation.

```sh
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before long tracking run" -- outputs/
git switch phase6/hydro-turbulence
git pull --ff-only

# Set CUDA_VISIBLE_DEVICES to the free GPU you selected.
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment

"$THESIS_PY" -m experiments.turbulence.run_tracked_pilot \
  --num-cells 32 --num-analysis 81 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --periodic-analysis --track-shocks --verify-offline --require-gpu \
  --output-dir outputs/hydro_periodic_tracking_iwr_n032_t050_81events

cat outputs/hydro_periodic_tracking_iwr_n032_t050_81events/equivalence.json
```

Use a fresh output directory; the runner refuses to overwrite an existing
run. If an unchanged health or agreement check fails, retain the failed
reports. No acceptance tolerance is to be relaxed to obtain a pass.

After the run passes, copy it locally before postprocessing if preferred:

```sh
python -m experiments.turbulence.review_tracked_run \
  outputs/hydro_periodic_tracking_iwr_n032_t050_81events \
  --output-dir outputs/hydro_periodic_tracking_review_iwr_n032_t050_81events

python -m experiments.turbulence.animate_tracked_run \
  outputs/hydro_periodic_tracking_iwr_n032_t050_81events --fps 2 \
  --output-dir outputs/hydro_periodic_tracking_animation_iwr_n032_t050_81events
```

## Animation panels

1. **Top left:** all original 3D detected samples colored by the saved T IDs;
   gray points remain outside retained spatial groups.
2. **Top right:** the saved XY density slice and samples within a periodic
   slab of ±0.5 cell. It is not a projection of every 3D point or a mesh cut.
3. **Bottom left:** each segment's full-3D sample count on a logarithmic axis.
   Labels identify the three largest current groups; all curves remain shown.
4. **Bottom right:** each segment's median Mach and 16th–84th percentile sample
   range. Each valid surface sample has equal weight; this is not area weighting.

Camera, axes and density/Mach limits are fixed over the saved sequence.
Measurements and combination banners are progressively revealed with no
future associations. Shared combinations start new child IDs. Gate-specific
relationships do not propagate IDs, and missing intervals are not filled.
Original positions are used without smoothing; the point view does not add
new surface reconstruction. The expected 81-frame playback at 2 fps is 40.5 s.

## Completion criteria and limits

This step is complete when the full GPU run is complete, the unchanged primary,
driving-carry, iteration-count and saved-tracking replay checks pass, and the
copied-data review and decoded animation pass visual inspection. No prescribed
number of groups, combinations or inherited IDs is required.

GPU execution was pending when the preparation artifacts were written; those
historical files are preserved. The run, local review and animation are now
complete as recorded above. Final gas arrays and driving carry were compared
exactly during GPU execution. Compact output does not retain those arrays for
independent local rechecking or establish equality of all intermediate gas states.

This check validates workflow agreement over the longer interval. It does not
prove physical shock identities, shock completeness, stationary turbulence,
energy budgets or runtime/memory performance. Short fragments and connected
networks spanning multiple physical shock patches remain visible limitations.
