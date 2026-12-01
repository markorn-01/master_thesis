# Periodic tracking inside the hydrodynamic turbulence run

## Connection

`run_tracked_pilot.py --periodic-analysis --track-shocks` now connects the
validated periodic incremental tracker to live analysis events. It reuses
`HydroAdvance`, `evolve_events`, the same analyzer payload and `PilotWriter`.
The compiled hydrodynamic update, upstream driver, shock finder, grouping and
matching rules are unchanged. Without `--track-shocks`, this entry point
delegates to the accepted `run_separated_pilot` implementation.

The existing collision catalog writer already calls a consumer with the
current host catalog. The new runner attaches `PeriodicTrackingProducts` to
that hook after initializing the source-free periodic writer. It does not
enable the old nonperiodic/source-based tracker. Grouping and tracking finish
before advancing the simulation to the next analysis event. There is no live
catalog-file readback, duplicate shock analysis, or extra device transfer for
the tracker.

`PeriodicTrackingProducts.receive()` writes/discards each emitted delta and
keeps only the incremental tracker's bounded geometry state. Its group table
is flushed event by event. Failed catalog validation or output writes mark
the tracking stream failed; closing an aborted stream cannot mark it complete.
The caller still controls the entire run's completion/verification status.

The existing analyzer may transfer dense diagnostic arrays before creating
the host catalog; this connection does not make that transfer sparse. Existing
runner flow/driving histories and optional verification snapshots also remain
outside the tracker's geometry bound. No whole-run memory or runtime improvement
is claimed.

## Verification

With `--verify-offline`, the runner:

1. Evolves with live in-memory tracking and saves the primary diagnostic products.
2. Uses the same compiled advance executable for a retained-state solver control,
   without live tracking, then analyzes those saved states.
3. Applies the unchanged primary saved-product comparison, complete final-state
   comparison, full driving-carry comparison and segment-iteration checks.
4. Reads the offline-reference sparse catalogs in a verification-only phase and
   replays the same periodic tracker. All emitted IDs, graph relations,
   statistics, partitions, original-row fingerprints and CSV records must agree.

The live writer records `input_catalogs_read_from_disk=false`; the explicit
verification replay records true. The latter is not the online workflow.
`equivalence.json` combines primary and tracking checks. Detailed tracking
results are in `tracking_equivalence.json`. The earlier independent 81-event
batch comparison remains separate evidence that the incremental model agrees
with the saved-data batch implementation.

The tracked entry point currently supports compact verification only;
`--audit-verification`, `--trace-evolution` and `--hydro-driving-barrier` are
explicitly rejected. Complete intermediate online gas states are not captured.
Recorded final gas-array equality must not be called a full-trajectory proof.
The existing untracked entry point retains its previous validation modes.

## Local results and outstanding GPU check

Twenty-seven focused/legacy tests pass: six new runner/product controls, eleven
periodic streaming controls and ten legacy streaming tests. They exercise
opt-in dispatch, the actual in-memory catalog hook with disk reads prohibited,
schema/attachment guards, failed/aborted output handling and saved-catalog replay.

An actual CPU16 run with 25 events through t=0.15 passes:

- All 1,160 saved primary fields agree and are exact on local readback.
- Recorded complete final gas arrays and driving carry are exact; integration
  segment counts agree.
- All 25 online/replay tracking event records are exact, covering 23 group
  observations, ten segments and 16 geometric relationships.
- Maximum recorded mass relative error is about 2.15e-6, within the unchanged
  1e-5 flow-health limit. Tracking geometry is released on closing.

This is a coarse-grid functional integration control, not a resolution study
or a replacement for the planned GPU32 validation.

The first CPU32 preflight (21 events through t=0.125) is **not accepted**: its
maximum recorded mass error is about 2.12e-5, above the 1e-5 limit, at the
first nonzero event. The unchanged untracked runner fails the same check.
All 65 primary product files from the paired runs are byte-for-byte identical.
This establishes that adding live tracking did not introduce the observed
primary-product difference in that control; it does not identify or fix the
baseline numerical issue. No tolerance, solver setting or physics was relaxed.
The failed runs are preserved, not reclassified as passed.

Preparation and curated CPU reports:
`outputs/hydro_periodic_tracking_runner_preparation/`. Raw local runs remain
under ignored `.codex-build/periodic_tracking_*_cpu_*` directories. Source
fingerprints describe the validated working tree, which was not yet committed
at the CPU run time. GPU32 execution and agreement checks remain pending.

## GPU command

Commit/push the preparation, preserve any untracked remote outputs before
pulling, use branch `phase6/hydro-turbulence`, and choose a working free GPU.
Do not assume a previously free slot is still free. After setting
`CUDA_VISIBLE_DEVICES` and the known Python environment:

```sh
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment

"$THESIS_PY" -m unittest \
  tests.experiments.test_periodic_tracking_runner \
  tests.experiments.test_periodic_streaming_history

"$THESIS_PY" -m experiments.turbulence.run_tracked_pilot \
  --num-cells 32 --num-analysis 25 --t-end 0.15 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --periodic-analysis --track-shocks --verify-offline --require-gpu \
  --output-dir outputs/hydro_periodic_tracking_iwr_n032_t015

cat outputs/hydro_periodic_tracking_iwr_n032_t015/equivalence.json
```

The 0.00625 cadence matches the denser cadence experiment. This short run
includes the interval where combinations occurred in the prior realization;
the new run's actual observations are checked, not forced to have a prescribed
number of branches. No general scaling/performance or physical-identity claim
follows from this integration test.

## Products and remaining scope

Primary diagnostics stay in `online/`. Live tracking is in `online/tracking/`:
`group_history.csv`, per-event compressed records, partition files, metadata
and final counters. `offline_tracking_reference/` is verification-only replay
output. All fields retain the same meanings as the checked periodic replay.

Per-group power, accumulated measured dissipated energy, delayed periodic
support, improved object separation, mesh rendering and stationary-turbulence
validation are not added by this connection.

## Full-interval validation preparation

The completed 81-event live-tracking experiment through t=0.50 and its
saved-record animation are described in [ONLINE_LONG_RUN.md](ONLINE_LONG_RUN.md).
The physical settings and schedule match the earlier untracked 81-event
cadence run. All 3,680 saved primary fields and all grouping decisions,
IDs and statistics reproduce on local readback. The 81-frame animation has
been decoded and visually inspected. Historical preparation reports retain
their original pending status; the subsequent completed result is separate.
