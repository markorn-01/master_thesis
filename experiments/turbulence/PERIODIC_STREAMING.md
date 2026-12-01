# Incremental periodic grouping and tracking: saved-data replay

## Milestone

`PeriodicStreamingShockHistory` now processes source-free periodic catalogs
one event at a time and reproduces the checked dense-cadence batch histories.
It is a host-side consumer of sparse schema-4 catalogs, not hydrodynamic states.
This completes the independent replay stage, with no new GPU simulation for
that check. A subsequent opt-in runner connection is now implemented and
CPU16-tested; see [`TRACKED_RUNNER.md`](TRACKED_RUNNER.md). Its GPU32 validation
is still pending and is separate from the replay result below.

The input is the accepted warmer 32³ GPU sequence with 81 events over t=0–0.50.
Replay results are in `outputs/hydro_periodic_streaming_replay_iwr_n032_81events/`.

## Processing and ownership

For each `push(catalog)`:

1. Validate source-free canonical periodic geometry, the actual event time,
   fixed grid and per-sample flags. Copy only required arrays so input views
   cannot retain a caller's larger state or alter later tracking.
2. Apply the existing periodic connectivity rule: radius 1.5 local cells,
   signed-normal angle 60° and minimum 20 samples by default.
3. Match previous/current groups at the unchanged physical gates 1.5/64 and
   2.5/64, using the existing maximum-five model and ambiguity rules.
4. Reuse the existing shared-event intersection and continuation assignment.
   Only a continuation selected at both gates inherits an ID. Combinations
   start new child IDs; gate-specific/ambiguous/unmatched cases remain separate.
5. Emit the current partition, bare graph nodes, adjacent gate records,
   relationships, source-row statistics and accounting. Retain only the
   current positions/normals/labels and current group-to-segment mapping for
   comparison with the next event.

No batch reference, future event, complete output history, previous Mach
arrays or adjacent-result history is kept by the tracker. Actual time must
increase; an empty event prevents gap bridging. Missing Mach remains missing.
There is no periodic delayed support, motion predictor, source assignment,
per-group power or energy integration.

`push` commits state only after validation, grouping, matching and statistics
succeed. Validation/algorithm failures leave counters and previous geometry
unchanged so a caller can handle or retry the event. Emitted partition arrays
and caller arrays cannot mutate retained state. `finish()` releases retained
geometry and mapping; it does not fabricate a future observation or terminal
continuation. A caller must write/discard each delta rather than accumulating
all geometry in its own memory.

The default settings are unchanged. Explicit small-group settings in controlled
tests only allow tiny synthetic surfaces; the real replay uses all frozen
defaults. The existing nonperiodic delayed-support tracker remains unchanged.

## Independent replay and batch check

`replay_periodic_history.py` runs in a fresh Python process. It loads one
catalog, processes it and writes/discards its delta before loading the next.
It takes no comparison directory and reads no saved batch graph or partition.
The known time schedule is read from metadata; future geometry is not supplied
to the tracker. Input/source fingerprints are checked before finishing.

Only after that process completes does `check_periodic_streaming.py` load the
batch reference. It checks every partition, graph node, relationship, adjacent
decision, statistic row, causal availability time and final counter. Reference
statistics are recomputed from original rows using the same definitions, not
an independently validated physical estimator.

| Check | Result |
| --- | ---: |
| Events / periodic partitions reproduced | 81 / 81 |
| Graph observations and statistic rows, exact | 144 / 144 |
| Conservative segment IDs | Same 54 |
| Graph relationships, exact | 108 |
| Shared continuation links | Same 90 |
| Shared geometric combinations | Same 3 |
| Gate-specific relationships, not inherited | Same 15 |
| Adjacent gate decisions reproduced | 160 |
| Complete matcher records fully exact | 154 / 160 |

Six complete matcher records have only numerical reproduction differences;
the maximum over all differing numeric fields is about 3.56e-15. Complete
record checks reject structural/discrete changes and differences above 1e-12.
Decisions, coverage fractions, IDs, event graph and statistic rows reproduce
exactly. This reproduction precision does not alter matcher acceptance or its
1e-8 score-tie rule.

Thirty-eight focused/legacy tests pass: eleven new periodic streaming/checker
controls, plus the old streaming, periodic matching and event-history tests.
Controls include seam crossing, combinations and fresh child IDs, ambiguous
competing parents, gate-specific noninheritance, empty events, missing Mach,
failed-push rollback, caller/output mutation, release of old arrays, closure
and full-record mismatch rejection.

## Working geometry bound

The real replay retains one owned geometry catalog between pushes and uses at
most two while processing. Maximum retained geometry is 251,800 bytes; the
two-catalog geometry maximum is 503,440 bytes. Retained geometry and mapping
are empty after `finish()`.

These are positions/normals/labels array `nbytes`, **not** total process memory,
GPU memory or a performance benchmark. They exclude caller catalogs, current
Mach/flag arrays, spatial partitions, output deltas, matcher temporaries and
Python metadata. The replay's fingerprint bookkeeping grows with file count.
It does not establish a bound for every object in a future simulation workflow.

## Reproduce

No GPU is needed; use fresh output directories:

```sh
python -m unittest \
  tests.experiments.test_periodic_streaming_history \
  tests.experiments.test_streaming_history \
  tests.experiments.test_periodic_event_tracking \
  tests.experiments.test_event_history

python -m experiments.turbulence.replay_periodic_history \
  outputs/hydro_turbulence_cadence_iwr_n032_81events \
  --output-dir outputs/periodic_streaming_replay_repeat

python -m experiments.turbulence.check_periodic_streaming \
  outputs/hydro_turbulence_cadence_iwr_n032_81events \
  outputs/hydro_turbulence_cadence_comparison_iwr_n032 \
  outputs/periodic_streaming_replay_repeat
```

`event_NNNN.json.gz` contains one emitted delta without its partition arrays.
`partition_NNNN.npz` stores those arrays. `footprint.csv` records the working
geometry counts. `finish.json` records final counters/release, `replay.json`
records independent replay provenance and `equivalence.json` records the
subsequent batch comparison.

The opt-in runner connection and local CPU control are described in
[`TRACKED_RUNNER.md`](TRACKED_RUNNER.md); a small GPU integration check remains
outstanding. The replay alone does not establish GPU runner
integration, physical shock identity, completeness, stationary turbulence,
power/energy accuracy or general runtime scaling.
