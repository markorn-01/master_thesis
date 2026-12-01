# Local host profile of the measured tracking stream

Input: `outputs/hydro_tracking_benchmark_iwr_n032_81events_retry/tracked/trial_00/products/`.
Profile host: the local Mac, Python 3.10.20, NumPy 2.2.5. This is a separate
saved-catalog replay, **not another GPU performance measurement**.

All 81 catalogs (325,451 samples across events) were read outside the timing
windows. cProfile and stage timers then observed the actual unchanged
`PeriodicTrackingProducts.receive()` path, including output to a temporary
tracking directory. The outputs were compared against the measured GPU
tracking stream after instrumentation was removed. Partitions, decisions,
statistics, group CSV and final counters reproduce; only candidate-score
roundoff ≤3.553e-15 is present. Temporary products were removed after checking.

## Observed instrumented host time

| Stage | Seconds | Share of receive time |
| --- | ---: | ---: |
| Catalog validation | 0.126 | 0.5% |
| Spatial grouping | 0.524 | 2.3% |
| Two-gate temporal matching | 21.257 | 92.2% |
| Temporal decision assembly | 0.001 | <0.1% |
| Segment assignment | 0.001 | <0.1% |
| Group statistics | 0.062 | 0.3% |
| Other receive work | 1.073 | 4.7% |

Total instrumented receive time: 23.043 s. Construction/close are recorded
separately. Other work includes serialization, compression, metadata/file
writes, tracker packaging and instrumentation overhead; it is not isolated I/O.

Within the matching stage, support/candidate construction accounts for
20.741 s, about 97.6% of matching time. Conflict selection accounts for
0.309 s. These nested times are already included in matching, not additional
top-level time. `_event_candidates` calls `minimum_image_displacement` 637,658
times, with repeated periodic-box validation and pointwise support queries.
This is the concrete optimization target; grouping itself is comparatively cheap.

`host_stage_profile.png` shows the top-level breakdown. `cprofile.txt` lists
cumulative function costs. `event_times.csv` records the per-event breakdown;
`profile.json` records timers, call counts, correctness checks and provenance.
Ten focused tests pass: two instrumentation-preservation controls plus eight
benchmark fairness controls. Temporary patches are restored even on failure.

Reproduce on saved data in a new output directory:

```sh
python -m experiments.turbulence.profile_tracking \
  outputs/hydro_tracking_benchmark_iwr_n032_81events_retry \
  --output-dir outputs/hydro_tracking_host_profile_n032_81events_repeat
```

The profiler preserves grouping/matching rules and does not evolve gas.
Profiling adds overhead, the host differs from compgpu1, and this one replay
is not a statistical timing study. Do not equate its 23.043 seconds or stage
percentages to parts of the GPU benchmark's 73.863 added seconds. No optimized
matcher or measured workflow speedup has been implemented in this step.
