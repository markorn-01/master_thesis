# Cost added by periodic live tracking

## Completed GPU measurement and local profile

The compgpu1 NVIDIA TITAN Xp measurement is complete in
`outputs/hydro_tracking_benchmark_iwr_n032_81events_retry/`.
Median execution time increases from 11.781 s to 85.644 s: +73.863 s,
+626.95%, or 7.269 times the diagnostics-only workflow. Output increases
from 34.763 MB to 38.422 MB (+3.658 MB, +10.52%). Sampled GPU peaks are
686 MiB in both modes; whole-worker host RSS peaks are 1.158 and 1.167 GB.
The equal sampled GPU peaks do not establish equal instantaneous memory use.

The copied-data review checks all 1,969 recorded input fingerprints,
reproduces the summary and sampled GPU peaks, and repeats all five primary
product comparisons (3,680 fields each, all exact). Repeated tracking products
and saved-catalog replay pass. Warmup/trial gas and driving hash agreement
remains recorded execution evidence; the full arrays are not retained for an
independent later comparison. Local replay candidate scores differ only by
roundoff ≤3.553e-15, below the existing reproduction tolerance.

The review table and figure are in
`outputs/hydro_tracking_benchmark_review_iwr_n032_81events/`.
This completes the planned GPU cost measurement for the tested configuration.

A separate local Mac saved-catalog profile in
`outputs/hydro_tracking_host_profile_n032_81events/` reproduces the measured
tracking products without evolving gas. Two-gate temporal matching takes
92.2% of its instrumented receive time; spatial grouping takes 2.3%. Within
matching, neighbor support and candidate construction dominate. Conflict
selection is small in this test. cProfile and stage timers add overhead, and
the Mac/software environment differs from the GPU host: these percentages
identify a local optimization target and do not allocate the GPU experiment's
added 73.863 seconds directly.

The next bounded optimization target is the per-sample periodic neighbor
support calculation, including repeated geometry validation and pointwise
queries. Grouping and matching acceptance rules remain frozen. An optimized
implementation must first reproduce the saved candidates/decisions and
segments before a new GPU benchmark can establish any workflow speedup.

## The comparison

The first opt-in batched-support candidate has now passed the frozen-reference
saved-data check described in [BATCHED_SUPPORT.md](BATCHED_SUPPORT.md), with a
4.13× local host tracker speedup. It is now available through the explicit
`--compare-batched-support` option described in
[BATCHED_LIVE_BENCHMARK.md](BATCHED_LIVE_BENCHMARK.md). Reference remains the
default, and the recorded first GPU result still describes that implementation.
The subsequent three-worker GPU result is now complete: batched tracking
reduces the median workflow time from 83.813 s to 27.654 s (3.031×), with
all correctness checks passing. See the live-benchmark document and
`outputs/hydro_tracking_batched_benchmark_review_iwr_n032_81events/` for the
fresh diagnostics/reference/candidate comparison and scope limits.

`benchmark_tracking.py` compares two complete workflows:

1. **diagnostics:** evolve the periodic turbulent gas and write the established
   histories, histograms, sparse surface catalogs and density/pressure slices;
2. **tracked:** do the same work, attaching the existing periodic incremental
   tracker to each current in-memory host catalog, and write its products.

The planned GPU measurement uses the validated 32³ setup: 81 events over
t=0–0.50, pressure 0.50, CFL 0.4, seed 42 and driving velocity 2. Grouping,
matching, hydro, driving and shock-finding code are unchanged. There are no
wind sources, magnetic fields, power measurements or energy integrals.

This measures the **additional cost of tracking above online diagnostics**.
It does not compare online analysis against retained full snapshots, and
the diagnostics baseline is not a solver-only baseline.

## Timing and memory

Each mode runs sequentially in a fresh worker process, in fixed order
(diagnostics then tracked). Both import the tracking dependencies before
measurement. Each worker prepares/compiles its hydro and analysis executables
once, performs **one complete excluded warmup**, then **three measured runs**
from the same initial gas state and stochastic driving carry. Explicitly
compiled executables are reused within the worker. The existing separated
advance preserves the complete driving carry between analysis intervals.

Each measured time includes:

- trial directory and writer construction, including tracker initialization;
- synchronized hydro advances, diagnostic computation, device-to-host
  transfers, host reductions, optional grouping/tracking, and file writes;
- final synchronization and writer close/flush, including final tracking
  records and the flow-history table.

Problem setup, explicit preparation/compilation, warmup, garbage collection,
final-state/carry host hashes, output-byte scans and verification are outside
the measured interval. `compile_seconds` combines hydro preparation/explicit
compilation and analysis compilation; those components are also reported
separately. Do not describe this column as pure compiler execution alone.

`summary.csv` reports the median and minimum–maximum measured workflow times,
the added seconds, and `100 * (tracked_median / diagnostics_median - 1)`.
Construction, evolution/analysis and finalization medians are also shown.
Their individual medians need not sum to the median total.

Host peak RSS and sampled GPU allocations cover the whole worker lifetime,
including imports, compilation, warmup, caches and untimed hash/size checks.
They are not isolated tracking-memory measurements. GPU polling filters the
exact child PID and, when CUDA_VISIBLE_DEVICES names one board, queries only
that physical board. Query failures are recorded without flooding stderr.
A missing GPU measurement is `null`, never zero; sampled peaks are lower
bounds and can miss short allocations. Compiler-planned array memory is
reported separately and must not be added to observed peaks.

## Output accounting

Primary bytes count the two CSV histories, histograms, sparse catalogs and
gas slices written per measured run. Tracking bytes additionally count the
group CSV, metadata, per-event candidate/relationship records, partitions and
final counters. These diagnostic/debug products are all part of the current
tracker's real storage cost, rather than a hypothetical minimal format.

No full gas snapshots are saved. Worker logs, worker result reports, memory
sample tables and controller benchmark reports are excluded from payload
size. Warmup products are written as part of the warmup and then removed from
their temporary directory; measured products remain for verification.

## Checks outside timing

Before reporting a performance ratio, the controller requires:

- identical source fingerprints, setup, schedule, hardware and software;
- identical final gas-array hashes, complete per-event driving-carry hashes,
  actual event times, total iterations and per-segment iteration counts in
  every warmup and measured run, across both modes;
- all expected primary event files and history rows;
- unchanged primary-product tolerances (1e-6 relative, 1e-8 absolute), with
  histogram/discrete values exact, across all measured runs and both modes;
- repeated tracking products and partitions to agree, with exact decisions,
  IDs, group statistics, CSV records and final counters;
- a verification-only saved-catalog replay of the first measured tracked
  run to reproduce its emitted records and partitions. The existing 1e-12
  candidate-score reproduction tolerance does not change acceptance rules.

Measured input files and worker result/memory tables receive SHA-256 hashes
in `benchmark.json`. Final gas/driving arrays are hashed during execution;
they are not retained for an independent later full-state comparison.
Warmup tracking files are not retained/replayed; their gas/carry/time and
iteration fingerprints remain in the worker report. The saved-catalog replay
checks the same incremental model, not an independent physical identity model.

Finite positive flow and the unchanged 1e-5 mass-health limit are required.
If any check fails, the benchmark is failed and no accepted cost comparison
is produced. Do not relax tolerances to obtain performance numbers.

## Preparation and GPU command

Seventeen tests pass: eight new fairness/completeness controls plus the five
existing tracking-benchmark and four online-benchmark controls. A smaller
CPU16, 25-event, t=0.15 run exercises both fresh workers, warmup, three measured
repetitions per mode, and the complete verifier. It is a functional smoke
test, not the GPU32 result. Preparation records are in
`outputs/hydro_tracking_benchmark_preparation/`.

After committing/pushing, preserve remote untracked outputs before pulling
on branch `phase6/hydro-turbulence`. Select a working free GPU, then run:

```sh
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment

"$THESIS_PY" -m unittest \
  tests.experiments.test_turbulence_tracking_benchmark \
  tests.experiments.test_tracking_benchmark \
  tests.experiments.test_online_benchmark

"$THESIS_PY" -m experiments.turbulence.benchmark_tracking \
  --num-cells 32 --num-analysis 81 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --repeats 3 --require-gpu \
  --output-dir outputs/hydro_tracking_benchmark_iwr_n032_81events

cat outputs/hydro_tracking_benchmark_iwr_n032_81events/summary.csv
"$THESIS_PY" -c 'import json; d=json.load(open("outputs/hydro_tracking_benchmark_iwr_n032_81events/benchmark.json")); print(json.dumps({k:v for k,v in d["verification"].items() if k != "input_sha256"}, indent=2))'
```

Use a fresh output directory. Detailed stdout/stderr is captured in each
mode's `worker.log`; memory polls and worker results are also saved there.
The first GPU32 measurement was pending at preparation time. The completed
measurement and copied-data review are recorded above; preparation artifacts
retain their original historical status.

The step is complete when the GPU benchmark's checks pass and its costs are
reviewed with these definitions. Results apply to this setup/cadence and
hardware. Fixed order, a shared machine and cached filesystem writes without
fsync limit interpretation; the benchmark does not establish scaling,
stationarity, physical shock identities or energy-budget validity.
