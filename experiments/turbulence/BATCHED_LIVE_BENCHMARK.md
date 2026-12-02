# Live batched-support integration and GPU comparison

## Completed GPU result

The three-worker GPU32 experiment and copied-data review are complete:

- Raw run: `outputs/hydro_tracking_batched_benchmark_iwr_n032_81events/`.
- Review, table and figure:
  `outputs/hydro_tracking_batched_benchmark_review_iwr_n032_81events/`.

On compgpu1's NVIDIA TITAN Xp (JAX 0.6.2), the median execution times are
11.797 s for diagnostics, 83.813 s for reference tracking and 27.654 s for
batched tracking. Batched support yields a **3.031× complete-workflow speedup**
over reference tracking and reduces workflow time by **67.01%**. The added
cost above diagnostics decreases from 72.016 s to 15.857 s (77.98% reduction),
but still represents 134.42% overhead above diagnostics. These comparisons
use the three modes measured in the same experiment, not an earlier baseline.

All 3,201 copied input fingerprints and all worker source fingerprints pass
readback. All eight primary-product comparisons are exact (3,680 fields each).
Repeated reference/batched tracking and the 81-event reference replay agree;
the local replay's candidate-score roundoff is at most 3.553e-15, below the
existing reproduction tolerance. Decisions, IDs, partitions and statistics
are unchanged. Recorded warmup/trial gas/driving hashes, actual times and
segment iteration counts agree exactly across all modes. Full arrays are not
retained for an independent later complete-state comparison.

Tracking output is essentially unchanged (38.422 MB per measured run including
primary products), sampled GPU peaks are 686 MiB in every mode, and host RSS
peaks are about 1.16 GB. These whole-worker/sampled measures do not establish
equal instantaneous allocations or an isolated tracker-memory saving.

This bounded performance-validation step is **complete for the tested setup**.
The reference path remains the default; the verified candidate is selectable
explicitly. This result accelerates the same geometric model, preserving its
short-fragment and connected-network limitations. It does not establish
physical shock identity, stationarity, high-resolution convergence or general
scaling. Fixed worker order and shared-machine/filesystem effects remain.

The next bounded step is the same 81-event workflow at 64³, described in
[HIGHER_RESOLUTION.md](HIGHER_RESOLUTION.md). It checks evolution/product
agreement and tracking replay before wind-in-turbulence integration.

## Explicit choices

The normal runner keeps reference support by default. To select the tested
candidate during simulation analysis events, use:

```sh
python -m experiments.turbulence.run_tracked_pilot \
  --num-cells 32 --num-analysis 81 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --periodic-analysis --track-shocks --support-backend batched \
  --verify-offline --require-gpu --output-dir outputs/hydro_batched_live_example
```

`--support-backend batched` requires tracking. The existing in-memory catalog
consumer passes the selected backend into `PeriodicStreamingShockHistory`.
Tracking metadata records `support_backend`; the run metadata records
`tracking_support_backend`. Both implementation files are fingerprinted.
No numerical kernels, analysis cadence, physical estimators or matching
acceptance thresholds change.

Both reference and batched online runs are verified against a **reference**
saved-catalog replay. Results explicitly record `online_support_backend` and
`replay_support_backend`; batched output is not validated only against itself.
The default two-worker benchmark is retained for compatibility.

## Three-worker cost comparison

`benchmark_tracking --compare-batched-support` adds a third fresh worker:

| Mode | Work | Matching support |
| --- | --- | --- |
| diagnostics | Hydro, diagnostics and primary output | No tracking |
| tracked | Same, plus live tracking and tracking output | Reference |
| batched | Same, plus live tracking and tracking output | Batched |

All three use the same setup, sources, hardware/environment and event schedule.
Each worker prepares/compiles once, performs one excluded warmup, then three
measured repetitions. Measured construction, synchronized hydro/analysis/host
tracking/output, and close have the same definitions as the original benchmark.
The controller requires exact final gas/driving hashes, times and iteration
counts across every warmup and measured trial. Primary products must agree
across all modes, and **every measured batched tracking stream is compared
against reference tracking**. The first reference stream is additionally
reproduced from its saved catalogs. No acceptance tolerances are relaxed.

Worker mode/backend identity is checked, so a missing candidate worker or one
silently using reference support cannot produce an accepted comparison.
`summary.csv` contains three rows. `benchmark.json` also records
`batched_workflow_speedup_vs_reference`, computed only after verification.
Fixed mode order is diagnostics/reference/batched on a shared machine, so
interpret timings with the existing caching/order/sampling limitations.

## Completed local checks

Preparation artifacts: `outputs/hydro_batched_live_preparation/`.

- 89 focused/regression tests pass, including six new backend/three-worker
  controls. Both live catalog hooks prohibit catalog reads during receive.
- A CPU16, 25-event, t=0.15 three-worker smoke benchmark passes. Each worker
  has one warmup and one measured repetition; it is not the GPU performance
  result. Both sets of primary comparisons are exact (1,160 fields each),
  and candidate tracking agrees with reference tracking.
- An actual CPU16 batched live pilot with offline verification passes:
  all 1,160 primary fields agree, final gas and driving carry are exact,
  and all 25 tracking records match the reference replay exactly.
- The newly wired batched writer processes all 81 saved benchmark catalogs
  and reproduces the reference partitions, decisions, IDs, CSV and counters,
  with only the existing cross-host candidate-score roundoff allowance.

Raw CPU controls remain under ignored `.codex-build/`; curated reports and
source fingerprints are preserved in the preparation folder. Their Git
revision predates the uncommitted integration changes; file hashes identify
the tested code. GPU execution was pending when the preparation artifacts
were written; those historical reports are preserved. The completed result
and copied-data review are recorded above.

The earlier frozen-reference validation in `BATCHED_SUPPORT.md` belongs to
optimization revision `0cba23eb098f1b9585c0dbd883ca1b16be2cc7bc`. Its strict
source guards intentionally require that code state. The live integration
adds declared runner/writer changes afterward; historical manifests and
validation outputs are preserved rather than rewritten.

## GPU command

Commit/push the integration, preserve remote untracked outputs, and pull on
`phase6/hydro-turbulence`. Select **one currently free GPU** and export its
physical slot in CUDA_VISIBLE_DEVICES. The environment check must show one
device. Use a fresh output directory:

```sh
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before batched tracking comparison" -- outputs/
git pull --ff-only

export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Set CUDA_VISIBLE_DEVICES to your selected free slot before these commands.
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment

"$THESIS_PY" -m experiments.turbulence.benchmark_tracking \
  --num-cells 32 --num-analysis 81 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --repeats 3 --compare-batched-support --require-gpu \
  --output-dir outputs/hydro_tracking_batched_benchmark_iwr_n032_81events

cat outputs/hydro_tracking_batched_benchmark_iwr_n032_81events/summary.csv
"$THESIS_PY" -c 'import json; d=json.load(open("outputs/hydro_tracking_batched_benchmark_iwr_n032_81events/benchmark.json")); print(json.dumps({k:v for k,v in d["verification"].items() if k not in ("input_sha256","primary_comparisons")}, indent=2))'
```

The GPU comparison and copied-data review have passed, as recorded above.
The previous 4.13× local tracker-only speedup is separate from the newly
measured 3.031× complete-workflow improvement. Short fragments and connected
networks remain unchanged limitations; this implementation targets cost.
