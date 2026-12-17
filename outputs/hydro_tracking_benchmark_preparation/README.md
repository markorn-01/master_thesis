# Periodic live-tracking benchmark: preparation

The new `experiments/turbulence/benchmark_tracking.py` compares identical
periodic hydro diagnostics with live tracking switched off/on at the existing
in-memory host-catalog hook. No numerical kernels or acceptance rules changed.

## Completed local checks

Seventeen tests pass: eight new fairness/completeness controls plus nine
existing benchmark controls. They reject changed setup/hardware/sources,
changed warmup or measured gas/driving fingerprints, missing repetitions or
events, inconsistent timing totals, altered tracking decisions and matching
but incomplete product directories. The GPU query is scoped to the selected
board and exact worker PID.

The CPU16 smoke test uses 25 events through t=0.15, two fresh workers, one
complete excluded warmup and **three measured repetitions per mode**. It passes:

- All five primary-product comparisons against diagnostics trial 0 agree
  exactly (1,160 fields each, spanning both modes and all measured repeats).
- Warmup/measured final gas hashes, complete per-event driving hashes,
  actual times and segment iteration counts are identical across modes.
- Saved-catalog replay reproduces all 25 tracked events and partitions.
- All measured-input/worker-report fingerprints were checked locally,
  and the recorded source hashes match the current working tree.

`cpu16_benchmark.json` and `cpu16_summary.csv` preserve the smoke-test reports.
Their timings are CPU functional-test results, not the planned GPU32
benchmark or evidence of GPU speed. Sources were not committed yet at
execution time; recorded file hashes identify the tested code.

Full CPU trial products remain in ignored
`.codex-build/hydro_tracking_benchmark_cpu16_repeated/`. Paths in the copied
CPU report's verification manifest are relative to that raw run. The report
copies in this folder are not a standalone copy of those trial products.
Earlier one-repeat smoke runs are separately preserved under
`.codex-build/hydro_tracking_benchmark_cpu16_smoke/` and
`.codex-build/hydro_tracking_benchmark_cpu16_verified/`.

## GPU measurement remains pending

`gpu_plan.json` records the passed argument preflight: 32³ cells, 81 events
through t=0.50, pressure 0.50, CFL 0.4, seed 42, driving velocity 2, one
warmup and **three measured repetitions per mode**. It does not check GPU
availability or replace GPU execution.

`verification.json` records preparation status and file fingerprints.
See `experiments/turbulence/TRACKING_BENCHMARK.md` for the execution command,
timing/memory/storage definitions and completion criteria. The next accepted
deliverable is a verified GPU cost table for this one setup, not a new physics
experiment or general scaling claim.
