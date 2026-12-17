# Batched live-tracking integration: GPU preparation

The reference implementation remains the default. The standalone runner now
accepts `--support-backend batched` with `--track-shocks`. The benchmark's
`--compare-batched-support` adds a third fresh worker, comparing diagnostics,
reference tracking and batched tracking on the same setup.

Backend identity is recorded in run/writer/worker metadata and checked by
the verifier. Batched online tracking is checked against reference tracking,
not only against another batched replay. The controller also compares all
measured batched histories/partitions with the first reference tracking trial.

## Completed checks

- 89 focused/regression tests pass, including six new integration controls.
- The CPU16 three-worker benchmark (25 events through t=0.15, one warmup
  and one measured repeat per worker) passes every consistency check. Both
  primary comparisons have 1,160 exact fields; tracked products agree.
- The actual CPU16 batched live pilot with offline verification passes:
  1,160 primary fields agree; final gas and driving carry are exact; all
  25 tracking records match the reference replay exactly. Metadata explicitly
  records online backend `batched`, replay backend `reference`.
- The newly wired batched writer processes all 81 saved original GPU
  benchmark catalogs and reproduces reference partitions, decisions, IDs,
  group CSV and final counters (144 group observations). Cross-host candidate
  score roundoff is at most 3.553e-15, within the existing reproduction policy.
- Both live consumer tests prohibit catalog file reads inside `receive()`.
  Invalid/absent backend workers, altered gas/driving fingerprints and missing
  measured modes are rejected. Numerical kernels and acceptance rules are unchanged.

`cpu16_benchmark.json`/`cpu16_summary.csv` preserve the small benchmark reports.
The `cpu16_pilot_*.json` files preserve the independent live-pilot checks.
Raw trial/pilot products remain under ignored `.codex-build/`, at the locations
recorded in `verification.json`. The copied reports are not standalone copies
of all raw inputs. CPU timings are functional-test results, not GPU estimates.
The tests ran from an uncommitted integration working tree; source hashes
identify that code even though its recorded Git revision is the preceding one.

## Remaining GPU experiment

`gpu_plan.json` records the successful argument preflight: 32³ cells,
81 events through t=0.50, pressure 0.50, CFL 0.4, seed 42, driving velocity 2,
three fresh modes, one warmup and three measured repetitions per mode.
It does not check GPU availability or replace GPU execution.

Status: **three-worker GPU benchmark pending**. The earlier 4.13× local
tracker-only speedup does not establish a complete-workflow/GPU speedup.
See `experiments/turbulence/BATCHED_LIVE_BENCHMARK.md` for the GPU command,
measurement definitions and completion criteria.
