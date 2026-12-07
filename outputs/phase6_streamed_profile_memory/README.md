# Profile sampler memory checkpoint — 7 December 2026

- `gpu_failure_log.txt` / `gpu_failure.json`: user-supplied 256³ probe failure
  on compgpu3, GPU 1. The analyzer requests one 21.07 GiB allocation before
  tracking starts. The sampled allocated peak is not its memory requirement.
- `cpu_sampler_memory.json`: original versus streamed candidate selection,
  CPU compiler plans for one 32³ profile sampler with coordinate export.
  Planned temporary bytes fall from 38,240,512 to 6,849,008. This is not a GPU
  fit or full-workflow performance measurement.
- `cpu_n032_equivalence.json` / `cpu_n032_checks.json`: a complete 73-event
  four-wind run passes unchanged within-version execution/health policies,
  including primary products, tracking, power and energy.
- `old_new_primary_comparison.json`: separate cross-version comparison.
  Discrete/histogram products agree, but some floating-point heating fluxes
  exceed the strict old/new threshold. Do not claim exact old/new products.
- `validation.json`: 93 passing local regression tests and source versions.

The original periodic halo, source budgets, cadence, thresholds, candidate
offsets, validity and nearest-tie rules are preserved. No staged/tiling mode
was added. A new complete **256³ GPU memory probe remains required** before
benchmarking this version.
