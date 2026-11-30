# Accepted 32³ GPU startup baseline: separated hydro and analysis

compgpu1, JAX 0.6.2 GPU / Python 3.12.16, run commit
`bf91dba6809d4d83f379eb1b5a7ebcc639e9054f`.

The run is accepted for execution consistency in this tested configuration:
32³ source-free periodic ideal-gas hydro, seed 42, five events through t=0.10.
Gas evolution is explicitly compiled separately from analysis; online and
retained-state reference modes reuse one hydro executable and preserve the
complete turbulence-driving carry between intervals. No barrier, step observer
or full online event capture is enabled.

## Verified results

- All 32 recorded source fingerprints match local files.
- Independent readback finds 235 saved-field comparisons, all exact, no missing
  products. This includes surface catalogs, histograms, slices and both tables.
- All ten online event histograms reconstruct exactly from their sparse catalog
  values and saved bin edges. Catalog counts match history counts.
- During execution the final gas arrays and complete event-level driving carry
  compared exactly. Saved reports contain matching final hashes and zero final
  per-variable errors. Full final/driver arrays are not saved, so those array
  comparisons cannot be independently recomputed from compact files.
- Both modes report [3,6,8,10] interval iterations, 27 steps total. Complete
  per-step schedules were not recorded. Complete intermediate online gas states
  were not compared.
- Saved mass histories remain 1.0; minimum density and pressure stay positive.

The 235 fields are individual saved array/table-field comparisons across five
events, not 235 independent physical experiments. No GPU test-suite execution
is inferred from the pilot result; the prior local suite had 49 passing tests.

## Meaning and limits

The new compact execution path passes the original rtol=1e-6, atol=1e-8 policy
for the startup pilot without diagnostic tracing. The earlier coupled callback
workflow and the barrier candidate remain failed and preserved. This does not
identify the exact compiler operation behind those failures or establish
bitwise interchangeability with the old whole-program trajectory.

This is short driven startup, not established stationary turbulence. It does
not establish physical convergence, periodic completeness of the nonwrapping
shock finder, grouping/tracking in turbulence, an energy budget or performance.
The configured dt_max=0.005 is not enforced by the existing unsplit CFL branch;
its behavior is preserved. Host-dispatch costs require new benchmarks.

Next bounded task: audit periodic-boundary shock detection and state sampling
before using longer box runs for physical shock statistics.

`comparison_readback.json` contains the recomputed saved-field comparisons;
`measurement_review.json` records acceptance scope and histogram reconstruction.
`copy_checks.json` preserves hashes of all original copied files. Original
metadata, equivalence and detailed verification files remain unchanged.
