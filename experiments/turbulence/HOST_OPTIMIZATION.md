# Host reductions and the 256³ production check

This implements the performance work requested after the 7 December meeting.
It changes host computation, not the physical setup, cadence, grouping rules,
temporal acceptance rules, power validity or energy integration rules.

## The algorithm and its code

```text
for each requested analysis event:
    advance the gas with the same compiled hydro executable
    detect shock samples in the current physical state
    copy the current diagnostic arrays to the host
    form a sparse surface catalog; exclude active injection regions

    link samples within 1.5 grid spacings and 60 degrees in normal direction
        use the minimum-image distance across periodic boundaries
    find connected components; retain components with at least 20 samples

    for each of the two unchanged temporal distance gates:
        find compatible previous/current sample neighbors
        retain each sample's nearest distance to each other group
        evaluate continuation/combination/split candidates
        select compatible events with the existing score and ambiguity rules
    inherit a segment ID only for a shared accepted one-to-one continuation
    start new child segments at branches; retain parent relationships separately

    separately for each current group:
        identify signed dominant-axis projected columns
        choose the occupied cell after each cyclic gap as a patch representative
        flag fully occupied cyclic columns as unresolved
        sum valid sampled flux times representative patch area
    integrate measured power only over accepted, usable continuation intervals
    write compact records; retain only the previous catalog and scalar carry
```

The temporal gates remain physical distances 1.5/64 and 2.5/64. They are
distinct from the **spatial** grouping radius, which is 1.5 native grid spacings.
The maximum number of partners remains five. The periodic application does
not add delayed support. Colors identify geometric segments; source proximity
does not establish which wind physically produced a shock.

| Step | Code entry point |
| --- | --- |
| Shared hydro / event dispatch | `FourWindHydroAdvance` in `four_wind_integration.py`; `evolve_events` in `separate_evolution.py` |
| Sparse catalog and active-source flags | `four_wind_catalog` in `four_wind_integration.py` |
| Spatial links / components | `connectivity_partition` in `experiments/astrolink/shock_connectivity.py` |
| Current/previous tracking | `PeriodicStreamingShockHistory.push` in `streaming_history.py` |
| Neighbor support | `batched_periodic_support`, `_first_seen_minima`, `_extend_support` in `batched_support.py` |
| Candidate scores / event selection | `_event_candidates`, `select_events` in `experiments/astrolink/event_tracking.py`; `expanded_tracking` in `experiments/astrolink/expanded_event_tracking.py` |
| ID inheritance | `assign_segments` in `experiments/astrolink/continuation_segments.py` |
| Surface patches / measured power | `periodic_patches`, `group_measurements` in `periodic_group_power.py` |
| Measured energy / branch resets | `PeriodicEnergyAccumulator.push` in `periodic_group_energy.py` |

## What was optimized

The original instrumented 32³ host replay attributed 52.4% of receive time
to temporal matching and 24.3% to power reduction. The scalar energy
accumulator itself used 0.13%. These CPU percentages do not directly allocate
the previously measured GPU workflow overhead.

**Temporal support.** A sample can have many compatible neighbors, but the
matching model needs only its nearest distance to each other group. Previously,
Python dictionaries were updated for every compatible pair. The new helper
sorts and reduces repeated `(parent group, child group, sample)` keys in NumPy,
then updates dictionaries once per unique key per chunk. First-encounter order
is restored so that downstream score summation and event decisions reproduce.
The KD-tree radius, signed-normal test, minimum-image distances, cutoff
rounding fallback and 256-parent-row chunk size remain unchanged.

**Patch reduction.** Previously, Python assembled every oriented column and
tested each occupied axial coordinate. The new implementation labels columns
with array operations and finds cyclic predecessors by sorted searches.
Representatives, normal-corrected areas, invalid/unresolved flags and final
sum order remain the same. The display mesh does not enter this calculation.

This removes repeated Python work. It does not eliminate neighbor searches,
the two gate evaluations, spatial grouping, event selection, dense diagnostic
transfers or compressed output. At larger resolution, the fixed physical
temporal gates can contain more neighboring samples. A local speedup therefore
does not establish acceptable 256³ cost or memory.

## Reproducible old/new check

`benchmark_host_reductions.py` loads the two original functions from Git
revision `5f9d1f74529f1256304d7f6f2039a91b1839a1ee`. It runs the same host
writer on the same saved catalogs, with one excluded warmup and three measured
replays per version. Reads and comparisons are outside timings; writer
construction, receive, compression/writes and close are included. Execution
order alternates. All partitions, complete tracking records and energy records
must match exactly, including the warmup outputs. Temporary replay products
are deleted after checking.

```bash
"$THESIS_PY" -m experiments.turbulence.benchmark_host_reductions \
  outputs/four_winds_turbulence_iwr_n064 \
  --output-dir outputs/host_reductions_check_n064
```

Independent small tests also compare support ordering against enumerated
minima and compare cyclic patches against a separate per-sample predecessor
oracle. They cover periodic seams, mixed normal axes/signs, invalid normals,
full cyclic columns, row permutations and dense repeated neighbors.

Results are in `outputs/phase6_host_optimization/n032/benchmark.json` and
`outputs/phase6_host_optimization/n064/benchmark.json`. These are **local host
saved-catalog replays**, not GPU workflow or 256³ timing claims.

| Saved application | Original host median | Optimized host median | Speedup |
| --- | ---: | ---: | ---: |
| 32³, 73 events / 132 group observations | 6.128 s | 4.568 s | 1.34× |
| 64³, 73 events / 408 group observations | 53.735 s | 36.943 s | 1.45× |

Both comparisons reproduced complete tracking/partition/energy records exactly
in the warmup and all three repetitions. Host replay time fell by about 25%
and 31%, respectively. This is a useful reduction, not evidence that the full
tracking overhead has disappeared. There are still two distance-gate searches
and candidate selection to perform.

The frozen December baseline is preserved. `HOST_REDUCTIONS.json` records
the exact previous/optimized hashes for the two host files and the subsequent
profile-sampling memory refactor described below. `check_baseline` rejects
changes outside that explicit replacement list and still verifies all other
frozen source and evidence hashes. New runs fingerprint this version manifest
and the actual source files.

## First 256³ GPU probe: analyzer memory failure

The compgpu3/GPU 1 probe failed at the first analysis event, before tracking.
XLA requested a single 22,621,831,640-byte allocation (21.07 GiB). The sampled
4,288 MiB process peak records allocated memory before failure; it is not the
memory requirement or evidence of room available. Slow constant-folding
messages preceded the allocation failure but were not the fatal error.

The profile-aware sampler previously materialized all six exterior pressure,
field, distance, validity and optional coordinate candidates on both sides.
At 256³ the periodic padded analysis grid is 288³, making these intermediates
large even before any sparse catalog is produced.

`get_profile_aware_post_pre_shock_values` now uses `lax.scan` to evaluate one
candidate at a time and retain only the best candidate so far. The exterior
offsets, exit search, opposing-normal limits, positive/finite validity tests,
pressure selection and returned fields are unchanged. Strict comparisons
retain the first candidate on ties. Initializing from candidate zero preserves
the original raw fallback values/coordinates when every candidate is invalid.
The original function from Git is the numerical reference in
`test_streamed_profile_sampling.py`. No new stage/tiling mode is required.

On the local CPU, the compiler's temporary-buffer plan for one 32³ profile
sampler with coordinate export falls from 38,240,512 to 6,849,008 bytes. This
is a **single-sampler CPU estimate**, not a GPU peak or a claim that the full
256³ workflow fits. The actual GPU probe must be repeated after pushing this
fix. Keep the failed directory and use a new output directory for the retry,
for example `outputs/four_winds_memory_iwr_compgpu3_n256_retry`.

Before retrying 256³, run the sampler and periodic regression controls on the
selected GPU. A complete small-grid application can additionally be checked
with the existing `run_four_wind_pilot --verify-offline`; the memory-probe and
three-trial benchmark commands below remain the same.

Local validation passes 93 regressions and the full 32³/73-event application:
3,539 primary comparisons and all 73 tracking/energy events pass the existing
within-version online/offline checks. A separate comparison with the original
monolithic products matches histogram/discrete fields but fails the strict
cross-version threshold in 54 thermalization-flux arrays (maximum absolute
difference 5.73e-6). The new compilation/loop structure changes floating-point
rounding; old/new flux arrays must not be described as identical or as passing
that cross-version check. No tolerance was relaxed. Both the failed comparison
and the passing within-version checks are retained in the memory checkpoint.

## Run the memory check before the production benchmark

Use the selected GPU host and one currently free physical GPU. Activate the
working Python 3.12 environment. The following commands assume `THESIS_PY`
points to that interpreter and `CUDA_VISIBLE_DEVICES` selects exactly one GPU.
Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for both runs.

The accepted 32³ metadata below is committed evidence. Matching its prescribed
discrete mass/mechanical coefficients avoids changing injection rates with
grid-mask volume. Neither mode retains a sequence of full gas states.

```bash
"$THESIS_PY" -m experiments.turbulence.benchmark_four_wind \
  --num-cells 256 --num-analysis 73 --t-end 0.45 \
  --match-source-budget outputs/phase6_four_wind_gpu_validation/n032_metadata.json \
  --memory-check --require-gpu \
  --output-dir outputs/four_winds_memory_n256

cat outputs/four_winds_memory_n256/memory_check.json
```

The memory check compiles the **same** hydro/analyzer and runs the full tracked
schedule once, so it reaches both the developed background and active winds.
It records separate compiler argument/output/temporary/alias estimates,
sampled worker GPU memory, whole-worker host RSS, maximum catalog size and
tracker-owned geometry. Compiler estimates are not additive process peaks;
catalog geometry excludes KD trees, neighbor arrays and grouping edges.
Sampled GPU peaks can miss brief allocations. Host peaks include compilation
and readback. A completed probe is a memory/flow-health check, not equivalence
or physical validation. A failure preserves the worker log, available compiler
plans and GPU memory samples. Do not treat compilation alone as a fit check.

Inspect this result before proceeding. A 256³ physical five-variable float32
gas state alone is 320 MiB, but solver carries, gradients, diagnostic halos and
temporary arrays can make the actual peak much larger. No GPU-memory fit is
claimed in advance.

If the complete memory probe succeeds with room available, run:

```bash
"$THESIS_PY" -m experiments.turbulence.benchmark_four_wind \
  --num-cells 256 --num-analysis 73 --t-end 0.45 --repeats 3 \
  --match-source-budget outputs/phase6_four_wind_gpu_validation/n032_metadata.json \
  --require-gpu --output-dir outputs/four_winds_benchmark_n256

cat outputs/four_winds_benchmark_n256/summary.csv
"$THESIS_PY" -c 'import json; d=json.load(open("outputs/four_winds_benchmark_n256/benchmark.json")); print(json.dumps(d["verification"], indent=2))'
```

The benchmark uses fresh sequential diagnostics/tracked workers, one excluded
warmup and three measured runs per mode. It checks final gas/driving hashes,
iteration counts, primary products, tracking replay and power/energy records
outside timings. It does not claim stored-state equivalence at every 256³
event. `--verify-offline` remains limited to grids no larger than 64³.

After the GPU measurements, compare selected-time raw detections and observed
groups side by side. Do not replace the thesis production results with these
32³/64³ optimization checks, and do not infer source ancestry from colors.
