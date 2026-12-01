# Opt-in batched periodic neighbor support

## Purpose and implementation

The saved-catalog profile identified temporal matching support as the largest
host cost. `batched_support.py` accelerates that calculation while reusing
the existing candidate construction, coverage/exclusivity tests, maximum-five
arity, conflict optimization and two-gate continuation policy.

The matcher receives a private `_support_builder` hook. Its default is `None`,
which executes the original per-point loop. The live runner and GPU benchmark
still use that reference path. `batched_expanded_tracking` opts in explicitly;
it is not enabled globally. Nonperiodic calls delegate to the reference path.

The candidate queries the same periodic cKDTree in batches of 256 parent rows
with exact search (`eps=0`) and sorted child-row lists. Signed-normal dot
products and minimum-image distances are computed in bulk. Finite-input and
periodic-box checks still run before support is built. Support dictionaries
retain ascending parent/child row traversal, first-insertion order and the
same minimum-distance values, preserving downstream reduction order.

A vectorized dot product can round differently from a matrix-vector product.
Within 64 float64 epsilons of the normal cutoff, the candidate recomputes the
entire original neighbor row using the original matrix-vector expression,
including negative-label neighbors. This guard selects reference arithmetic;
it does not widen the acceptance threshold. Near-cutoff tests protect this case.

Batch size bounds parent rows processed at once; pair temporaries still
depend on neighbor density. No whole-run memory reduction is claimed. No
threshold, state sampling, spatial grouping or temporal acceptance rule changes.

## Frozen-reference validation

`check_batched_support.py` loads the original event/expanded-event modules
from the GPU benchmark's recorded Git revision and checks their original
SHA-256 hashes. Expanded-reference imports are explicitly reconnected to the
frozen event functions. Other benchmark dependencies must retain their
recorded hashes; only the two adapted matcher files may differ.

The checker verifies every recorded input fingerprint, then compares the
frozen matcher with the recorded GPU outputs and both current local paths
(refactored default and batched candidate) with that frozen reference.
All 81 complete local records, 160 gate records, partitions, decisions,
segment IDs and statistics match exactly between the three local paths.
There are still 144 group observations, 54 segments and 108 relationships.
Final counters agree. Original GPU artifacts/manifests are not rewritten.

Historical fingerprint-guarded review scripts require their recorded code
revision; this explicit frozen-reference comparison is the cross-version check.
Reference source snapshots are retained in the output's `reference_sources/`.

Seventy focused/regression tests pass: 44 support/matcher/periodic-streaming
tests and 26 legacy-streaming, writer, benchmark and profile controls. Six new
tests cover translated geometry, negative labels, several batch sizes,
near-cutoff normals, distance boundaries, empty events, five-way events,
ambiguities, opposite normals and input preservation.

Artifacts: `outputs/hydro_batched_support_validation_n032_81events/`.

## Local host timing

One reference and one candidate warmup precede three measured runs per mode.
An additional refactored-default replay is a correctness control. Measured
order alternates: reference/candidate, candidate/reference, reference/candidate.
Timers cover tracker `push`/`finish` on preloaded catalogs, excluding reads,
comparisons, output serialization, gas evolution and device transfers.
No cProfile is active. Each measured result is checked against the reference.

| Host tracker replay | Median seconds | Minimum–maximum seconds |
| --- | ---: | ---: |
| Frozen reference | 18.929 | 18.859–19.701 |
| Batched support | 4.578 | 4.475–4.614 |

The local tracker speedup is **4.13×** on the Mac (Python 3.10.20, NumPy 2.2.5).
This is not a GPU workflow speedup and cannot replace the earlier GPU timings.
It does not improve object-separation accuracy or validate physical shock
identities: the purpose is equivalent computations at lower host cost.

```sh
python -m experiments.turbulence.check_batched_support \
  outputs/hydro_tracking_benchmark_iwr_n032_81events_retry \
  --repeats 3 --output-dir outputs/hydro_batched_support_validation_repeat
```

## Remaining bounded step

The subsequent live integration is now available explicitly through
`run_tracked_pilot --support-backend batched` and
`benchmark_tracking --compare-batched-support`. See
[BATCHED_LIVE_BENCHMARK.md](BATCHED_LIVE_BENCHMARK.md) for the passed local
integration checks and completed GPU comparison: a 3.031× complete-workflow
speedup with unchanged tracking results. Reference remains the default.
The frozen-source experiment above is reproducible at optimization revision
`0cba23eb098f1b9585c0dbd883ca1b16be2cc7bc`; its source guards intentionally
reject later adapter changes. Historical evidence is not rewritten.
