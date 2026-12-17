# Batched periodic support: equivalence and local host timing

Input: the measured catalogs/partitions in
`outputs/hydro_tracking_benchmark_iwr_n032_81events_retry/tracked/trial_00/products/`.
The benchmark input fingerprints were checked before the experiment.

The baseline event/expanded-event source modules were loaded from recorded
revision `fa7a54089cd1528fa801e78468a6e3b4c42a3c8c` and checked against their
original benchmark hashes. Exact source snapshots are in `reference_sources/`.
Other benchmark dependencies retained their recorded hashes. GPU artifacts
and historical provenance files remain unchanged.

Both the refactored default and opt-in batched candidate reproduce all
**81 complete local reference records exactly**, including 160 gate records,
partitions, candidate scores, decisions, group IDs and statistics. The frozen
reference also reproduces the recorded GPU decisions/statistics, with the
previously accepted cross-host score precision policy. Final counters match:
144 group observations, 54 segments and 108 relationships.

The six new support controls and 64 existing regression controls pass
(70 tests total). They cover threshold-adjacent arithmetic, signed normals,
periodic seams, ambiguities, five-way events, empty catalogs, negative labels,
input preservation, batching boundaries, writers and streaming behavior.

## Measured host replay

After warmups, three measured runs per mode used alternating order. No
cProfile was active. Catalogs were preloaded and comparisons were untimed.
Timers cover tracker `push`/`finish`, excluding file reads/writes, hydro and
device transfers. Every measured output was compared with the reference.

| Implementation | Median seconds | Minimum–maximum seconds |
| --- | ---: | ---: |
| Frozen reference | 18.929 | 18.859–19.701 |
| Batched support | 4.578 | 4.475–4.614 |

Local host tracker speedup: **4.13×**. Host: local Mac, Python 3.10.20,
NumPy 2.2.5. This does not measure a GPU/complete-workflow speedup or establish
scaling, memory improvement, physical shock identities or better separation.

`verification.json` contains the comparisons, timings and source fingerprints.
`host_tracker_comparison.png` displays medians and minimum–maximum ranges.
`make_comparison_figure.py` reproduces the figure from the recorded report.

The default/live matcher still uses the reference support calculation. The
candidate's batching is opt-in. The next step is explicit runner/benchmark
integration and a GPU cost comparison, retaining unchanged correctness gates.
See `experiments/turbulence/BATCHED_SUPPORT.md` for method/reproduction details.
