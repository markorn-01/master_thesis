# Batched periodic tracking: completed GPU benchmark review

Raw input: `outputs/hydro_tracking_batched_benchmark_iwr_n032_81events/`, copied
from compgpu1. Hardware: NVIDIA TITAN Xp; JAX 0.6.2, Python 3.12.16,
NumPy 2.2.6. Setup: 32³ periodic hydrodynamics, 81 events through t=0.50,
pressure 0.50, CFL 0.4, seed 42, driving velocity 2.

Each of three fresh workers performs explicit preparation/compilation, one
excluded warmup and three measured repetitions from the same initial gas
and driving carry. Workers run in fixed diagnostics/reference/batched order.

| Metric | Diagnostics | Reference tracking | Batched tracking |
| --- | ---: | ---: | ---: |
| Median workflow seconds | 11.797 | 83.813 | 27.654 |
| Measured minimum–maximum seconds | 11.625–11.846 | 82.829–85.460 | 27.518–28.554 |
| Added seconds above diagnostics | 0 | 72.016 | 15.857 |
| Overhead above diagnostics | 0% | 610.47% | 134.42% |
| Output per run, decimal MB | 34.763 | 38.422 | 38.422 |
| Sampled whole-worker GPU peak, MiB | 686 | 686 | 686 |
| Whole-worker host RSS peak, decimal GB | 1.158 | 1.163 | 1.163 |
| Preparation/compilation seconds, excluded | 82.757 | 79.629 | 84.930 |

The complete workflow is **3.031× faster** with batched support than with
reference tracking (67.01% less time). The added tracking cost above diagnostics
decreases by 77.98%, but remains 15.857 s. Output size is essentially unchanged;
the reference/candidate difference is two metadata bytes. No observed memory
saving is claimed: these are whole-worker peaks and sampled GPU values, not
isolated tracking-memory measurements or guaranteed instantaneous maxima.

## Local readback checks

- All 3,201 recorded measured-input/worker-report fingerprints match; all
  worker source fingerprints match the tested checkout.
- All eight primary comparisons reproduce exactly: 3,680 fields each,
  spanning every measured run and all three modes.
- Backend metadata identifies reference and batched workers correctly. Every
  measured batched stream reproduces reference partitions, decisions, IDs,
  group CSV/statistics and final counters. Repeated tracking products agree.
- The first reference stream is reproduced from its 81 saved catalogs.
  Local candidate-score roundoff is at most 3.553e-15, below the unchanged
  reproduction tolerance; it does not change decisions or statistics.
- The summary table, speedup ratio, GPU sample counts and peaks reproduce
  from the copied data. All modes report zero GPU query errors.
- Exact warmup/trial final gas hashes, per-event driving hashes, actual times
  and iteration counts remain recorded execution evidence. Full gas/driving
  arrays are not retained for an independent local complete-state comparison.

Original GPU results are unchanged. `local_review.json` records the repeated
checks, fingerprints and ratios; `summary.csv` preserves the recorded table.
`tracking_cost_comparison.png` displays runtime, output size and memory values.
Time error bars show the minimum–maximum range, not a confidence interval.
`make_cost_figure.py` regenerates the figure from the verified benchmark hash.

Timing includes writer construction, synchronized hydro/analysis, transfers,
host reduction, optional tracking, writes and close. Setup/compilation, warmup,
final hashes, byte scans and verification are excluded. Payload includes
histories, histograms, sparse catalogs, slices and tracking audit products;
it excludes worker/benchmark logs and reports and contains no full snapshots.
Memory includes compilation, warmup and caches. Filesystem writes are not
fsync-synchronized; mode order and shared-machine effects limit generalization.

## Checkpoint conclusion

**This performance-validation step is complete for the tested configuration.**
The batched path is explicitly available while reference remains the default.
It accelerates the same tracking output; it does not improve physical object
separation, resolve one-event fragments, establish physical shock identities,
or demonstrate stationarity, high-resolution convergence or general scaling.
No additional optimization or simulation was added during this readback review.
