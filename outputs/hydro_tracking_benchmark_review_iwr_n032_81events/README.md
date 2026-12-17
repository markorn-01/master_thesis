# GPU32 periodic tracking benchmark: copied-data review

Input: `outputs/hydro_tracking_benchmark_iwr_n032_81events_retry/`, copied from
compgpu1. Hardware: NVIDIA TITAN Xp. JAX 0.6.2, Python 3.12.16, NumPy 2.2.6.
The completed setup is 32³ periodic hydrodynamics, 81 events through t=0.50,
pressure 0.50, CFL 0.4, seed 42, driving velocity 2.

## Cost measurements

Each mode compiled/prepared its executables once, performed one excluded
warmup, then three measured runs. No new measurements were made by copying
or locally reviewing this dataset.

| Metric | Diagnostics | Diagnostics + tracking |
| --- | ---: | ---: |
| Median workflow seconds | 11.781 | 85.644 |
| Measured minimum–maximum seconds | 11.771–12.097 | 84.601–89.600 |
| Output per run, decimal MB | 34.763 | 38.422 |
| Sampled whole-worker GPU peak, MiB | 686 | 686 |
| Whole-worker host RSS peak, decimal GB | 1.158 | 1.167 |
| Preparation/compilation seconds, excluded | 83.358 | 83.618 |

Tracking adds 73.863 s (+626.95%, total factor 7.269) and 3.658 MB (+10.52%).
Primary output size is identical across modes. Tracking output includes
candidate records, partitions and metadata as well as histories. Full gas
snapshots, worker/benchmark logs and benchmark reports are excluded from
payload sizes. Memory covers the whole worker lifetime, including compilation,
warmup and caches; sampled GPU peaks may miss short allocations.

`tracking_cost_comparison.png` displays the four principal measurements;
runtime error bars show the minimum–maximum range, not a confidence interval.
`summary.csv` preserves the recorded numerical table. To regenerate the figure,
run `python outputs/hydro_tracking_benchmark_review_iwr_n032_81events/make_cost_figure.py`.

## Local readback verification

- All 1,969 recorded measured-input/worker-report fingerprints match, and
  both workers' source fingerprints match this checkout.
- All five primary-product comparisons reproduce: 3,680 fields each, all exact.
- Repeated tracking products and all 81 saved-catalog replay events agree.
  Local candidate-score roundoff is at most 3.553e-15, below the unchanged
  1e-12 reproduction tolerance; decisions and statistics are exact.
- The recorded summary and GPU sample counts/peak values reproduce from
  the copied reports and memory sample tables. Both modes have zero query errors.
- Warmup/measured final gas hashes, driving hashes, actual times and segment
  iteration counts agree as recorded. Full arrays are not retained, so this
  is not an independent local full-state or full-trajectory comparison.

`local_review.json` records the repeated checks and fingerprints. The original
GPU benchmark files remain unchanged. The earlier failed attempt saw multiple
GPUs and produced no accepted timing result; the successful retry is the input
here. No acceptance tolerances or numerical kernels were changed.

The cost is substantial in this configuration. A separate local instrumented
host profile is in `outputs/hydro_tracking_host_profile_n032_81events/`.
It identifies matching support as the next optimization target; it does not
measure a GPU speedup or establish physical shock identities or scaling.
