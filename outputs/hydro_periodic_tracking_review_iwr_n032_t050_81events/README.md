# Full-interval GPU32 online periodic tracking: local review

Input: `outputs/hydro_periodic_tracking_iwr_n032_t050_81events/`, copied from
compgpu1. Recorded revision: `6e92ff5b0a0defac00b71885d74002d8076900b2`.
JAX 0.6.2, Python 3.12.16; 32³ periodic hydrodynamics, pressure 0.50,
CFL 0.4, seed 42, driving velocity 2. Analysis uses 81 events over t=0–0.50.

## Verification

- All 536 unique source/input fingerprints checked by the local review match.
- All 3,680 saved primary fields are exact online/offline matches. Histogram
  accounting and finite/positive-flow checks pass.
- Local incremental replay reproduces every spatial partition, segment ID,
  graph relationship, group statistic, CSV record and final tracker counter.
- 77/81 complete local records are exact. Four candidate-score records differ
  by at most 3.553e-15, below the existing 1e-12 reproduction tolerance;
  decisions and statistics are exact, and acceptance rules were unchanged.
- The GPU's online/offline comparison reports all 81 tracking records exact,
  exact final gas arrays and driving carry, and equal segment iteration counts.
  Complete gas arrays/carry are not available in the copied compact output
  for independent local repetition of those comparisons. Intermediate full
  gas states were not checked by this compact verification mode.
- Maximum recorded mass relative error: 1.1921e-7 (unchanged limit 1e-5).

`local_review.json` records these checks and fingerprints. The original copied
GPU result files remain unchanged.

## Group histories

- 144 group observations, 54 segments, 19 segments with continuation and
  35 single-observation segments.
- 90 shared continuation links and three shared geometric combinations.
- Fifteen gate-specific relationships (12 continuations, three combinations)
  remain recorded without ID inheritance.
- T35 spans 61 observations from t=0.125 to 0.50. It is the dominant connected
  geometric network, not an independently established single physical shock.
- At t=0.50: 3,759 detected samples, 3,678 samples in four retained groups,
  and 81 samples outside retained groups. T35 contains 3,588 samples; T51,
  T52 and T49 contain 38, 23 and 29 samples, respectively.

`tracking_overview.png` panels: detected/grouped sample counts (top left),
current group counts (top right), segment lifetimes (bottom left), and group
median Mach (bottom right). Lines join accepted one-to-one continuations only.
Groups and samples are geometric measurements, not conserved material objects.

The longer live workflow and its postprocessing pass for this configuration.
Short fragments and large connected networks remain limitations; this result
does not validate physical identities, shock completeness, stationarity,
energy budgets or runtime/memory performance.
