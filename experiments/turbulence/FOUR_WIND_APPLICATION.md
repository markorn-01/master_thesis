# Four-wind turbulence pilots

The 32³ and 64³ runs documented here are pilot studies. The thesis production
target is at least 256³ cells. See [Host reductions and the 256³ production
check](HOST_OPTIMIZATION.md) for the memory check and benchmark procedure.

The accepted source-free/single-wind code and its detector/tracking/energy rules
are pinned by `outputs/phase6_frozen_baseline_2026_12_02/baseline.json`.
New adapters add four scheduled sources and source-level slices. They do not
assign shocks to wind sources or promise four separate tracked objects.

## Fixed 32³ pilot

- 32³ periodic ideal-gas hydro, initial density 1, pressure 0.50, gamma 5/3.
- Driven continuously with velocity parameter 2, seed 42, CFL 0.4.
- Four tetrahedral positions from Phase 5, strengths 1.5/1/0.75/0.75.
- Starts at 0.25/0.27/0.29/0.31; radius 0.0625; base mass parameter 0.1;
  wind speed 10. Run 0–0.45, 73 events at interval 0.00625.
- Original periodic grouping, two physical temporal gates, batched support,
  live measured group power and accepted-segment energy integration.
- Exact source activation and complete hydro/driving carry, without restart.

The 0.25 pre-wind period is a controlled spin-up, not a claim of stationary
fully developed turbulence. Prescribed EI mechanical coefficients are recorded;
they are not a measured net gas-energy input or wind-owned shock heating.

## GPU commands

First commit/push this preparation on `phase6/hydro-turbulence`. On the chosen
GPU host, preserve any untracked output before pulling. A stash containing
outputs is a temporary backup; keep the local copied evidence as well.

```bash
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before final Phase 6 application" -- outputs
git switch phase6/hydro-turbulence
git pull --ff-only
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
```

Choose a currently free, working slot using `nvidia-smi`. Replace `SLOT` below
with its numeric index. Setting the variable selects a device; it does not
reserve the shared GPU.

```bash
export CUDA_VISIBLE_DEVICES=SLOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment
"$THESIS_PY" -m unittest tests.experiments.test_four_wind_turbulence
"$THESIS_PY" -m experiments.turbulence.run_four_wind_pilot \
  --num-cells 32 --num-analysis 73 --t-end 0.45 \
  --source-strengths 1.5 1 0.75 0.75 \
  --source-start-times 0.25 0.27 0.29 0.31 \
  --verify-offline --require-gpu \
  --output-dir outputs/four_winds_turbulence_iwr_n032
cat outputs/four_winds_turbulence_iwr_n032/equivalence.json
cat outputs/four_winds_turbulence_iwr_n032/checks.json
```

The output directory must be new. Preserve a failed/incomplete directory and
use a new name for a rerun; do not overwrite it or declare it accepted.
The offline verification deliberately evolves a second simulation and then
analyzes its retained states; repeated event logs are expected.

## One resolution control

After checking/copying the main run, use its metadata as the reference:

```bash
"$THESIS_PY" -m experiments.turbulence.run_four_wind_pilot \
  --num-cells 64 --num-analysis 73 --t-end 0.45 \
  --source-strengths 1.5 1 0.75 0.75 \
  --source-start-times 0.25 0.27 0.29 0.31 \
  --match-source-budget outputs/four_winds_turbulence_iwr_n032/metadata.json \
  --verify-offline --require-gpu \
  --output-dir outputs/four_winds_turbulence_iwr_n064
cat outputs/four_winds_turbulence_iwr_n064/equivalence.json
cat outputs/four_winds_turbulence_iwr_n064/checks.json
```

The discrete source masks contain different numbers of cells at each resolution.
The control adjusts the shared mass parameter to match all four actual mass
rates and prescribed mechanical coefficients. It retains geometry, source
strengths, starts and radius. This is a resolution control, not a proof of
convergence or matching physical identities between grids.

## Products and interpretation

The existing compact histories, histograms, sparse catalogs, periodic tracking
and energy products are written as before. Catalog schema 6 adds four source
positions, strengths, actual solver-precision start times and activation flags.
Only active source spheres exclude samples. Known sampling endpoints inside
any active sphere are excluded from usable power; unknown endpoints remain
unusable. Source metadata does not assign physical ownership.

`source_planes_XXXX.npz` stores four planes with density, pressure and all three
velocity components: two XY planes near z=0.375/0.625 and two XZ planes near
y=0.375/0.625. Since each requested coordinate lies on a cell boundary, the
upper neighboring cell center is chosen consistently; the actual coordinates
are recorded and must be used for slice overlays. These are slices, not
line-of-sight projections or exact reconstructed-surface intersections.

Review fixed events near 0.24375, 0.35 and 0.45, plus accepted branches where
present. Report gray/retained populations, dominant-group fraction, continued
segment lengths, gate-specific relations, source-overlap exclusions and usable
area/time coverage. A connected multi-sheet network and short histories are
possible limitations of this fixed geometric model, not reasons to tune it
until each source acquires its own label.

## Completion gate

1. Accept main/control execution and fresh copied-data checks.
2. Inspect one synchronized spatial/measurement animation and a source-level
   slice comparison. Assess periodic smoothing only if it helps interpretation.
3. Measure the final configuration's diagnostics versus full live tracking and
   energy, excluding compilation/warmup and using three measured repetitions.
4. Write the application result and its limitations together. Stop adding
   algorithms or physical claims unsupported by these tests.

## Checked CPU results

Both actual application runs passed all 73 events and 3,539 primary-field
comparisons, with exact added planes, final gas/driving states, tracking and
energy replay. Eighteen focused tests passed. The mass diagnostic uses a
unit-density-centered float32 sum checked against retained-state float64 sums;
the initial failed flat-reduction CPU trial is preserved. The gas evolution,
source parameters and acceptance tolerances were not changed by that correction.

| Result | 32³ | Matched 64³ |
| --- | ---: | ---: |
| Group observations | 132 | 408 |
| Segments / single-observation segments | 49 / 30 | 131 / 55 |
| Final retained groups | 2 | 13 |
| Largest group's share of final selected samples | 97.5% | 94.2% |

The dominant network predates wind activation in both runs. At 64³, compact
segments near the sources also have accepted histories lasting approximately
0.10–0.18 time units. They are useful local histories, but spatial proximity
does not establish source ownership. More groups at 64³ do not imply more
physical shocks or convergence. A source-centered window without detections
does not establish shock absence elsewhere around that source.

The accepted 32³ CPU benchmark used one excluded warmup and three measured
repetitions per fresh worker. Diagnostics took a median 64.89 s; tracking plus
live power/energy took 73.51 s, adding 13.3%. Output per trial was 43.56 MB and
46.80 MB. Primary products and final/driving hashes matched across modes;
repeated tracking/energy and reference checks passed outside timings. These
are historical local CPU costs, separate from the GPU results below.

Curated artifacts: `outputs/phase6_four_wind_preparation/`. Results and their
limits are written together in `reports/phase6_four_wind_results.tex`.

## Accepted GPU results on 3 December 2026

The 32³ application, matched-budget 64³ control and final 32³ GPU benchmark
passed. Local copied-data checks validate the original source/product
fingerprints, all primary products and extra planes, reference partitions and
decisions, fresh power/energy rows and independent scalar/branch accounting.
Small association-score reproduction differences (maximum 3.56e-15) are
within the unchanged 1e-12 bound; decisions and group statistics reproduce.
Full final-state equality is recorded from the GPU checks, not independently
recomputed locally from copied gas arrays.

The 64³ GPU run ends with 20,467 selected samples, 13 retained groups and
161 gray samples. Four compact near-source segments have 0.10–0.18 accepted
time units of history. An extended segment that predates wind activation
still contains 94.2% of final selected samples. This is measured geometric
structure, with unresolved physical identity and source ownership.

| GPU benchmark, NVIDIA TITAN Xp | Diagnostics | Tracking and energy |
| --- | ---: | ---: |
| Median time, excluding compilation/warmup | 9.13 s | 19.73 s |
| Minimum–maximum | 9.01–9.18 s | 19.53–20.35 s |
| Output per trial | 43.55 MB | 46.81 MB |
| Sampled whole-worker GPU peak | 686 MiB | 686 MiB |

Tracking and energy add 10.60 s (116.1%), or 2.16 times the diagnostic
workflow's total runtime. Each fresh worker used one excluded warmup and
three measured repetitions. Final/driving hashes, primary products and
repeated tracking/energy passed; reference checks ran outside timings.
Memory includes compilation/warmup, and sampling can miss brief peaks.
The 64³ configuration was not benchmarked. These are configuration-specific
measurements, not a general scaling or GPU-memory-equality claim.

Final curated evidence is in `outputs/phase6_four_wind_gpu_validation/`.
It includes a 73-frame control animation, source-level context views,
four compact near-source histories, GPU cost figures and machine-readable
validation reports. The close-up histories use full groups selected by the
largest final retained sample count within each fixed radius-0.125 source
neighborhood; this display selection does not assign physical ownership.
The results/limitations draft in `reports/phase6_four_wind_results.tex` now
uses the GPU case. The bounded experiment plan is complete; review and
integrate the checked figures/draft without adding another experiment cycle.

## Reproducing the GPU benchmark and figures

These commands document the accepted runs. Use fresh output directory names
when reproducing them; the original GPU outputs remain unchanged.

```bash
"$THESIS_PY" -m experiments.turbulence.benchmark_four_wind \
  --repeats 3 --require-gpu \
  --output-dir outputs/four_winds_benchmark_iwr_n032
cat outputs/four_winds_benchmark_iwr_n032/summary.csv
"$THESIS_PY" -c 'import json; d=json.load(open("outputs/four_winds_benchmark_iwr_n032/benchmark.json")); print(json.dumps(d["verification"], indent=2))'
```

Copied GPU products can be checked and rendered with the same commands used
for CPU evidence, substituting their run directory:

```bash
python -m experiments.turbulence.review_four_wind \
  outputs/four_winds_turbulence_iwr_n064 \
  --output-dir outputs/four_winds_turbulence_iwr_n064_review
python -m experiments.turbulence.animate_four_wind \
  outputs/four_winds_turbulence_iwr_n064 --fps 3 \
  --output-dir outputs/four_winds_turbulence_iwr_n064_animation
python -m experiments.turbulence.plot_four_wind_cost \
  outputs/four_winds_benchmark_iwr_n032/benchmark.json \
  --output outputs/four_winds_benchmark_iwr_n032/cost.png
python -m experiments.turbulence.plot_four_wind_local_histories \
  outputs/four_winds_turbulence_iwr_n064 \
  --review-dir outputs/four_winds_turbulence_iwr_n064_review \
  --output outputs/four_winds_turbulence_iwr_n064_review/near_source_histories.png
```

Accepted raw trial directories support later verification and remain local.
The curated checkpoint's commit-path list selects the draft and final evidence.
Superseded scratch renders and interrupted trials can be removed after their
accepted replacements are checked; they are not part of this final checkpoint.
