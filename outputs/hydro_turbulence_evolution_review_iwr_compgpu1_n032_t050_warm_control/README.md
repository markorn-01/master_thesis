# GPU turbulence-evolution overview

`evolution_overview.png` was rendered on the GPU host from the completed warmer
32³ run's compact histories and histograms. `evolution_summary.json` records
the measurements and input hashes. Local review reproduced that summary exactly,
verified its input/reviewer hashes, and visually inspected the copied PNG.

The six panels show whole-box gas energies, gas RMS local Mach, density extrema,
surface-sample counts, shock Mach percentiles and sampled density-ratio
percentiles. Read them left to right, first the top row, then the bottom row.
Gas RMS Mach and shock Mach are different measurements. Shading is population
spread, not uncertainty. Empty shock measurements remain gaps.

The evolution is not stationary: gas internal energy continues increasing while
the late-time RMS gas Mach and detected sample count decrease. The figure
does not identify the individual causes of those changes or track objects.
See the sibling run's README for numerical observations and validation limits.

Reproduce the plot into a fresh output directory:

```sh
python -m experiments.turbulence.review_evolution \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  --output-dir outputs/hydro_turbulence_evolution_review_iwr_n032_t050_warm_repeat
```
