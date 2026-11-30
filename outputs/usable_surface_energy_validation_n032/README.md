# Schema-2 usable-surface energy: compact CPU validation

A fresh nine-event 32³ run over t=0–0.08, strengths [1.5,1,0.75,0.75] and
starts [0,0.01,0.02,0.03], exercised the production callback with both strict
and usable-surface energy. All online/offline, primary, tracking, batch,
energy and final-state checks pass. Eight usable-surface intervals were
checked across 26 group observations.

`metadata.json` and `equivalence.json` are copied from that actual run.
The two side folders preserve its power metadata and CSV histories. Dense
states were not archived; sparse catalogs remain temporary development
outputs. This is a workflow test, not a collision-convergence measurement.

Reproduce with a fresh output directory:

```sh
python -m experiments.wind_bubble.run_four_bubbles \
  --num-cells 32 --num-analysis 9 --t-end .08 \
  --source-strengths 1.5 1 .75 .75 --source-start-times 0 .01 .02 .03 \
  --track-shocks --measure-group-power --verify-offline \
  --output-dir outputs/usable_surface_energy_cpu_n032_fresh
```

81 targeted tests additionally cover exact partial-area integrals, changing
area, explicit valid zero flux, unavailable measurements, coverage ratios,
combination/separation resets, excluded distance-specific links, batch
verification, CSV corruption detection, and existing diagnostics/timing.
