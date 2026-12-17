# Periodic compact analysis: GPU baseline

Run on compgpu1 GPU 1, with JAX 0.6.2 and Python 3.12.16, using revision
`1cb98838cb9daec3f92d4a6a16ff7a5f9c2d6f34` on `phase6/hydro-turbulence`.
The operator reported all 11 targeted periodic-analysis/continuation tests passed.

## Setup and outcome

Source-free 32³ Cartesian hydrodynamics, periodic gas boundaries and opt-in
periodic shock analysis, five events from t=0 to 0.10, seed 42. The separated
runner reuses one compiled hydro executable for online and retained-state
workflows, preserving the stochastic driving carry between analysis intervals.
Neither a per-step observer nor complete online event-state capture was enabled.

- All 260 saved-field comparisons passed; local readback finds every saved
  online/reference field exactly equal, including floating diagnostic fields.
- Histogram counts reconstruct exactly from the exported sparse catalogs.
- Recorded GPU comparisons show exact final gas and driving-carry agreement.
- Interval iteration counts match: `[3,6,8,10]` (27 steps).
- The flow-health check passes: finite positive gas, driven motion and recorded
  mass-relative error zero.
- Surface samples by event: `[0,0,0,7,1495]`. All 1495 final samples have valid
  sampling and known endpoints; 137 lie in the outermost grid layer.
- All catalog positions/endpoints satisfy the canonical periodic `[0,1)`
  convention and agree with the wrapped stored local-ray coordinates.

The copied products were reviewed locally without rerunning hydro. All 33
recorded implementation fingerprints match the local source files. The review
records file hashes, event counts, geometry conventions and histogram readback
in `copy_review.json`. The original GPU reports are preserved unchanged.

## Scope

This is the accepted short periodic-analysis workflow baseline. It does not
establish stationary turbulence, physical convergence, shock completeness,
periodic object tracking, or runtime/memory performance. Both paths intentionally
share a hydro executable. Complete intermediate online gas states were not
recorded; exact final-state agreement is a recorded GPU result, not an independent
local full-state comparison. Surface samples are not physical object counts.

The configured `dt_max=0.005` is retained in metadata; the existing unsplit CFL
branch does not enforce that limit. The current halo adds temporary dense-grid
work. Grouping, tracking and per-group energy across periodic seams remain
unported. Earlier failed experiments retain their original status.

## Reproduce

Use the recorded revision, the working GPU Python environment, and a fresh path:

```sh
"$THESIS_PY" -m experiments.turbulence.run_separated_pilot \
  --num-cells 32 --num-analysis 5 --t-end 0.10 \
  --periodic-analysis --verify-offline --require-gpu \
  --output-dir outputs/hydro_periodic_compact_iwr_compgpu1_n032_repeat
```
