# Periodic-boundary audit: known shocks and translation controls

Static 32³ CPU test, JAX 0.6.2. No hydro evolution or production analysis changes.
Five targeted tests pass; the full audit completes 84 comparisons: 42 native
cases and 42 wrapped-halo controls. These are translations of six axis/width
fixtures, not 84 independent physical experiments.

## Setup

One planar Mach-5 RH jump has exact plateau states. A broad smooth return to the
upstream state makes the input periodic; its velocity gradient is expansive,
so it does not introduce another compressive shock. The initial field is not
claimed to be a global steady Euler solution. A two-cell smooth ramp provides a
controlled broadened profile; it is not an exact resolved discontinuity.

Each fixture is rolled to six normal positions (including the seam) and one
transverse position, along each of three axes. The physical jump and conditions
stay the same. A periodic finder should give translated versions of its result.

## Results

| Controlled example | Native finder | Wrapped-halo control |
| --- | --- | --- |
| Interior sharp plane | 900 surface samples | 1024 surface samples |
| Sharp plane at periodic seam | No surface samples | 1024 samples, Mach 5 |
| Two-cell ramp one cell from seam | Median Mach 1.96968 | Mach 5 |
| Sharp plane one cell below opposite edge | Half-cell position error | Correct plane |

All 42 halo cases cover all 1024 transverse columns with one surface sample per
column, recover Mach 5 and sampled density ratio 25/7, and reproduce the known
refined shock plane. Rolled zone/surface masks agree, and common primary surface
fields pass the original rtol=1e-6, atol=1e-8 comparison. No detection or Mach
threshold was changed. The counts measure surface samples/columns, not the
number of physical shocks or an integrated area estimator.

The native outer-layer mask removes the transverse perimeter even for an
interior plane. At a seam, zero edge gradients and nonwrapping interpolation
can remove or bias the front. Near-edge Mach agreement alone does not ensure
correct position or coverage.

## Halo control and limits

The control copies twelve periodic cells around the field, runs the unchanged
primary device analyzer with the same grid spacing, and crops all returned grids
to the original domain. Halo copies are not counted as additional surfaces.
A unit test also compares 12- and 16-cell halos for a broadened seam.

This is an audit control, not an enabled production fix. It does not yet handle
exported periodic endpoint coordinates, periodic grouping/tracking, arbitrary
curved/oblique shocks, mixed boundaries, alternative Mach estimators, turbulent
convergence or performance. The production finder and the accepted separated
GPU startup baseline remain unchanged. No GPU run was required for this audit.

Next implementation: opt-in periodic primary analysis with consistent cropping
and wrapped coordinates, preserving open-boundary cases; validate on saved
pilot states before extending the turbulence experiment.

## Files

- `audit.json`: results, scope and exact source fingerprints.
- `n032/cases.csv`: all case measurements and translation outcomes.
- `n032/details.json`: primary-field comparisons for every translation.
- `n032/reference_profile.csv`: sharp periodic profile used in the figure.
- `n032/periodic_boundary_audit.png`: inspected 2-by-2 summary for x-normal
  planes (the CSV also checks y- and z-normal planes). Gaps in Mach curves mean
  no valid samples. Width is the controlled transition width in cell units.
