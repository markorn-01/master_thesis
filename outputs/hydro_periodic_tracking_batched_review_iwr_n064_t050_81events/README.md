# 64³ periodic turbulence: copied-run review

## Checked result

Run: `outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events/`.
Recorded GPU revision: `c2a26cd6fb5e3f48cc888744cd4328584ea7024d`.
The user ran this experiment on compgpu7 and copied the completed output here.
The recorded environment is JAX 0.6.2 and Python 3.12.16 on GPU; a GPU model
or process-memory peak is not inferred from that host name.

The run uses 64³ periodic hydrodynamic cells, no wind sources or magnetic
field, pressure 0.50, CFL 0.4, seed 42, driving velocity 2, and 81 events over
0 ≤ t ≤ 0.50. Online tracking uses batched support; saved-catalog replay uses
the reference support path. This is a workflow check, not a timed benchmark.

Local readback passes:

- All 3,680 compared saved primary fields are exactly equal, including the
  histograms, surface catalogs, background slices and scalar/flow histories.
- All 537 recorded evidence/source fingerprints checked by the reviewer match.
- All saved partitions, decisions, group IDs, statistics, CSV rows and final
  tracking counters reproduce with the reference incremental tracker.
- 69 of 81 local event records are completely exact. The remaining records
  differ only in continuous candidate scores, by at most 1.777e-15, below the
  unchanged 1e-12 reproduction precision. No matching decision differs.
- The GPU verification records all 81 online/reference tracking records exact,
  equal final gas and driving state, and matching per-interval solver counts.
- Recorded finite-positive-flow and driven-motion checks pass; maximum mass
  relative error is 1.1921e-7.

Full gas/driving arrays are not retained, so their recorded equality cannot
be independently rechecked from this local copy. Complete intermediate online
gas states were not captured.

## What the group histories show

| Measurement | 64³ result |
| --- | ---: |
| Saved events | 81 |
| Group observations, summed over all events | 348 |
| Distinct accepted geometric segments | 129 |
| Segments with more than one observation | 73 |
| Single-observation segments | 56 |
| Shared continuation relationships | 219 |
| Shared combination relationships | 12 |
| Gate-specific continuation relationships | 3 |
| Peak detected samples | 32,884 at t=0.3125 |
| Final detected samples | 21,840 |
| Final samples in retained groups | 21,706 |
| Final samples outside retained groups | 134 |
| Final retained groups | 14 |

The longest segment, T40, has 53 observations from t≈0.175 to 0.50 and contains
20,842 samples at the final event. It is the dominant connected geometric
network. It must not be interpreted as one independently identified physical
shock. Smaller transient groups remain, and unsupported links do not inherit
IDs. Combinations start new child segments.

For context, the accepted 32³ run had 144 group observations, 54 segments and
35 single-observation segments; its final event had 3,759 samples and four
retained groups. These counts need not agree across resolutions. The flow
and the physical reach of a cell-based grouping radius change with resolution;
this comparison does not establish convergence or better physical identities.

## Files and reproduction

`local_review.json` retains the checks, scope and fingerprints.
`tracking_overview.png` shows detected/grouped counts, current group counts,
segment lifetimes and group median Mach histories. Sample counts are not
surface area; group Mach summaries give each valid sample equal weight.

```sh
python -m experiments.turbulence.review_tracked_run \
  outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events \
  --output-dir NEW_REVIEW_DIRECTORY

python -m experiments.turbulence.animate_tracked_run \
  outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events --fps 2 \
  --output-dir NEW_ANIMATION_DIRECTORY
```

The animation destination for this check is
`outputs/hydro_periodic_tracking_batched_animation_iwr_n064_t050_81events/`.
It displays the saved online T IDs on original 3D detections, the XY density
slice with nearby samples, and sample-count/Mach histories. It adds no new
grouping, interpolation between states or smooth surface reconstruction.

The animation and decoding check passed: 81 frames, 2 fps, duration 40.5 s.
The tracking overview and previews 0000, 0024 (shared combinations), 0040
and 0080 were visually inspected. Geometry, slice samples and history labels
are readable and their counts agree with the saved frame accounting. The
dominant network fills much of the 3D view; the accompanying thin-slab density
view provides spatial context. This is not a smooth-mesh visualization.

This bounded higher-resolution workflow check is complete. No new simulation,
numerical implementation, acceptance rule or tolerance was added during review.

The evidence supports higher-resolution execution/output/tracking agreement.
It does not establish stationary turbulence, shock completeness, physical
shock identities, resolution convergence, runtime scaling, periodic per-group
power or accumulated measured dissipated energy.
