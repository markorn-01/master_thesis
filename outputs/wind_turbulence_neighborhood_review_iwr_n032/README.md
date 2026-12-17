# Near-source membership review: completed saved-data check

## Question and scope

Do detections near the source form a separate retained object, or belong to
the connected background network? This bounded check uses the accepted 32³
wind/turbulence output and its saved partitions/edges. It evolves no gas,
detects no extra shocks, and changes no grouping or tracking rule.

The three distances 0.15, 0.20 and 0.25 are fixed diagnostic radii in code
units. They are not estimated bubble boundaries, source ownership, or a new
way to classify shocks. Both sides of the temporal activation boundary and
all 61 saved events are included. The reference label T35 is chosen as the
largest final retained segment for descriptive postprocessing, not as an
online or causal wind identifier.

## Findings

T35 was first recorded at t=0.125, before the wind enables at t=0.25. It
contains 5,117 samples at the final event, t=0.375.

| Final distance from source | Selected detections | In T35 | Other retained segments | No retained segment |
| --- | ---: | ---: | ---: | ---: |
| r ≤ 0.15 | 16 | 0 | 0 | 16 |
| r ≤ 0.20 | 22 | 6 | 0 | 16 |
| r ≤ 0.25 | 146 | 130 | 0 | 16 |

Inside r≤0.20, the 16 unretained samples are three entire spatial components
with sizes 11, four and one. Each is below the existing minimum of 20 samples
for a retained group. These are detected samples, not missing detector output;
they do not receive a retained segment identity under the frozen rule.
Component numbers in the JSON are local to the final event, not temporal IDs
or counts of physical shocks.

A shortest edge-count path in the saved final graph connects a T35 sample at
r≈0.18583 to another at r≈0.35972 using seven accepted neighbor edges. All
edges are present in the saved partition and independently satisfy its
recorded criteria:

- Maximum edge length 1.4571 cells, below the 1.5-cell bound.
- Minimum signed normal dot product 0.9118, above the 60-degree cutoff of 0.5.

This gives a concrete reason for the common group label: nearby detections
are linked through valid local neighbors to a more extended component. The
chain is not a fluid path, time trajectory or proof of a single physical shock.
It is one connectivity certificate, not a causal test of wind ownership.

The counts also vary substantially with the chosen distance window. A fixed
source-centered cut cannot itself identify the wind's physical shock surface.
Neither the small unretained pieces nor the larger T35 network is established
as a separate wind-bubble shock by these data.

## Figure

`wind_neighborhood_review.png` shows:

1. **Top row:** matching density views just before activation, at t=0.3125,
   and at t=0.375. All use the same crop and logarithmic density scale.
   Colored points use the original saved T IDs and a thin z slab. The cyan
   circle marks the 0.20 review window; the orange circle marks active
   injection, not a shock boundary.
2. **Bottom left:** counts within each complete 3D diagnostic ball.
3. **Bottom middle:** fractions of samples inside r≤0.20 in T35, other
   retained segments, or small unretained components. Empty windows have
   undefined fractions rather than assigned zero.
4. **Bottom right:** the red seven-edge chain in source-relative coordinates.
   Gray points here provide spatial context; in the upper slice overlays,
   gray instead denotes samples without a retained segment ID.

The figure was visually inspected after caption corrections. Eight focused
tests passed, including four new controls for radius accounting, periodic
distance, same-segment graph traversal and edge-distance/signed-normal
certificates. Existing source/primary/tracking readback is rerun before the
analysis, including the unchanged strict product policy.

## Artifacts and reproduction

- `neighborhood_counts.csv`: all 61 events × three diagnostic radii.
- `neighborhood_review.json`: counts, original row indices/positions for the
  path, certificate, final small-component sizes, scope and fingerprints.
- `wind_neighborhood_review.png`: the inspected overview.

```sh
python -m experiments.turbulence.review_wind_neighborhood \
  outputs/wind_turbulence_pilot_iwr_n032 --output-dir NEW_REVIEW_DIRECTORY
python -m unittest tests.experiments.test_wind_neighborhood tests.experiments.test_wind_pilot_review
```

This saved-data review is complete. It explains the current geometric grouping
near the source without relabeling points as wind-owned, forcing continuations,
lowering group thresholds, or claiming shock completeness, physical identities
or resolution convergence. Raw simulation and tracking output is unchanged.
