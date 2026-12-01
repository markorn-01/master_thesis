# Group-colored periodic turbulence review

Open `periodic_spatial_groups.gif`: 21 decoded saved events, 2 fps, 10.5 seconds.
All physical samples are drawn, with a fixed box/camera and density color scale.
The left panel shows 3D periodic spatial groups; the right shows the density
slice at z=0.515625 with group-colored samples in a ±0.5-cell periodic slab.

**Colors mean size rank within the current frame, not persistent identity.**
Rank 1 is the largest current connected component. Colors/labels reset at
each event. Gray samples belong to small raw components or invalid geometry;
they are preserved. No temporal matching, mesh or new shock detection is used.

`comparison_0004.png`, `comparison_0010.png` and `comparison_0020.png` show
ordinary versus periodic grouping of the same sample geometry at t=0.10,
0.25 and 0.50. Colors rank groups separately within each panel, so matching
colors do not establish correspondence. `preview_*.png` shows frames from
the periodic movie, including the initial empty state.

The final preview and ordinary/periodic comparison were visually inspected.
`render_metadata.json` records frame decoding, fixed geometry/scales, input
and source hashes, and the explicit absence of temporal identity colors.
The grouping verification and all partition fingerprints were checked before
rendering. This step's focused and legacy grouping tests pass all 27 checks.

At t=0.25, a single large connected network dominates. That is the outcome of
the unchanged local graph rule, not evidence that the whole box contains only
one physical shock. The movie establishes periodic spatial display consistency,
not tracking, physical shock separation or stationary turbulence.
