# Checked 64³ online turbulence tracking animation

`online_tracking_evolution.gif` contains all 81 saved events from t=0 to 0.50
at 2 fps (40.5 seconds). Every frame was decoded successfully. The source run
is `outputs/hydro_periodic_tracking_batched_iwr_n064_t050_81events/`.

The four panels show:

1. Original 3D detected samples colored by the saved online T segment IDs.
   Gray samples are outside retained groups. This view has no mesh smoothing.
2. The XY gas-density slice at z≈0.5078 and detected samples within half a
   cell of that slice. It is not a projection of every 3D sample.
3. Full-3D sample counts along accepted segment histories (logarithmic axis).
4. Group median shock Mach and the 16th–84th percentile range. Each valid
   sample has equal weight; shading is not uncertainty or area weighting.

Camera, axes and color limits are fixed. Histories and combination notices
are revealed only through the current event. Only accepted one-to-one
continuations preserve IDs; combinations create new child IDs. T labels
identify geometric segments, not established physical shock identities.
Colors repeat across the full sequence; labels identify segments explicitly.

`render_verification.json` records frame accounting and source/input
fingerprints. The renderer first reproduced the tracking using reference
support and checked the copied primary products. The companion review is in
`outputs/hydro_periodic_tracking_batched_review_iwr_n064_t050_81events/`.

The tracking overview and initial (0000), combination (0024), middle (0040)
and final (0080) PNG previews were visually inspected. No numerical source
or raw GPU output was changed. This completes the bounded 64³ workflow and
visualization check; it does not validate physical identities, shock
completeness, stationary turbulence, convergence, power or energy integration.
