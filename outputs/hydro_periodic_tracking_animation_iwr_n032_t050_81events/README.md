# Full-interval online tracking animation

Input: `outputs/hydro_periodic_tracking_iwr_n032_t050_81events/`, the accepted
compgpu1 GPU32 live-tracking run. This folder contains postprocessing only.

Open `online_tracking_evolution.gif`: **81 decoded frames at 2 fps, 40.5 s**.
Initial, shared-combination and final previews were visually inspected.

1. **Top left:** all original 3D detected samples colored by the saved online
   segment IDs. Gray samples remain outside retained spatial groups.
2. **Top right:** the saved XY gas-density slice at z=0.515625, with samples
   within a periodic slab of ±0.5 cell. This is not an all-z projection or
   a reconstructed surface intersection.
3. **Bottom left:** full-3D sample count per segment on a logarithmic axis.
   The largest three current groups are labeled; every curve is retained.
4. **Bottom right:** median Mach with 16th–84th percentile sample range for
   each segment. Samples have equal weights; bands are not uncertainty.

Camera, axes and density/Mach limits are fixed over the complete sequence.
Histories and branch banners reveal only observations available at the current
event. A shared geometric combination starts new child IDs. Gate-specific
connections do not propagate IDs, and missing intervals are not filled.
Original detected positions are displayed without mesh reconstruction,
smoothing or interpolation between events.

`render_verification.json` records the 81 decoded frames, original sample
accounting, causal-history counts, readback summary, and source/input hashes.
The paired local review is in
`outputs/hydro_periodic_tracking_review_iwr_n032_t050_81events/`.

T35 follows a large connected network from t=0.125 to 0.50; this does not
identify one physical shock. Single-event fragments and small late groups
are kept visible. This completes the planned longer integration/animation
check, without physical-identity, stationarity, energy or cost validation.
