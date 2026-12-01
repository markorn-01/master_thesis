# Online-tracking animation: 25-event rendering check

Input: `outputs/hydro_periodic_tracking_iwr_n032_t015/`, the accepted compgpu1
GPU32 live-tracking run. This folder contains postprocessing only, not a new
simulation. The 81-event t=0.50 tracked GPU run remains pending.

- `online_tracking_evolution.gif`: all 25 analysis events, 2 fps, 12.5 seconds.
- `preview_*.png`: initial, midpoint, shared-combination and final frames.
- `render_verification.json`: decoded-frame checks, original-sample accounting,
  progressively revealed history counts, readback summary and fingerprints.

Top left: original 3D samples colored by the saved segment IDs. Top right:
XY gas-density slice at z=0.515625 with samples within ±0.5 cell. Bottom
left: complete-3D sample counts per segment (logarithmic scale). Bottom right:
median Mach and 16th–84th percentile sample ranges, with equal sample weights.
Gray detections remain outside retained groups. Axes, camera and color scales
are fixed. The largest three current groups are labeled on the count plot;
all samples and curves are retained. The branch banner appears only after
the child's observation; no future group measurements are drawn.

The readback review checks all 1,160 primary fields exactly, all recorded
fingerprints, and all grouping decisions/IDs/statistics. As documented in the
preceding local review, four complete candidate-score records reproduce with
roundoff ≤3.553e-15, below the existing reproduction tolerance. The original
GPU tracking comparison reports 25/25 exact records.

Initial, combination and final previews were visually inspected. There is no
mesh smoothing, new grouping or physical shock-identity proof in this display.
