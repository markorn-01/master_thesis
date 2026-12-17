# Dense-cadence spatial tracking review

Open [turbulence_tracking_spatial.gif](turbulence_tracking_spatial.gif):
81 saved events at 2 fps (40.5 s). No new simulation or matching was performed.

- **Upper left:** all original 3D detected samples, colored by persistent T
  segment ID. Gray denotes samples outside retained groups.
- **Upper right:** the saved XY density slice at z=0.515625 with nearby colored
  samples within ±0.5 cell. It is a thin slab, not an all-z projection.
- **Lower left:** full 3D group sample counts, using a logarithmic vertical
  scale to keep small fragments visible.
- **Lower right:** median Mach and 16–84% sample range. These are sample-count
  statistics, not error bars or area-weighted measurements.

T35 tracks the dominant connected network over t=0.125–0.50; it is not proven
to be one physical shock. Curves reveal measurements only up to the displayed
time. New IDs appear at branches or unresolved transitions; gaps are not filled.
Density scales, camera and axes stay fixed. No smoothing or mesh is added.

Close-ups use the same local periodic cut and scales on both sides:

- [T16+T07→T27](combination_h0010.png), t=0.10625→0.11250.
- [T11+T22→T31](combination_h0018.png), t=0.11250→0.11875.
- [T28+T29+T19→T33](combination_h0019.png), t=0.11250→0.11875.
- [Short fragment T45](short_fragment_T45.png): 62 samples at t=0.40 beside
  neighboring detections at t=0.39375 and 0.40625. Gray context is not assigned
  this fragment's identity. This does not prove a physical birth/death.

Combinations pass both distance gates and start new child IDs. They remain
geometric evidence, not independent proof of physical shock mergers. Counts
need not add up because grid samples are redetected rather than conserved.

`group_history.csv`/`.json`, `event_accounting.csv` and `relationships.json`
contain the plotted measurements and associations. `review_windows.json`
records local cuts and counts. `render_metadata.json` records original input,
source and output fingerprints, all 81 frame accounts and fixed display scales.
All 144 group observations, 54 segments, 90 continuation links and three shared
combinations are preserved. Twenty-one focused tests pass; all 81 GIF frames
were decoded and the main/close-up figures were visually inspected.

See [SPATIAL_TRACKING.md](../../experiments/turbulence/SPATIAL_TRACKING.md)
for the method, interpretation and reproduction command. This is saved-data
review, not online tracker, energy or physical-identity validation.
