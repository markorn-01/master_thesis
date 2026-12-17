# Persistent segment colors and histories

Open `periodic_segment_histories.gif`: 21 decoded frames, 2 fps, 10.5 s.
Left: original detected surface samples colored by conservative T segment ID.
Upper right: sample count per segment. Lower right: median Mach and 16–84%
sample range. Colors agree across geometry, curves and current-segment legend.
Gray denotes small/invalid components outside retained groups.

Only connections accepted at both distance gates inherit IDs. Single
observations appear as points; no curve joins unsupported intervals. Curves
reveal no future measurements, while axes and camera remain fixed. A new T ID
does not prove a new physical shock. Histories use sample counts, not area
weights. No smoothing or new hydrodynamic run was used.

`segment_history_overview.png` shows the complete timeline. Five previews
cover events 0, 4, 10, 17 and 20. `render_metadata.json` records colors,
per-frame accounting and source/history/output hashes. The renderer recomputed
all statistics and memberships from the checked original catalogs.

Result: 36 group observations → 31 geometric segments; five accepted
continuation links, twelve gate-specific links kept separate. Four segments
have temporal continuation and 27 have one observation. Complete turbulent
shock identity tracking is not established.

See [`SEGMENT_HISTORY.md`](../../experiments/turbulence/SEGMENT_HISTORY.md)
for commands and validation details.
