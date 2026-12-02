# One wind source in turbulent gas

Open `wind_turbulence_evolution.gif`: 61 saved events from t=0 to 0.375,
2 fps, 30.5 seconds. Every GIF frame decoded successfully. The source becomes
enabled at t=0.25 and the turbulent driving continues throughout.

Panels:

- **Upper left:** original 3D detected samples, colored by saved online
  geometric segment IDs. Gray samples are outside retained groups. No smooth
  mesh is reconstructed.
- **Upper right:** XY gas density at z=0.515625, with detected samples within
  half a cell in z. This is a slice/slab view, not an all-z projection.
- **Lower left:** matching gas pressure with the same nearby sample overlay.
- **Lower right:** group median Mach and 16th–84th percentile sample ranges.
  Each valid surface sample has equal weight; shading is not uncertainty.
  The orange dotted line marks activation, the gray line the current event.

The star marks the source position (white OFF, orange ON). The dashed orange
circle is the intersection of the enabled injection sphere with the slice
plane; it is not the shock front. The gas slices retain all physical cells.
The shock catalogs exclude refined positions inside the active source sphere,
while retaining flags for upstream/downstream endpoints inside it.

Camera, axes and scalar color scales are fixed. Histories reveal no future
observations. Colors are determined by saved T IDs and repeat across the full
sequence. Only accepted continuations keep an ID; combinations start new IDs.
These are geometric segments, not wind-owned objects or verified individual
physical shocks. In particular T35 already exists before activation.

The renderer first checks copied fingerprints, products, prescribed source
geometry/mass accounting, histograms and reference tracking replay.
`render_verification.json` records frame accounting and provenance.
Previews 0000, 0039, 0040, 0041 and 0060 were visually inspected, alongside
the companion `wind_pilot_overview.png` in the review directory.

Source run: `outputs/wind_turbulence_pilot_iwr_n032/`.
Review: `outputs/wind_turbulence_review_iwr_n032/`.
No hydro evolution, raw data rewrite, new grouping or physical estimator is
introduced. The checked pilot and visualization are complete; physical
identity, shock completeness, stationarity, wind/background causal separation,
power and accumulated measured dissipated energy are not established here.
