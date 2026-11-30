# Final controlled four-bubble demonstration

The final Phase 5 movie joins the saved staggered four-source simulation,
checked smooth display, original callback grouping, and schema-2 energy replay.
It performs no hydrodynamic evolution, detection or association.

## Panels

- **Left:** checked detected surfaces, colored by geometric continuation
  segment G00–G16. The camera, unit-domain bounds and z<=0.75 cutaway are fixed.
  Colored points retain groups without approved meshes; gray points are
  samples outside retained groups. Black source stars are active; outlined
  gray source stars are waiting for their configured activation time.
- **Upper right:** each segment's instantaneous measured-power history up to
  the displayed time. Filled points satisfy the strict complete-patch
  criterion; open points measure a usable subset of the surface.
- **Middle right:** accumulated usable-surface energy (solid) alongside the
  original strict diagnostic (dashed crosses). Only accepted continuation
  intervals are joined. Gaps represent omitted intervals, not zero heating.
- **Lower right:** instantaneous usable flux-area percentage for each group.
- **Current-group table:** group ID, sample count, measured power, accumulated
  usable-surface energy, instantaneous area percentage and included fraction
  of the observed segment duration. These use full groups, including samples
  hidden by the spatial cutaway or occlusion. Dashes mean undefined; a first
  usable energy value of zero has no accumulated interval yet.

All panels and the table use the same fixed segment colors. G labels describe
geometric tracking segments, not physical source ownership or a count of all
physical shocks. Source labels S1–S4 are separate from group labels.

## Time and combinations

All 21 actual events over t=0–0.20 are shown. At one frame per second the GIF
lasts 21 seconds and loops. Playback speed is unrelated to the solver's time
step. Only observations already available at the displayed event are plotted;
fixed axis limits use whole-run maxima only for layout.

An annotation shows the latest accepted combination or separation only after
its child event is available. The staggered case has accepted combinations
at t=0.11, 0.12, 0.13 and 0.16. Children start fresh energy integrals; parent
energies remain separately recorded. No conditional or distance-specific link
transfers energy. These are geometric association times, not independently
measured physical collision instants.

## Quantities and validation

Energy and power come from the original sampled thermalization fluxes and
Cartesian area weights, not display triangles. Usable-surface energy does not
fill missing patches or rescale to full area. Area coverage does not bound
energy error or establish complete shock detection. Full metadata and the
strict/usable definitions are in `STAGGERED_FOUR_BUBBLES.md`.

Mesh approval retains the existing same-group support restrictions, defect
and orientation checks, and the requirement that at least 95% of a group's
samples lie within 0.25 cell of its mesh. Each frame is independently fitted;
no temporal interpolation, hole filling or physical topology claim is added.
The original points remain visible whenever a group does not pass.

The renderer checks every energy node ID/time/population against the callback
partition and mesh's original arrays. It checks all GIF frames and time/event
headers after encoding, preserves activation timing in solver precision, and
records per-event data visibility and input/output hashes.

## Reproduction

Build meshes in the existing separate CPU display environment with Open3D
0.19.0, scikit-image 0.25.2 and Matplotlib, leaving the JAX environment intact:

```sh
python -m experiments.wind_bubble.animate_multi_source_groups \
  --root outputs/four_bubbles_staggered_iwr_compgpu1_n064 \
  --display-dir outputs/four_bubbles_staggered_display_n064 --build-only
```

Use `--resume` only for an interrupted build with unchanged inputs/settings/
code. The energy replay must already pass its checks. Render in the same
CPU display environment:

```sh
python -m experiments.wind_bubble.animate_group_energy \
  --root outputs/four_bubbles_staggered_iwr_compgpu1_n064 \
  --display-dir outputs/four_bubbles_staggered_display_n064 \
  --energy-dir outputs/four_bubbles_staggered_usable_energy_review_n064 \
  --output-dir outputs/four_bubbles_staggered_combined_animation_n064 \
  --fps 1 --cutaway-z .75
```

Use fresh output directories to reproduce completed artifacts. The GIF and
selected static PNGs are stored together with verification metadata. Display
construction time is not an online-analysis performance measurement.
