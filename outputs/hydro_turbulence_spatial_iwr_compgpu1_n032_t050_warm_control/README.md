# Periodic turbulence: synchronized spatial review

`periodic_turbulence_spatial.gif` shows all 21 saved events from the validated
warmer 32³ GPU run, from t=0 to 0.50. Playback is 2 fps (10.5 seconds total).
The renderer decoded all 21 GIF frames and checked their dimensions/durations.
It uses saved catalogs, density slices and histories only; no simulation or
shock finder was rerun. No mesh, grouping or temporal identity is inferred.

## Panels

- **Left:** every detected surface sample in the physical periodic box,
  colored by profile-aware Mach number. The camera and box limits stay fixed.
  The faint plane indicates the saved density-slice location.
- **Right:** the saved XY gas-density slice at z=0.515625, with nearby surface
  samples overlaid at their refined XY positions. A sample is included only
  when its minimum-image z distance to that plane is at most 0.5 cell
  (0.015625 in code units). This is a finite-thickness slab, not an exact
  surface intersection or a projection of every 3D point. Black means higher
  density and white means lower density on a fixed logarithmic scale.
- **Shared point colors:** Mach uses the same fixed 0–6 display range in both
  panels. Values above 6 saturate in yellow; those samples remain present and
  their number is printed in each frame. Magenta crosses mark invalid Mach.
  Color clipping affects display only, not saved measurements or histograms.

All samples are displayed in this run; the default 20,000-point 3D display limit
is never reached. All selected slab samples are shown on the right. Periodic
surfaces may appear split at opposite box edges. Points at successive events
are independently detected samples, not tracked particles or persistent objects.

The visual review shows evolving irregular detected sheets and their relation
to the slice density structures. The peak-count event t=0.25 contains 6272
samples, of which 170 are in the displayed slab; the final event contains 3790,
of which 136 are in the slab. The slab need not peak when the full-box count
peaks. Missing points do not establish physical shock absence.

## Files and validation

- `preview_0000.png`: initial uniform state without detections.
- `preview_0004.png`: first nonempty event, t=0.10.
- `preview_0010.png`: peak full-box sample count, t=0.25.
- `preview_0020.png`: final event, t=0.50.
- `render_metadata.json`: fixed scales/camera, per-event counts, frame checks,
  hashes of inputs and renderer/reviewer sources, and display semantics.
- `test_validation.json`: 13 focused tests passed (periodic spatial selection,
  geometry/validity checks and evolution-review accounting).

The peak and final PNGs were visually inspected. This is postprocessing of the
pressure-0.50 control; it does not repair the colder setup's instability,
establish stationary turbulence, validate physical completeness or implement
periodic group tracking.

## Reproduce

From the repository root with NumPy, Matplotlib and Pillow available:

```sh
python -m experiments.turbulence.animate_spatial \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  --fps 2 \
  --output-dir outputs/hydro_turbulence_spatial_iwr_n032_t050_warm_repeat
```

Only postprocessing is needed; no GPU or JAX execution is required.
