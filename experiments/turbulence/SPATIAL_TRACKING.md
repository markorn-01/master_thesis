# Spatial review of the dense-cadence segment graph

## Purpose and scope

The cadence comparison established improved geometric continuity using 81
events instead of every fourth event from the same warmer 32³ hydro run.
This review places those checked IDs beside the actual detected samples and
the saved gas-density slice. It does not rerun hydro, the shock finder or the
matcher. The dense graph in the checked cadence result is the authority for
every color, continuation and branch shown here.

Input run: `outputs/hydro_turbulence_cadence_iwr_n032_81events/`.
Input graph/partitions:
`outputs/hydro_turbulence_cadence_comparison_iwr_n032/`.
Output: `outputs/hydro_turbulence_cadence_spatial_review_iwr_n032/`.

## Animation panels

Open `turbulence_tracking_spatial.gif`: 81 decoded frames at 2 fps, duration
40.5 s, with no interpolation between saved events.

1. **Upper left:** all original 3D surface samples. T colors remain fixed
   along accepted segments. The faint plane marks the saved slice location.
   Gray samples are small components or invalid geometry outside retained
   groups; they are still detected samples, not gas without shocks.
2. **Upper right:** saved XY gas-density slice at z=0.515625. Colored samples
   lie within a periodic slab of ±0.5 grid cell about that plane. This is not
   an all-z projection or an exact intersection of a reconstructed mesh.
   Density uses one fixed logarithmic grayscale across the movie.
3. **Lower left:** full 3D surface-sample count of each retained segment.
   The vertical axis is logarithmic so small fragments remain visible beside
   the large network. Missing observations are not filled with zero.
4. **Lower right:** median Mach and 16th–84th percentile sample range for each
   segment, using finite positive values with valid Mach flags. These ranges
   describe variation across sampled cells, not uncertainty or area weighting.

The same T color links all four panels and the current-segment legend. Curves
reveal no future measurements. The combination banner appears only when the
child event has been observed, and then retains the latest available branch.
Axes, box, camera, density scale and Mach scale are fixed. Display limits are
chosen from the full saved sequence; that does not supply future identities
or change the progressively revealed histories.

T35 follows the dominant connected network from t=0.125 to 0.50. Its stable
color does not establish a single physical shock: this geometric group
contains about 90.1–100% of retained samples over that interval. The review
also retains short fragments and new child IDs instead of forcing them into
T35 or filling unsupported gaps.

## Branch and short-fragment examples

Three shared geometric combinations have two-panel close-ups. The same local
periodic cut, axis limits and camera are used for their parent and child views.
Coordinates are display-only minimum-image offsets about the recorded center;
original positions, row order and associations remain unchanged.

| File | Transition | Original sample counts |
| --- | --- | --- |
| `combination_h0010.png` | t=0.10625→0.11250, T16+T07→T27 | 178+309→619 |
| `combination_h0018.png` | t=0.11250→0.11875, T11+T22→T31 | 34+42→104 |
| `combination_h0019.png` | t=0.11250→0.11875, T28+T29+T19→T33 | 44+36+52→198 |

These events are accepted at both original distance gates. Each child starts a
new segment. The parent IDs are not inherited across a combination. Counts
need not add up: detected samples are redetermined on each grid state and are
not conserved material particles. The figures show geometric combinations;
they do not independently establish physical shock mergers.

`short_fragment_T45.png` uses one fixed local cut at t=0.39375, 0.40000 and
0.40625. T45 contains 62 original samples at t=0.40, with median Mach about
1.610, and has no accepted shared continuation. Gray neighboring samples
provide spatial context; they are not assigned T45. A one-observation segment
does not prove physical creation/destruction or establish why association
failed. The example is selected offline for review and does not influence
the tracking graph or the causal animation.

## Verification and reproduction

The loader verifies original comparison input, source and output hashes,
including the checked spatial partitions. It maps only the known remote
checkout prefix when resolving copied source fingerprints; GPU manifests are
not edited. All 81 causal graph prefixes are reconstructed from the saved
two-gate records and must reproduce the original dense graph exactly. Original
row-based statistics and memberships are checked before rendering.

The products retain all 144 group observations, 54 segments, 90 shared
continuation links and three shared combinations. `group_history.csv`/`.json`
and `event_accounting.csv` preserve the measurements behind the curves.
`relationships.json` preserves the displayed graph relations and availability
times; `review_windows.json` records close-up geometry and sample counts.

Twenty-one focused tests pass, including six new display checks plus the
existing segment/cadence controls. They cover periodic seam cuts, translation
invariance, input preservation, branch availability, evidence tampering and
single-fragment example selection. The GIF is decoded to check all 81 frames.
Runtime guards ensure that plotting never changes the shared local cut or
the source box, and that close-ups retain all selected sample rows. Static
combination, fragment and main-panel previews were visually inspected.

```sh
python -m unittest \
  tests.experiments.test_cadence_spatial_review \
  tests.experiments.test_periodic_segment_history \
  tests.experiments.test_tracking_cadence

python -m experiments.turbulence.animate_cadence_tracking \
  outputs/hydro_turbulence_cadence_iwr_n032_81events \
  outputs/hydro_turbulence_cadence_comparison_iwr_n032 \
  --fps 2 --output-dir outputs/cadence_spatial_review_repeat
```

This completes the saved-data spatial review. It does not integrate a tracker
into simulation execution or add periodic meshing, per-group power, energy
integration, stationary-turbulence validation or physical shock identities.

The next incremental replay milestone has now passed; see
[`PERIODIC_STREAMING.md`](PERIODIC_STREAMING.md). The same partitions, IDs,
branches and statistics are reproduced one event at a time. The subsequent
opt-in runner connection is described in [`TRACKED_RUNNER.md`](TRACKED_RUNNER.md);
local CPU integration checks are complete and GPU validation remains pending.
