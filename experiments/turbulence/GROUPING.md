# Periodic spatial grouping of saved shock samples

## Change

The existing signed-normal proximity graph now has an explicit
`periodic_box=(Lx,Ly,Lz)` option. It uses minimum-image neighbor distances through
SciPy's documented [cKDTree boxsize topology](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html).
Only the tree's coordinate images are wrapped. Physical arrays are not changed,
and no ghost copies are added to the sample population. Omitting the option
retains the established Euclidean graph used by the wind-bubble workflows.

The frozen spatial criteria are unchanged:

- An edge connects samples no more than 1.5 grid cells apart.
- Their signed normal dot product must be at least cos(60°); opposing normals
  do not become equivalent.
- Connected components are retained in raw output. Components with fewer than
  20 samples remain gray in the display partition. Invalid geometry remains
  separately flagged. No Mach or source-ownership filter is introduced.

The size threshold is applied after constructing the periodic components.
Consequently, two small pieces on opposite sides of the coordinate cut can
together become a retained group. Samples are not discarded or duplicated.

## Bounded validation

`group_periodic.py` analyzes all 21 saved warmer-control GPU events offline.
Each event is translated by five box-fraction vectors spanning faces/corners.
All 105 checks preserve the edge set, raw component membership and retained
membership exactly, allowing arbitrary label numbering. At t=0.10, 0.25 and
0.50, an independent blocked all-pairs minimum-image calculation exactly
reproduces the periodic tree's accepted edges. Row permutation preserves raw
membership at those events. Every ordinary-distance edge is preserved, and
every extra edge crosses a periodic cut.

Twenty-seven focused/legacy tests pass, including face/corner joins, a
rectangular box, opposite-normal rejection, minimum-size accounting after a
seam join, invalid-normal exclusions, unchanged interior/default behavior and
the existing nonperiodic streaming/history tests. This is geometric validation
on controlled inputs and the saved samples; it is not physical object truth.

## Results on the warmer 32³ GPU sequence

| Time | Ordinary raw components | Periodic raw components | Ordinary displayed groups | Periodic displayed groups | Periodic retained samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 16 | 14 | 5 | 5 | 428 / 488 |
| 0.25 | 28 | 19 | 1 | 1 | 6251 / 6272 |
| 0.50 | 52 | 33 | 10 | 4 | 3706 / 3790 |

Equal displayed group counts do not imply equal partitions: at t=0.10 and
0.25, periodic neighbors still reconnect raw pieces and change membership.
At t=0.50, the four retained sizes are 3617, 35, 29 and 25; 84 samples remain
in small raw components. There is no invalid grouping geometry in those three
events. Numerical Mach validity is separate and does not determine membership.

At peak activity, most samples form one connected geometric network. A chain
of locally acceptable links can connect several sheets; normal agreement is
tested per link, not between every pair of points in the full group. A group
therefore does not automatically equal one physical shock or one wind bubble.
This boundary correction does not establish physical surface separation.

## Review animation

`animate_groups.py` draws the saved periodic partitions beside the saved density
slice. All 21 events are decoded at 2 fps, without display subsampling. Colors
are assigned by component-size rank independently in each frame; they are
explicitly not temporal identities. Gray samples remain in the raw output.
The right overlay uses the same ±0.5-cell periodic slab as the spatial Mach
movie. Three comparison PNGs show identical detected geometry with ordinary
and periodic neighbor distances, at t=0.10, 0.25 and 0.50.

Evidence:

- `outputs/hydro_turbulence_periodic_groups_iwr_n032_t050_warm_control/`:
  native/periodic partitions, group counts and validation/provenance report.
- `outputs/hydro_turbulence_group_animation_iwr_n032_t050_warm_control/`:
  group-colored GIF, previews, ordinary/periodic comparison PNGs and render checks.

Reproduce without a simulation or GPU, using fresh directories:

```sh
python -m experiments.turbulence.group_periodic \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  --output-dir outputs/periodic_groups_repeat

python -m experiments.turbulence.animate_groups \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  outputs/periodic_groups_repeat \
  --fps 2 --output-dir outputs/periodic_group_animation_repeat
```

No hydrodynamics, shock finding, sample properties, event times or smoothing
were changed. Periodic spatial grouping is available explicitly. The adjacent
temporal extension is described separately below; persistent IDs, delayed
support, mesh reconstruction and per-group energy remain unported.

Periodic adjacent-event matching is now available as a separate opt-in check;
see [`MATCHING.md`](MATCHING.md). It does not yet enable persistent IDs or the
full periodic streaming/delayed-support pipeline.
