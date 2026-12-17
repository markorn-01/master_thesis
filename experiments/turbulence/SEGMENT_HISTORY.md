# Conservative periodic segment histories

## Purpose and rule

The saved periodic matches can now be assembled into geometric segment IDs and
per-segment statistics. This connects the checked adjacent associations to a
reviewable history without inventing continuity where the two distance gates
disagree. It requires no new hydrodynamic run.

`build_segment_history.py` reuses `assemble_history` and the existing checked
group-statistics reduction. A child inherits its parent's T ID only when the
same one-to-one continuation was accepted at **both** frozen gates. A
combination/separation starts a new child segment and remains an explicit
relationship. A gate-specific or absent connection also starts a new segment;
its relationship is recorded separately and does not propagate an ID. There
is no bridging across missing or unaccepted intervals. T labels identify
geometric segments, not wind sources or proven physical shocks.

Each group's original sample rows contribute exactly once. Mach statistics use
finite positive values with valid Mach flags; they are sample-count statistics,
not surface-area weighted statistics. Undefined Mach summaries remain missing,
not zero. Gray small/invalid components are counted separately. No geometric
centroid, source ownership, energy estimate or delayed-motion predictor is
introduced.

## Result on the saved warmer control

Input: `hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control`,
32³ cells, 21 events over t=0–0.50, initial pressure 0.50. This warmer control
is distinct from the earlier cold run that became nonfinite; it is not a
repair of that run or an established stationary turbulence state.

| Quantity | Result |
| --- | ---: |
| Retained group observations across all events | 36 |
| Shared continuation links | 5 |
| Gate-specific links, not inherited | 12 |
| Conservative geometric segments | 31 |
| Segments with accepted continuation | 4 |
| Single-observation segments | 27 |
| Longest segment | 3 observations / 2 accepted intervals |
| Prefix histories checked against full history | 21 |

The longest segment is T11, t≈0.175–0.225. T13 and T15 each span one
accepted interval; T26 spans t≈0.475–0.500. The other segments have one
observation each. An observed duration of zero for those segments means
**no accepted temporal interval**, not a physically zero lifetime. There are
no accepted combinations/separations or score-tied candidates in this data;
controlled tests cover those policies.

These short histories are a limitation of the current grouping/matching
configuration, not a demonstration that physical shocks repeatedly die and
reappear. In particular, a large connected geometric network is not
automatically an individual shock. The gates and acceptance rules were not
enlarged or relaxed to obtain longer histories. Complete turbulent shock
tracking, periodic delayed support and turbulence per-group energy integration
remain unvalidated.

## Products and display

Tables and row-level mappings:
`outputs/hydro_turbulence_segment_history_iwr_n032_t050_warm_control/`.

- `graph.json`: original conservative graph and node IDs.
- `relationships.json`: shared/gate-specific relationships, availability times,
  parent/child segment IDs and whether the relationship propagates an ID.
- `group_history.csv` / `.json`: sample counts, valid/invalid counts, Mach
  percentiles, row/position hashes, T IDs and start reasons.
- `segment_summary.csv`: segment start/end events and accepted interval counts.
- `event_accounting.csv`: retained/unretained sample accounting.
- `segments_NNNN.npz`: one T ID per original sample, preserving negative flags.
- `verification.json`: input/source/output fingerprints and check summaries.

Visualization:
`outputs/hydro_turbulence_segment_animation_iwr_n032_t050_warm_control/`.
`periodic_segment_histories.gif` displays all 21 saved events at 2 fps
(10.5 s). The left panel shows every detected sample in the fixed periodic box;
the right panels show segment sample counts and median Mach, with the 16–84%
sample range. T colors depend only on the segment ID, not its current size
rank or future IDs. Curves reveal measurements only up to the displayed event;
single observations appear as points. No line spans an unaccepted interval.
The fixed axis ranges are chosen from the complete saved sequence for visual
comparison. Gray denotes samples outside retained groups, not undetected gas.

`segment_history_overview.png` shows the full timeline, including the explicit
ID lifetimes. It intentionally includes the whole saved sequence, unlike the
animation's progressively revealed curves. Previews are saved at events
0, 4, 10, 17 and 20. The GIF was decoded to verify all frames. Source geometry
is neither smoothed nor remeshed.

## Checks and reproduction

Thirty-six focused/legacy tests pass: seven new segment/display controls plus
event-history, continuation-segment, group-statistics and periodic-matcher
controls. They exercise seam crossing, gate-specific rejection of inheritance,
branch resets, gap handling, causal prefixes, exact sample mapping, invalid
Mach handling and stable colors. The saved-data builder additionally checks
all 21 causal prefixes, contiguous inherited histories and original-row
accounting. The renderer verifies hashes and recomputes all table statistics
and row mappings from the original catalogs before rendering.

```sh
python -m unittest \
  tests.experiments.test_periodic_segment_history \
  tests.experiments.test_event_history \
  tests.experiments.test_continuation_segments \
  tests.experiments.test_group_history_table \
  tests.experiments.test_periodic_event_tracking

python -m experiments.turbulence.build_segment_history \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  outputs/hydro_turbulence_periodic_groups_iwr_n032_t050_warm_control \
  outputs/hydro_turbulence_periodic_matches_iwr_n032_t050_warm_control \
  --output-dir outputs/periodic_segment_history_repeat

python -m experiments.turbulence.animate_segment_history \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  outputs/hydro_turbulence_periodic_groups_iwr_n032_t050_warm_control \
  outputs/periodic_segment_history_repeat \
  --fps 2 --output-dir outputs/periodic_segment_animation_repeat
```

The assembly is currently an offline consumer of saved associations. It does
not connect the old nonperiodic delayed-support or streaming tracker to the
turbulence runner, nor change the hydrodynamic solver or shock-finder physics.

The subsequent cadence experiment is complete; see
[`TRACKING_CADENCE.md`](TRACKING_CADENCE.md). One 81-event GPU sequence and its
every-fourth-event subset give 16 versus four connections between the same
endpoint groups. The longest dense segment spans t=0.125–0.50 and follows the
dominant connected network; it is not established physical shock identity.
This separate new result does not replace the original 21-event evidence above.
