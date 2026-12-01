# Review of periodic adjacent matches

Start with `interval_0017.png` (t=0.400→0.425): the periodic matcher adds a
small-group continuation across the coordinate cut. It is orange because it
passes only the larger gate; it is not promoted to shared evidence.

Other views:

- `interval_0005.png`: t=0.100→0.125; both matchers leave the groups unmatched.
- `interval_0010.png`: t=0.225→0.250; a larger-gate-only network continuation.
- `interval_0020.png`: t=0.475→0.500; shared and gate-specific continuations.
- `matching_overview.png`: all 20 intervals, showing gate agreement, unmatched
  observations and ordinary versus periodic results.

Top panels show the actual two saved spatial states. Their colors are assigned
independently by group size and are not temporal identities. Bottom node layouts
are schematic, with group labels/counts and decision status. The same periodic
spatial groups are used in both matching modes, isolating temporal distance.

Green lines mean agreement at both fixed gates; orange means larger-gate-only.
Purple would indicate score ambiguity and gray an admitted-but-unselected
candidate; neither occurs in this real sequence. Red nodes remain unmatched.
No line means no admitted candidate, not a physical disappearance claim.

The overview records five shared and twelve larger-gate-only continuations,
plus nineteen unmatched child observations at the larger gate. These are
interval decisions, not persistent object identities. The changed interval and
overview were visually inspected. `review_summary.json` records source/report
hashes and aggregate counts. No hydro, mesh, motion predictor or segment IDs
are added by this display.
