# Periodic adjacent-event matching

## Bounded change

The existing adjacent-event matcher and maximum-five extension now accept an
explicit `periodic_box`. Candidate neighbor searches use periodic cKDTree
geometry; distance costs use signed minimum-image displacements before taking
their magnitude. For example, x=0.98 to x=0.02 in a unit box is a displacement
of +0.04, not -0.96. Normals and physical samples are not modified. The new
helper computes a geometric displacement, not a velocity estimate or an enabled
future-motion predictor.

The default remains Euclidean. No candidate threshold, event objective,
partner limit or ambiguity rule was tuned:

- Both sides of a candidate must meet the existing 50% coverage requirement.
- Signed normals use the existing 60° limit.
- A combination/separation requires the existing 10% exclusive contribution.
- Distance penalty weight is 0.25, maximum arity is five and score-tie tolerance
  is 1e-8. Near-optimal competing identities remain unresolved.
- Gates remain 1.5/64 and 2.5/64 in domain units: 0.0234375 and 0.0390625.
  On the current 32³ grid these are **0.75 and 1.25 local cells**, not 1.5 and
  2.5 local cells. They were not enlarged to obtain more matches.

The ordinary-distance comparison uses exactly the SAME periodic spatial
partitions as the periodic matcher. Otherwise changes in grouping would be
confounded with changes in temporal geometry. No persistent segment IDs,
motion extrapolation or delayed fragment support are enabled here. The old
delayed-support function explicitly rejects periodic current/future results
until its motion/search geometry has been ported.

## Controlled and saved-data checks

Fifty-two focused and legacy tests pass. Controls include a known plane crossing
a periodic edge, correct signed displacements, opposite-normal rejection,
equal competing parents remaining ambiguous, combination and separation across
the cut, the five-parent limit, independent row orders, input preservation and
the unchanged Euclidean/streaming/history behavior. These are geometry and
decision controls, not new physical shock simulations.

The saved warmer GPU sequence has 21 events and 20 adjacent intervals. Matching
is evaluated at both fixed gates. Five common box translations preserve
candidates, support fractions, scores and accepted/ambiguous/unmatched decisions
on the three review intervals and on the additional gate where ordinary versus
periodic matching changes the decision. All **35 translation checks** pass.
All **seven independent all-pairs support checks** reproduce the same covered
rows and nearest distances (observed distance difference is zero).

The translation score comparison allows 1e-12 roundoff, and the independent
distance comparison allows 1e-14. These are validation comparisons of the same
geometric calculation, not changes to matcher acceptance or its 1e-8 tie rule.

## Results and limitations

| Temporal geometry | Smaller-gate accepted events | Larger-gate accepted events | Accepted at both gates |
| --- | ---: | ---: | ---: |
| Ordinary distances on periodic groups | 5 | 16 | 5 |
| Periodic distances on periodic groups | 5 | 17 | 5 |

All accepted events in this sequence are continuations; no combination or
separation is admitted. Of the 17 periodic larger-gate events, five agree with
the smaller gate and twelve are larger-gate-only. They are **interval decisions,
not 17 persistent objects**. The larger-gate run has 19 unmatched child-group
observations, including initial appearances. No score-tied or qualified-but-
rejected candidates occur in this real sequence; the controlled tests exercise
those ambiguity/conflict rules separately. Lack of a score tie is not proof
of physical ancestry.

At t=0.400→0.425, periodic geometry adds a larger-gate continuation from local
group 11 (62 samples) to group 19 (76 samples). Coverage is about 53.2% and
56.6%, respectively. Ordinary distances miss that candidate. It remains
gate-specific, so it is not promoted to shared evidence or physical identity.
The added decision receives its own translation and all-pairs support checks.

The early t=0.100→0.125 interval has no admitted matches at either gate.
Unmatched observations are retained rather than assigned a forced identity.
This establishes a working periodic adjacent-matching mechanism, **not complete
tracking of the turbulent shock network**. Unmatched/gate-sensitive relations
can reflect motion, changing detected geometry, grouping changes or insufficient
support; this check does not identify a unique cause or validate disappearances.
The large connected networks found by spatial grouping are not automatically
individual physical shocks.

## Review figures and reproduction

Evidence: `outputs/hydro_turbulence_periodic_matches_iwr_n032_t050_warm_control/`.
Figures: `outputs/hydro_turbulence_matching_review_iwr_n032_t050_warm_control/`.
There are four interval views: t=0.100→0.125, 0.225→0.250, 0.400→0.425 and
0.475→0.500. Top panels show the two saved spatial states; bottom diagrams
compare ordinary/periodic temporal distances. Node positions are schematic.
Top colors rank groups independently within each state, not persistent identity.

- Green line: accepted at both distance gates.
- Orange dashed line: accepted at the larger gate only.
- Purple dashed line: score-tied candidate, not accepted (none in this sequence).
- Gray dotted line: admitted candidate not selected (none in this sequence).
- Red node: unmatched. An absent line means no admitted candidate, not a proven
  physical disappearance.

`matching_overview.png` summarizes accepted events, gate sensitivity and gaps
over the entire saved sequence. No GPU or new simulation is needed:

```sh
python -m experiments.turbulence.match_periodic \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  outputs/hydro_turbulence_periodic_groups_iwr_n032_t050_warm_control \
  --output-dir outputs/periodic_matches_repeat

python -m experiments.turbulence.review_matches \
  outputs/hydro_turbulence_evolution_iwr_compgpu1_n032_t050_warm_control \
  outputs/hydro_turbulence_periodic_groups_iwr_n032_t050_warm_control \
  outputs/periodic_matches_repeat --output-dir outputs/periodic_match_review_repeat
```

Periodic adjacent results are now consumed by a conservative saved-data segment
assembly and persistent-color review; see [`SEGMENT_HISTORY.md`](SEGMENT_HISTORY.md).
Only the five continuations shared by both gates inherit IDs. The twelve
gate-specific links remain separate, producing 31 geometric segments from
36 observations. The old streaming, delayed-support, mesh and energy stages
are still not connected to these periodic associations.
