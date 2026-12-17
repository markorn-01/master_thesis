# One-trajectory tracking cadence comparison

## Question and bounded experiment

The accepted 21-event warmer control gives five shared continuation links and
twelve larger-gate-only links. This establishes gate sensitivity, but does not
identify why most histories are short. One hypothesis is that surfaces move
too far between the saved observations. This experiment tests cadence before
adding tracking models or changing spatial resolution.

Generate **one** new 32³ periodic hydrodynamic sequence with 81 analysis events
over t=0–0.50: interval 0.00625. Keep initial pressure 0.50, CFL 0.4, seed 42,
driving velocity parameter 2 and the existing imported driver. MHD and winds
remain disabled. The second tracking input is selected from every fourth
event of this same sequence, giving 21 events at interval 0.025. There is no
second coarse-schedule simulation. Online/offline verification still replays
the SAME dense schedule for correctness; it is not the coarse tracking arm.

Changing analysis-event boundaries can change hydrodynamic timesteps and the
stochastic driving trajectory. Therefore the old 21-event GPU realization is
not treated as the coarse arm. Only the new run's own saved states are used
for both cadences. Its dense and decimated inputs have identical physical
samples and spatial memberships at every shared time by construction.

The frozen spatial grouping remains 1.5 local cells, 60° signed-normal angle
and at least 20 samples. The two temporal gates remain 1.5/64 and 2.5/64 in
domain units (0.75 and 1.25 local cells at 32³). Coverage, exclusivity, score
ties and maximum-five partner rules remain unchanged. IDs inherit only through
continuations selected at both gates; branches and unresolved intervals start
new segments. Periodic delayed support is not enabled.

## What is compared

`compare_tracking_cadence.py` groups the dense sequence once and reuses these
partitions for both cadences. It matches every adjacent dense pair and every
fourth pair separately, then assembles conservative segment histories.

The primary comparison is at **identical endpoints**, e.g. t=0.10→0.125:

- Dense: can a shared continuation ID be followed through all four short
  intervals between those observations?
- Coarse: is a shared direct continuation accepted between those same groups?
- Record the exact endpoint group pairs found by both, only the dense chain,
  or only the coarse direct match. Report changes in partner assignments as
  well as counts. No chain spans a missing/unaccepted interval or branch.

These common-endpoint pairs use the same child-group denominator. Additional
summaries include accepted segment durations, inherited-child fractions,
gate-specific decisions, branches and score-tied candidates. The latter
counts have different observation/interval denominators at different cadences
and must not be interpreted as matched physical shock populations. Comparing
raw segment counts alone would be misleading.

More dense endpoint connections supports a sampling-cadence contribution
under the fixed method; it does not establish physical identity or explain
every gap. Little improvement means that denser output alone is insufficient
for this realization. Fewer connections can expose intermediate interruptions
hidden by decimation; this outcome is retained, not counted as an automatic
algorithm failure. Known-motion controls check the direction of these effects.

## Local preparation and status

32 focused/legacy tests pass, including eight new cadence tests. Controls cover
a plane crossing the periodic seam, slow-motion agreement, an opposite-normal
intermediate state, a missing intermediate detection, empty catalogs, endpoint
label checks and uniform time selection. No thresholds or physics are changed.

The existing simulation runner passes preflight for 81 events. The full
saved-data comparator was smoke-tested on the old 21-event GPU run using
every fourth event (six events). That smoke test compares 0.025 against 0.10,
**not** the proposed 0.00625 against 0.025 experiment, and establishes pipeline
operation only. Its temporary products are under ignored
`.codex-build/tracking_cadence_preflight_n032_final/`.

The 81-event GPU experiment and local copy review have now completed, as
reported below. The frozen specification and historical preparation checks
remain in `outputs/hydro_tracking_cadence_preparation/`; their pending flags
describe the preparation stage, not the current result.

## GPU result and local copy review

Data: `outputs/hydro_turbulence_cadence_iwr_n032_81events/`.
Comparison: `outputs/hydro_turbulence_cadence_comparison_iwr_n032/`.
The run used JAX 0.6.2, Python 3.12.16 and recorded revision
`51214ee656169ad9f0885166e87d6e8c1c1b0422` on the GPU backend.

All 3,680 saved online/offline fields pass the unchanged strict comparison;
local copied-product readback finds every one exact. The recorded GPU
verification reports exact final complete gas arrays and exact driving carry.
Complete final and intermediate gas arrays are not retained for an independent
local full-state comparison; the local review does not claim that check.

| Measurement | All 81 events | Every fourth event (21) |
| --- | ---: | ---: |
| Event interval | 0.00625 | 0.025 |
| Connections between common endpoint groups | 16 | 4 |
| Common child-group observations connected | 16/36 (44.4%) | 4/36 (11.1%) |
| Longest uninterrupted accepted segment duration | 0.375 | 0.050 |
| Total group observations (different denominators) | 144 | 36 |
| Inherited child observations (different denominators) | 90 | 4 |
| Single-observation segments | 35 | 29 |
| Shared geometric branch events | 3 | 0 |

All four coarse endpoint pairs are also connected by dense uninterrupted
chains. Dense sampling adds twelve endpoint pairs; there are no coarse-only
pairs. No gate, normal, coverage, grouping or identity-inheritance threshold
was changed. This supports a substantial cadence limitation under this fixed
geometric method and realization. It does not show that an individual shock's
physical identity is now correct, or that denser output solves every gap.

The longest dense segment is T35, t=0.125–0.50: 61 observations joined by
60 shared adjacent continuations. It contains 2,167–6,274 samples and accounts
for about 90.1–100% of retained samples at each of those times. It therefore
follows the dominant connected geometric network, which must not be called
one independently validated physical shock. Smaller fragments remain difficult:
35 of 54 dense segments have one observation, and the median duration among
continued dense segments is only one short interval (about 0.00625).

The three shared branches are geometric combinations at child events 18 and
19 (t≈0.1125 and 0.11875). They stay explicit and start new child IDs. They do
not establish physical shock mergers. No score-tied candidates occur in this
saved realization. The absence of ties is not independent ancestry evidence.

`local_review.json` records 468 input/source/product fingerprint checks,
validation of all 81 periodic partitions, local recomputation of 200 gate
results, exact segment graphs/summaries and reproduction of all 20 endpoint
table rows. All accepted/ambiguous/unmatched decisions and coverage fractions
reproduce. Of the 200 complete matcher records, 192 are fully exact; eight
have only floating-point score/exclusion-gap differences, at most about
3.56e-15. The existing reproduction comparison allows 1e-12; matcher acceptance
and its 1e-8 score-tie rule are unchanged. The review maps only the recorded
remote checkout prefix to the local checkout when checking source files; it
does not edit the GPU manifests. The copied comparison figure was inspected.

The top panel of `cadence_comparison.png` compares connections at identical
endpoint times. Its lines connect count summaries, not physical shock
trajectories. The middle and bottom panels show segment ID versus time for
the two cadences. Horizontal runs indicate accepted continuation; isolated
points have no accepted interval. Segment numbers are assigned independently
between the two panels and should not be paired by their numerical values.

Conclusion for the next implementation: retain the 0.00625 cadence for the
next tracking review of this 32³ setup, while keeping short/unresolved
histories explicit. The bounded cadence experiment is complete; it does not
justify silently promoting gate-specific matches or claiming complete
turbulent shock tracking. No additional hydro run is needed to review these
histories and branches.

The synchronized spatial review of the dense graph is now available; see
[`SPATIAL_TRACKING.md`](SPATIAL_TRACKING.md). It pairs persistent-color 3D
samples, the saved density slice, sample counts and Mach histories across all
81 events, with three combination close-ups and one unresolved-fragment view.
It consumes the existing decisions without rerunning or modifying matching.

## Commands

Commit and push preparation, then use a working free GPU and the known Python
3.12 environment. Set `CUDA_VISIBLE_DEVICES` to the chosen free physical slot
before checking the environment. The example uses slot 1 only if it is free:

```sh
cd ~/master_thesis
git pull --ff-only
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
nvidia-smi -i 1
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment
```

If the pull reports conflicting untracked outputs, preserve the named output
directories with a targeted `git stash push -u -- outputs/NAME` before pulling.
Do not delete results or restore the stash over newly tracked copies blindly.

```sh
"$THESIS_PY" -m unittest \
  tests.experiments.test_tracking_cadence \
  tests.experiments.test_periodic_segment_history \
  tests.experiments.test_periodic_event_tracking \
  tests.experiments.test_event_history

"$THESIS_PY" -m experiments.turbulence.run_separated_pilot \
  --num-cells 32 --num-analysis 81 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --periodic-analysis --verify-offline --require-gpu \
  --output-dir outputs/hydro_turbulence_cadence_iwr_n032_81events

cat outputs/hydro_turbulence_cadence_iwr_n032_81events/equivalence.json
```

Use a fresh output directory; the runner refuses to overwrite an existing one.
The run saves compact catalogs/slices/histories, plus online/offline verification
results. The verification temporarily retains dense gas snapshots in host
memory (53,084,160 bytes for the 81 physical float32 gas arrays alone); this is
not a GPU peak-memory prediction or the online storage requirement.

After the run passes, the comparison can be done on the GPU host or locally
after copying the run. Postprocessing needs no GPU:

```sh
"$THESIS_PY" -m experiments.turbulence.compare_tracking_cadence \
  outputs/hydro_turbulence_cadence_iwr_n032_81events \
  --coarse-stride 4 \
  --output-dir outputs/hydro_turbulence_cadence_comparison_iwr_n032
```

Outputs are checked spatial partitions in `groups/`, complete dense/coarse
matcher results and segment graphs in `dense.json` and `coarse.json`, exact
common-endpoint pair tables in `common_endpoints.json`/`.csv`, a three-panel
`cadence_comparison.png`, and `comparison.json` with settings and fingerprints.
The figure compares shared-endpoint connections and accepted segment spans.
It does not compare the two sets of segment numbers as equivalent identities.

This experiment does not establish stationary turbulence, physical shock
completeness, physical ancestry, high-resolution convergence or a runtime
benchmark. It also does not repair the earlier cold-pressure instability.
