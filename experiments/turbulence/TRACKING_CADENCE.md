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

The actual 81-event GPU experiment is still pending. No improvement conclusion
has been obtained for that experiment. The frozen specification and preparation
checks are in `outputs/hydro_tracking_cadence_preparation/`.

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
