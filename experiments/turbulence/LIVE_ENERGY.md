# Live periodic group power and energy

The optional `run_wind_energy_pilot` entry point connects the accepted
[power](PERIODIC_POWER.md) and [energy](PERIODIC_ENERGY.md) calculations to the
wind/turbulence simulation. Without `--measure-group-energy`, it delegates to
the original wind runner. The original runner, hydro integration, analyzer,
catalog schema and tracking rules are unchanged.

## Data flow

At an analysis time, the existing analyzer prepares the current host catalog.
The wind tracker groups it and emits its current partition and tracking delta.
Before that delta is written and discarded, the new hook:

1. Reduces periodic representative-patch area and usable dissipated power.
2. Advances the scalar segment-energy ledger with the same delta and actual time.
3. Writes `online/tracking/energy/event_NNNN.json.gz` and `history.csv`.

Metadata records the area/quality policy, integration/branch rules, source
hashes, input provenance, event count and completion status. The energy
accumulator retains previous scalar rows and seen segment IDs, never surface
geometry. It is released on close. A failed hook or aborted writer is marked
failed and cannot subsequently become complete. The hook reads no saved
catalog and requests no additional gas transfer from the GPU.

Both usable-surface and strict integrals are retained, with coverage, excluded
intervals and parent ledgers. Missing intervals are not filled. Branch children
start fresh integrals; parent energy is not inherited or duplicated. Ungrouped
samples have instantaneous power but no segment-energy integral.

## Verification

With `--verify-offline`, the retained-state solver path uses the same compiled
hydro executable and original carry. After hydro finishes, reference tracking
and energy explicitly replay offline-reference catalogs using the reference
support backend. Verification requires:

- The unchanged strict primary-output/final-state policy, driving carry and
  interval iteration-count agreement.
- Original tracking replay checks.
- Exact online/replay energy rows and consistent CSV readback.
- Fresh periodic power reduction from each side's catalogs and partitions.
- The independent scalar batch energy/coverage check and accepted-graph parent ledger checks.

The summary appears in `equivalence.json`; the detailed energy evidence is in
`energy_equivalence.json`. Complete intermediate online gas states are not
captured. These checks do not establish shock completeness, physical identity,
wind ownership, time-cadence convergence or a conserved gas-energy budget.
No new cost or scaling claim is made.

## Local results

Fifty-five focused tests passed, including live-hook no-readback checks,
failure/abort behavior, opt-in routing, source activation, periodic power,
energy integration and Phase-5 regressions.

| Check | Events | Retained group observations | Usable energy intervals | Accepted branch children |
| --- | ---: | ---: | ---: | ---: |
| Actual 16³ CPU hydro, nine-event smoke | 9 | 8 | 0 | 0 |
| Actual 16³ CPU hydro, denser schedule | 33 | 26 | 19 | 1 |
| Accepted 32³ data through the new hook, no hydro | 61 | 101 | 58 | 3 |

The dense actual-hydro smoke also has 18 strict intervals and 1,586 compared
primary fields. Final gas and driving state are exact between its two solver
paths; tracking and energy records agree exactly. Maximum observed accumulated
usable-surface energy is approximately 0.000568604. This is a wiring control,
not a resolved physical or quantitative wind model: its injection radius is
0.125 and its activation/end times are 0.05/0.10.

The first coarse smoke had no accepted continuation intervals, so it did not
validate a nonzero live energy integral. It is retained with that scope. The
denser smoke closes this gap without changing association rules or tolerances.

The 61-event check reproduces every previously accepted postprocessed energy
row exactly. Both inputs are explicitly marked as saved replay; it is not
presented as a new live 32³ simulation. The subsequent matching 32³ GPU run
has now passed and its copied products have been independently read back.

## Accepted 32³ GPU result

`outputs/wind_turbulence_live_energy_iwr_n032/` contains the completed 61-event
GPU run with 101 retained group observations. All 2,902 online/offline primary
fields match exactly. The GPU reports exact final gas/driving states, tracking
records and energy rows, with unchanged acceptance rules and tolerances.

Local readback validates the original source/product fingerprints, source
geometry and mass ledger, tracking partitions/decisions, energy metadata and
CSV records. Fresh local power/energy calculations reproduce every saved
energy row exactly. Independent batch checks pass for 58 usable-surface
intervals, 23 strict intervals and three accepted combinations. Fifteen
distance-specific relationships carry no energy. Four local tracking candidate
score records differ only by at most 3.55e-15; all decisions, identities and
statistics reproduce exactly under the existing 1e-12 replay bound.

T35 accumulates 0.91087393 measured usable-surface energy from t=0.125 to
0.375; its strict integral is 0.09634578. Usable included-time coverage is
100%, strict included-time coverage 12.5%, and integrated usable estimated-area
coverage 99.8896%. This network predates wind activation, so its energy is not
wind-only heating. T42 has only one observation and no integrated interval.

The recorded GPU final-state equality is not independently recomputed locally:
full final arrays were not copied. Local verification covers saved products,
recorded evidence and scalar/graph reproduction. It evolves no gas and makes
no additional physical or energy-budget claim.

See [the local review](../../outputs/wind_turbulence_live_energy_review_iwr_n032/README.md).

```sh
python -m experiments.turbulence.review_live_energy \
  outputs/wind_turbulence_live_energy_iwr_n032 \
  --output-dir NEW_LOCAL_REVIEW_DIRECTORY
```

Artifacts:

- `outputs/wind_turbulence_live_energy_cpu_n016/`
- `outputs/wind_turbulence_live_energy_cpu_n016_dense33/`
- `outputs/wind_turbulence_energy_hook_check_iwr_n032/`

## Run on your chosen free GPU

Commit and push the preparation first. On the chosen GPU host, preserve any
uncommitted outputs before switching/pulling. Select one GPU you have checked
is free. The following selection prompt assumes Bash, as on the GPU hosts.

```bash
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before live periodic energy validation" -- outputs/
git switch phase6/hydro-turbulence
git pull --ff-only

read -r -p "Free GPU slot: " THESIS_GPU_SLOT
export CUDA_VISIBLE_DEVICES="$THESIS_GPU_SLOT" XLA_PYTHON_CLIENT_PREALLOCATE=false
export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
nvidia-smi -i "$THESIS_GPU_SLOT"
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment &&
"$THESIS_PY" -m experiments.turbulence.run_wind_energy_pilot \
  --measure-group-energy \
  --num-cells 32 --num-analysis 61 --t-end 0.375 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --wind-start 0.25 --wind-position 0.5 0.5 0.5 \
  --wind-radius 0.0625 --wind-mass-rate 0.1 --wind-velocity 10 \
  --periodic-analysis --track-shocks --support-backend batched \
  --verify-offline --require-gpu \
  --output-dir outputs/wind_turbulence_live_energy_iwr_n032

cat outputs/wind_turbulence_live_energy_iwr_n032/equivalence.json
cat outputs/wind_turbulence_live_energy_iwr_n032/energy_equivalence.json
```

For focused tests:

```sh
python -m unittest tests.experiments.test_wind_energy_products \
  tests.experiments.test_wind_turbulence_pilot tests.experiments.test_periodic_group_energy \
  tests.experiments.test_periodic_group_power tests.experiments.test_periodic_power_review \
  tests.experiments.test_group_power tests.experiments.test_usable_surface_energy
```

Saved-data hook reproduction:

```sh
python -m experiments.turbulence.check_wind_energy_hook \
  outputs/wind_turbulence_pilot_iwr_n032 \
  --energy-dir outputs/wind_turbulence_periodic_energy_iwr_n032 \
  --output-dir NEW_HOOK_CHECK_DIRECTORY
```

## Synchronized spatial and energy animation

The matching GPU result and copied-data review now feed
`animate_live_energy`. It combines original 3D surface points, instantaneous
group power, accumulated measured dissipated energy, included-time coverage,
current-group measurements and accepted branch status. Colors preserve saved
segment IDs. No mesh reconstruction or change to detection/tracking is added.

The renderer revalidates the live run, reproduces power/energy, checks each
frame's IDs/counts/times, reveals no future measurements, and draws energy
lines only on included adjacent intervals. The current table is limited to
four largest groups; all selected points and all retained histories remain
displayed. Periodic coordinate cuts and lack of wind ownership are explicit.

```sh
python -m experiments.turbulence.animate_live_energy \
  outputs/wind_turbulence_live_energy_iwr_n032 \
  --fps 2 --output-dir NEW_ANIMATION_DIRECTORY
```

The accepted GIF contains all 61 decoded events at 2 fps (30.5 seconds), with
fixed camera, axes and scale limits. Nineteen focused checks pass. Preview
frames around source activation, the initial state, a combination and the
final event were visually inspected after a header-layout correction.
See [the GIF and panel guide](../../outputs/wind_turbulence_live_energy_animation_iwr_n032/README.md).
The existing accepted output directories and fingerprints remain unchanged.
