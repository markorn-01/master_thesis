# One wind source in driven hydrodynamic turbulence

## Bounded objective and status

Develop turbulence, activate one stationary source, and keep the driving
running while recording periodic shock diagnostics and geometric histories.
This follows the spin-up/activation pattern in the pinned upstream example
`examples/gallery/stellar_wind/turbulent_stellar_wind.py`, but uses the thesis
finite-volume hydrodynamic solver and existing EI injection. It is not a full
upstream solver upgrade or the magnetized finite-difference example.

The GPU pilot, copied-data review and animation are complete. Preparation evidence
is in `outputs/wind_turbulence_preparation/`. Fifty-three focused tests pass,
including eight new source/geometry/activation controls and existing
source-free, matching, source-activation and bubble regressions. The final
16³ CPU smoke has nine events over t=0–0.10, activation at t≈0.03 (between
output events), and radius 0.125. All 458 saved primary fields, final gas and
driving carry, and all nine batched/reference tracking records match exactly.
The smoke includes nine nonempty group observations; it does not establish
long-lived group continuity. The recorded mass error against prescribed
injection is 2.1142e-6 relative to initial box mass, below the existing 1e-5
flow-health threshold. No tolerance or matching rule was relaxed.

## Completed GPU pilot

The compgpu7 run is in `outputs/wind_turbulence_pilot_iwr_n032/`. Its copied
review is in `outputs/wind_turbulence_review_iwr_n032/` and its animation is in
`outputs/wind_turbulence_animation_iwr_n032/`. Local readback finds all 2,902
primary fields exactly equal. The source geometry, activation ledger,
discrete mass budget, histogram accounting, partitions, decisions, group IDs
and statistics reproduce. Local candidate-score roundoff is at most
3.553e-15, below the unchanged 1e-12 reproduction precision; 57 of 61 local
event records are otherwise completely exact. GPU verification recorded all
61 tracking records exact, exact final gas/driving states, and matching
per-interval step counts. Full gas arrays were not retained for local rechecking.

Maximum mass error including injection is 1.1921e-7 relative to initial box
mass. Expected and measured final masses are 1.0029841552 and 1.0029841661.
All endpoint positions are known. At activation, 13 detections inside the
source sphere are excluded and two selected upstream endpoints are flagged.
The downstream-overlap count peaks at 34 at t≈0.2625 and is zero by t=0.3125;
these remain quality flags, not proof of clean shock-state sampling. No wind
power or accumulated dissipated-energy measurement is claimed.

There are 101 group observations across 43 segments, 29 with one observation.
T35 persists from t=0.125 to 0.375, so it already exists before the wind starts.
At the final event it contains 5,117 of the 5,222 selected samples; another
retained group has 28 samples and 77 samples are outside retained groups.
T35 is a connected geometric network, not an independently identified wind
bubble. The density/pressure views provide flow context without assigning
wind ownership to those detections.

The animation contains all 61 events at 2 fps (30.5 s). The overview and initial,
last-OFF, activation, first-post-activation and final previews were visually
inspected. Sixteen focused postprocessing/integration tests pass, including
four new readback/activation controls. This bounded combined pilot is complete;
stationarity, shock completeness, physical identities, wind/background causal
separation, high-resolution convergence and periodic power/energy remain
outside its validation scope.

### Completed near-source membership review

The next saved-data check is complete in
`outputs/wind_turbulence_neighborhood_review_iwr_n032/`, using
`review_wind_neighborhood.py`. At t=0.375, a 0.20-distance ball contains 22
selected detections: six in T35 and 16 in three unretained components of sizes
11, four and one, below the existing 20-sample threshold. A larger 0.25 ball
contains 146 samples, 130 in T35 and the same 16 unretained samples.

A seven-edge path in the saved final graph connects a T35 sample at r≈0.186
to another at r≈0.360. Every edge satisfies the existing distance and signed
normal conditions. This explains the extended geometric connectivity, not
causal wind ownership. Diagnostic balls are not inferred bubble boundaries;
the result does not justify assigning all nearby detections to the wind or
changing thresholds to force a separate object. The inspected figure, table
and path certificate are reproducible without a GPU or a new simulation.

## Prepared GPU setup

- 32³ cells; periodic hydrodynamics; no magnetic fields or cooling.
- Initial density 1, pressure 0.50, gamma 5/3, CFL 0.4.
- Driving velocity 2, seed 42, continuing throughout the run.
- 61 events over t=0–0.375, nominal interval 0.00625.
- One source at (0.5, 0.5, 0.5), enabled at t=0.25.
- Injection radius 0.0625 (two cells), mass parameter 0.1 and terminal velocity
  10 in dimensionless code units. This is a deliberately bounded integration
  experiment, not a physically calibrated stellar model.
- Batched online tracking, checked by reference saved-catalog replay.

At this resolution, the existing radius-minus-half-cell injection mask
contains eight cells. Analytic-volume EI normalization therefore gives a
discrete mass rate of 0.02387324 and a prescribed mechanical-power coefficient
of 1.19366207. These differ from the nominal mass parameter and nominal
luminosity. The mechanical coefficient is evaluated before the existing
state-dependent pressure conversion; it is not measured net gas-energy input.
A later resolution comparison must account for the discrete source budget.

The wind phase lasts 0.125 time units. The spin-up lasts one nominal driving
time in this setup; developed motion does not imply statistical stationarity.
There is no required bubble radius, shock count or group count for acceptance.

## What changed

`run_wind_pilot.py` is an explicit new runner; the existing source-free runners
and their restrictions remain. `WindHydroAdvance` uses the existing integration
core and scheduled EI source. It creates the initial loop carry once and
passes that complete carry between analysis intervals, including across wind
activation. It never restarts from gas alone or reseeds the turbulent driver.
The existing source-aware timestep and activation limiter determine injection
timing, including when activation falls between diagnostic events.

The analysis-only configuration disables injection while evaluating the
physical gas with the unchanged periodic halo analyzer. No injection is run
on the enlarged halo. Source filtering and overlap flags use the original
physical coordinates and actual exported sampling endpoints on the host.
Activation times and source positions are stored in solver precision so the
host geometry flags use the same gate as the numerical source.

Wind catalogs use a distinct schema 5:

- Before activation, retain all detected surface samples, including those
  inside the future source location; source-overlap flags are false.
- At and after activation, select refined surface positions outside the
  nominal injection sphere. At the activation instant, the source is enabled
  but its integrated input is still zero.
- Retain upstream and downstream endpoint-overlap flags, using minimum-image
  periodic distances. A surface outside injection can still sample inside it.
- Record source position, start time, active flag, radius, distances, canonical
  coordinates and unwrapped local query images. Unknown endpoint geometry
  remains distinct from a known endpoint outside the source.

The wind-aware tracker validates this metadata and preserves the overlap
statistics. Proximity, signed-normal grouping, association gates and segment
assignment are unchanged. This introduces no shock ownership by the source,
forward/reverse radial identity, new clustering, per-group power or energy.
The original source-free tracker still rejects wind catalogs.

Three small extension hooks connect the new adapters to the existing catalog
writer, catalog validator dispatch and tracking product writer/replay. Existing
source-free and bubble behavior is covered by the focused regression checks.

## Verification

Periodic total mass is no longer constant: the health check compares measured
mass with initial mass plus the discrete injection rate times active duration.
`source_history.csv` records the enabled state, active duration, expected mass
and prescribed accumulated mechanical input. That last column is a source
prescription, not accumulated measured dissipated energy or total gas energy.

With `--verify-offline`, online and retained-state paths reuse the same hydro
executable. The existing strict product/final-state policy, full driving-carry
comparison, interval step counts and reference tracking replay must pass. No
complete intermediate online gas states are captured. These are execution and
data-handling checks, not independent validation of physical shock identities
or causal separation of wind-generated shocks from background turbulent shocks.

The existing source-free visualizers intentionally reject wind runs. The new
`review_wind_pilot` and `animate_wind_pilot` explicitly validate schema 5; no
source-free restriction is removed and raw output is not relabeled.

```sh
python -m experiments.turbulence.review_wind_pilot \
  outputs/wind_turbulence_pilot_iwr_n032 --output-dir NEW_REVIEW_DIRECTORY
python -m experiments.turbulence.animate_wind_pilot \
  outputs/wind_turbulence_pilot_iwr_n032 --fps 2 --output-dir NEW_ANIMATION_DIRECTORY
```

## Run on a selected free GPU

Commit and push this preparation, then on the GPU host:

```sh
cd ~/master_thesis
git stash push -u -m "Preserve GPU outputs before wind turbulence pilot" -- outputs/
git switch phase6/hydro-turbulence
git pull --ff-only

export THESIS_PY="$HOME/.venvs/master-thesis-py312/bin/python"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Set CUDA_VISIBLE_DEVICES to the free GPU index you selected.
"$THESIS_PY" -m experiments.wind_bubble.check_gpu_environment &&
"$THESIS_PY" -m experiments.turbulence.run_wind_pilot \
  --num-cells 32 --num-analysis 61 --t-end 0.375 \
  --pressure 0.50 --cfl 0.4 --seed 42 --driving-velocity 2 \
  --wind-start 0.25 --wind-position 0.5 0.5 0.5 \
  --wind-radius 0.0625 --wind-mass-rate 0.1 --wind-velocity 10 \
  --periodic-analysis --track-shocks --support-backend batched \
  --verify-offline --require-gpu \
  --output-dir outputs/wind_turbulence_pilot_iwr_n032

cat outputs/wind_turbulence_pilot_iwr_n032/equivalence.json
cat outputs/wind_turbulence_pilot_iwr_n032/checks.json
```

Keep failed output and reports; use a new directory on a justified retry. Do
not weaken tolerances or modify parameters silently to obtain a pass.

Finish this combined pilot when GPU checks, copied source/product/geometry
readback and an inspected animation all pass. Further sources, longer runs,
smooth periodic meshes and power/energy integration are separate tasks.

## Follow-up: instantaneous group power

The accepted saved pilot now has a separate periodic per-group power reduction.
It joins projected-patch runs across the coordinate seam, retains source and
flux-quality exclusions, and reports estimated-area coverage. All 61 events
pass exact online/offline reduction checks; the original simulation and
tracking remain unchanged. This is postprocessing, with no energy integration
or wind-owned heating claim. See [PERIODIC_POWER.md](PERIODIC_POWER.md) and the
[inspected result](../../outputs/wind_turbulence_periodic_power_iwr_n032/README.md).

The subsequent [periodic energy review](PERIODIC_ENERGY.md) integrates these
measurements along accepted adjacent continuations, with explicit gap,
combination and separation rules. Exact online/offline accumulation and an
independent scalar batch check pass for the 61-event pilot. This remains a
saved-data analysis; no live runner hook, source ownership or gas-energy-budget
claim is added. See the [energy result](../../outputs/wind_turbulence_periodic_energy_iwr_n032/README.md).

## Optional live power and energy

The separate `run_wind_energy_pilot --measure-group-energy` entry point now
connects those same measurements to the current in-memory catalog and emitted
tracking delta. The original runner is unchanged. Local 16³ hydro checks,
including nonzero energy intervals and a combination, and exact 61-event
saved-energy hook reproduction pass. Matching 32³ GPU validation and copied
product/source readback now also pass for 61 events and 101 group observations.
See [LIVE_ENERGY.md](LIVE_ENERGY.md) for the controls and run command.
