# Accumulated measured dissipated energy on periodic segments

This completes the saved-data energy step after
[periodic instantaneous power](PERIODIC_POWER.md). It uses the original
pilot catalogs, partitions, actual times and accepted tracking graph. No new
simulation, clustering, tracking decision or live output hook is introduced.

## Calculation and interpretation

For an accepted adjacent continuation from event A to event B, the added
measured energy is `(power_A + power_B) / 2 * (time_B - time_A)`.
Only relationships accepted at both distance gates (`shared`) carry energy.
The main integral uses available usable-surface power at both endpoints. It
does not rescale that power to compensate for excluded surface patches.
The accompanying strict integral requires both endpoints to be fully usable.
These are the existing Phase-5 rules, applied to the periodic power reducer.

- **First observation:** initialize an integral to zero if its measurement
  exists. No time interval has been measured yet. This does not mean the
  physical shock dissipated no energy before detection.
- **Missing measurement:** exclude intervals on either side of the missing
  endpoint. Preserve earlier accumulated values; do not connect across the gap
  or treat missing power as zero. A valid measured zero power remains usable.
- **Combination or separation:** initialize fresh child segment ledgers.
  Record parent segment IDs and parent totals separately. No parent energy is
  inherited, divided or copied into children. Do not interpolate a branch interval.
- **Unaccepted association:** no energy carry. A group without an inherited
  segment starts a new ledger, even if a distance-specific link was proposed.
- **Ungrouped samples:** keep instantaneous power but give them no temporal
  energy integral. They have no accepted segment correspondence.

The scalar accumulator retains only previous-event measurements and seen
segment IDs. It rejects conflicting accepted edges, nonadjacent events,
reused terminated IDs, and inherited IDs without an accepted continuation.
It never retains surface geometry. It is not connected to the live runner
in this step; the existing simulation and Phase-5 code remain unchanged.

Time coverage is included interval duration divided by the observed duration
of that segment. It is undefined at a first observation. Area coverage is the
time-integrated usable estimated area divided by the time-integrated estimated
group area over included intervals. Neither percentage measures how much of
the physical shock or its lifetime is known. Usable patches can change between
events, so this is an Eulerian measured-subset integral, not material-patch
tracking or a guaranteed lower bound on true dissipation.

## Validation and accepted result

The review first revalidates the accepted wind pilot and reproduces every
saved instantaneous power row exactly from original catalogs/partitions. It
then compares online-catalog and offline-catalog accumulation exactly, using
their corresponding saved tracking deltas. The existing independent Phase-5
batch checker recomputes energy and coverage from saved scalar rows, without
calling the new accumulator. Additional checks tie segment carry and parent
ledgers to the accepted graph. The batch arithmetic retains its existing
`rtol=1e-6`, `atol=1e-8`; no physical or acceptance tolerance changes.

Forty-two focused tests passed: eleven new periodic energy controls, eleven
periodic power/review controls, and twenty Phase-5 power/energy regressions.
They cover exact constant/linear-power integrals on irregular times, periodic
seam translations, changing usable area without rescaling, missing intervals,
valid zero power, unavailable cyclic geometry, branches, untracked samples,
ID/schedule rejection, parent ledgers, and plot links that never bridge gaps.

For the saved 61-event pilot:

- All 101 retained group observations reproduce their accepted power rows.
- Online/offline energy rows match exactly; independent batch checks pass.
- The 43 segment ledgers include 14 with measured continuation intervals and
  29 with only one observation. There are 58 usable-surface and 23 strict intervals.
- Three accepted combinations start fresh ledgers correctly. Fifteen
  distance-specific relationships carry no energy. Separation behavior is
  covered by the known controls, not observed in this pilot's accepted graph.

T35 runs from t=0.125 to 0.375. Its accumulated measured dissipated energy is
0.91087393, using all 40 continuation intervals over 0.25 time units. Usable
estimated-area coverage over these intervals is 99.8896%. Its strict integral
is 0.09634578, covering only five intervals and about 12.5% of its observed
duration. The difference reflects the stricter endpoint-quality rule; it is
not a difference between two simulations or evidence of physical energy loss.

T42 appears only at the final event. Its ledger is initialized to zero, with
no integrated interval and undefined duration coverage. T35 predates wind
activation, so its energy cannot be interpreted as wind-only heating.

See [the inspected figure and ledgers](../../outputs/wind_turbulence_periodic_energy_iwr_n032/README.md).

```sh
python -m experiments.turbulence.review_periodic_energy \
  outputs/wind_turbulence_pilot_iwr_n032 \
  --power-dir outputs/wind_turbulence_periodic_power_iwr_n032 \
  --output-dir NEW_ENERGY_DIRECTORY
python -m unittest tests.experiments.test_periodic_group_energy \
  tests.experiments.test_periodic_group_power tests.experiments.test_periodic_power_review \
  tests.experiments.test_group_power tests.experiments.test_usable_surface_energy
```

The result validates saved-data arithmetic and conservative segment
bookkeeping. It does not establish physical identities, shock completeness,
time-cadence convergence or a conserved gas-energy budget. Live power/energy
output and a synchronized spatial/energy animation remain separate tasks.

The subsequent opt-in [live-energy adapter](LIVE_ENERGY.md) has now passed
local hydro and saved-data hook controls, followed by the matching 32³ GPU
run and copied-data verification. It reuses this scalar accumulator. These
accepted saved-data artifacts and their source files remain unchanged.
