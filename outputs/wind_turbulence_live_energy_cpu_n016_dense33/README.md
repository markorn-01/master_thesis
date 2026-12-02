# Live periodic energy: dense 16³ CPU wiring control

This is an actual hydrodynamic run of the optional live-energy entry point:
16³, 33 events over 0–0.10, wind activation 0.05, injection radius 0.125.
It uses the original hydro/analysis code and the new current-catalog energy
hook. It is a small integration control, not the matching 32³ GPU validation.

Passed:

- 1,586 primary fields and the strict final-state comparison; final gas and
  driving state are exact between online and retained-state solver paths.
- Exact tracking and energy records across 33 events and 26 group observations.
- Fresh power reduction and independent scalar batch energy check.
- 19 usable-surface energy intervals, 18 strict intervals, and one accepted
  combination with a fresh child ledger and separate parent totals.
- Maximum accumulated measured usable-surface energy: 0.00056860394 code units.
- Maximum relative prescribed-mass-budget error: 2.04182e-6, within the
  unchanged 1e-5 flow-health bound.
- Live energy reads no catalogs from disk and retains no geometry.

`equivalence.json` summarizes execution agreement. `energy_equivalence.json`
contains independent batch results and input/source fingerprints. Event rows,
coverage and parent ledgers are in `online/tracking/energy/`; explicit saved
replay is in `offline_tracking_reference/energy/`.

No shock completeness, physical identity, wind-owned energy, gas-energy-budget,
performance or resolution-convergence claim follows from this control.

Run command and matching GPU plan: [LIVE_ENERGY.md](../../experiments/turbulence/LIVE_ENERGY.md).
