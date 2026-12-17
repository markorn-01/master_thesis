# Accepted live periodic wind-energy GPU pilot

Completed on compgpu1 and copied into the thesis repository. This is the 32³
hydrodynamic periodic pilot with 61 analysis events over 0–0.375, wind
activation 0.25, injection radius 0.0625, and batched online tracking. Power
and accumulated measured dissipated energy are computed from the current host
catalog and emitted tracking delta during simulation execution.

The GPU verification passed:

- 2,902 primary output comparisons; final gas and driving states exact.
- 61 exact tracking/energy event comparisons and 101 group observations.
- 43 geometric segment ledgers, with 14 containing accepted continuation
  intervals and 29 containing only one observation.
- 58 usable-surface energy intervals, 23 strict intervals and three combination
  children checked against independent scalar batch sums and graph bookkeeping.
- Original acceptance rules and numerical tolerances preserved.
- Live energy reads no saved catalogs and retains no surface geometry.

The copied run subsequently passes local source/product fingerprint checks,
fresh power/energy reproduction and CSV/graph readback. Its original reports
are preserved, including their GPU checkout paths; the local checker resolves
the known copied prefix without rewriting those reports.

The data describe geometric measured subsets, not established physical shock
identities or wind-owned energy. T35 predates source activation. The recorded
GPU final-state comparison is evidence from the original run; complete final
arrays are not present for a second local full-state check.

Local result and figure:
[wind_turbulence_live_energy_review_iwr_n032](../wind_turbulence_live_energy_review_iwr_n032/README.md).
Method and reproduction: [LIVE_ENERGY.md](../../experiments/turbulence/LIVE_ENERGY.md).
