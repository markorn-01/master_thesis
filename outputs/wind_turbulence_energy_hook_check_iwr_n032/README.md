# Accepted wind pilot through the new power/energy hook

This check evolves no gas. It supplies the existing 61-event 32³ wind-pilot
catalogs to the new host-consumer hook. Both streams are explicitly labeled
as saved-catalog replay, using batched and reference tracking support.

All 101 retained group observations reproduce the previously accepted
postprocessed energy rows exactly, including their measured power, coverage,
integrals, interval flags, IDs and parent ledgers. The two hook streams match
exactly. Fresh periodic power reduction and independent batch arithmetic pass:
58 usable-surface intervals, 23 strict intervals and three accepted combination
children. Fifteen distance-specific relationships carry no energy.

`verification.json` records exact accepted-energy agreement and its provenance.
`energy_equivalence.json` records fresh reduction and batch checks. Regenerated
tracking/energy records are retained under `online/tracking/` and
`offline_tracking_reference/`; the `online` directory name is structural and
does not make this saved-data check a new live simulation.

The original pilot, tracking and accepted power/energy artifacts are unchanged.
Actual live wiring is exercised separately by the 16³ CPU runs. Matching 32³
GPU validation remains outstanding.

Method and reproduction: [LIVE_ENERGY.md](../../experiments/turbulence/LIVE_ENERGY.md).
