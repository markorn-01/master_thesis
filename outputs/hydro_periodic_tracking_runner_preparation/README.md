# Live periodic tracking: runner preparation

The optional runner connection is implemented using the existing current-host-
catalog hook. Live tracking does not read sparse catalogs from disk or change
hydrodynamic/shock-finder kernels. See
[TRACKED_RUNNER.md](../../experiments/turbulence/TRACKED_RUNNER.md).

`gpu_plan.json` records the pending GPU32 test: 25 events through t=0.15,
warmer pressure 0.50, seed 42, CFL 0.4 and interval 0.00625. Both periodic
analysis and `--track-shocks` are required. No MHD/winds/power are enabled.

`verification.json` records 27 passing focused/legacy tests and the local
checks. **GPU32 validation is pending.**

The CPU16 integration control passes all 1,160 primary-field comparisons
(exact on local readback), exact recorded final gas/driving carry, and all 25
online-vs-saved-replay tracking records. It contains 23 group observations,
ten segment IDs and 16 geometric relationships. Curated files:

- `cpu16_metadata.json`, `cpu16_equivalence.json`, `cpu16_checks.json`.
- `cpu16_tracking_equivalence.json`, `cpu16_tracking_metadata.json` and
  `cpu16_tracking_finish.json`.
- `cpu16_group_history.csv` and `cpu16_local_review.json`.

The initial CPU32 preflight fails the unchanged 1e-5 mass-health limit, with
maximum error about 2.12e-5 at the first nonzero event. The unchanged untracked
runner fails identically; all 65 primary product files are byte-for-byte equal.
`cpu32_control.json` preserves that rejected result. It is not marked accepted,
and the numerical cause is not resolved by this tracking change.

Raw CPU runs remain under ignored `.codex-build/periodic_tracking_*_cpu_*`.
Source fingerprints identify the tested working tree, which was uncommitted at
run time. This directory curates reports rather than a complete portable raw
CPU dataset. Local final-state equality is recorded from the run; complete gas
arrays are not retained for an independent later full-state readback.

No tolerances were relaxed. This is execution/data-handling validation, not
physical shock identity, completeness, energy accuracy or a cost benchmark.
