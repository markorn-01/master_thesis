# Tracking cadence experiment preparation

This directory records the frozen plan and local preparation checks. It is
**not an 81-event GPU result**. See
[`TRACKING_CADENCE.md`](../../experiments/turbulence/TRACKING_CADENCE.md)
for the experiment, interpretation and commands.

`plan.json`: same 32³ warmer setup, 81 events at interval 0.00625; the coarse
arm selects every fourth event of that same run (21 events, interval 0.025).
Grouping and association thresholds are unchanged.

`verification.json`: local tests, runner preflight and saved-data pipeline
smoke check. The smoke check uses the older 21-event dataset against a
six-event subset, so its intervals are 0.025 and 0.10. It does not answer the
proposed experiment's cadence question. Temporary complete smoke products
remain under ignored `.codex-build/tracking_cadence_preflight_n032_final/`.

At preparation time, GPU simulation and cadence comparison were pending. These
historical flags in `verification.json` are preserved. The experiment is now
complete and locally reviewed: see
[`TRACKING_CADENCE.md`](../../experiments/turbulence/TRACKING_CADENCE.md)
and `../hydro_turbulence_cadence_comparison_iwr_n032/local_review.json`.
No claim of validated physical shock identities is made.
