# CPU validation of separated state/analyzer checks

16³ ideal-gas hydro, five events over t=0–0.10, no winds or magnetic field,
JAX 0.6.2 CPU. This exercises `--verify-offline --audit-verification` before
the focused GPU follow-up; it does not resolve the first GPU discrepancy.

All checks pass:

- All full evolving states agree online versus independent stored evolution.
- Final gas arrays agree exactly.
- Standalone analysis of the captured online inputs matches in-loop analysis.
- Both standalone replays receive input hashes identical to the online states.
- Two stored-state solver runs agree exactly, with equal iteration counts.
- Two standalone analyzer replays agree exactly.
- Every compared catalog, histogram, slice and flow-history field passes the
  unchanged strict policy. Histograms and discrete fields remain exact.

`equivalence.json` is the summary. `verification_detailed.json` separates
full-state evolution, identical-input analysis and the repeat controls.
`validation_states/` contains the three full-state sequences with a hash
manifest, for validation only. Their storage/transfers are excluded from
compact-output or performance claims. The 16 focused unit tests also check
that early state errors and same-input analyzer errors are both reported,
even when final states match.

The nonwrapping shock-finder boundary limitation remains unchanged. This is
a short execution check, not stationary turbulence or physical convergence.
See `experiments/turbulence/HYDRO_PILOT.md` for the GPU command and interpretation.
