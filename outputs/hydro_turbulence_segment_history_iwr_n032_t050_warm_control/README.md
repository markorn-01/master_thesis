# Conservative periodic segment tables

Saved-data assembly for the existing warmer 32³ GPU sequence, 21 events over
t=0–0.50. See
[`SEGMENT_HISTORY.md`](../../experiments/turbulence/SEGMENT_HISTORY.md)
for rules, reproduction and scope.

There are 36 group observations, five shared continuation links and twelve
gate-specific links. Only shared one-to-one continuations propagate T IDs.
This gives 31 segments, including 27 single-observation segments; the longest
has three observations. All 21 causal prefix checks and sample-accounting
checks pass. No hydrodynamic simulation or physical estimator changed.

Start with `group_history.csv`, `segment_summary.csv` and `relationships.json`.
`segments_NNNN.npz` maps original catalog rows to T IDs while preserving
negative grouping flags. `verification.json` fingerprints the inputs, sources
and generated numerical products. Undefined Mach is missing, never zero.

T segments are geometric histories, not proven individual physical shocks.
Gate-specific links do not inherit IDs. Single-observation segments do not
establish physical shock births/deaths or zero lifetimes. This is offline
assembly, without periodic delayed support, energy integration or a complete
online turbulence tracker.
