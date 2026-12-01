# Periodic adjacent geometric associations

Saved-data postprocessing of the 21-event warmer 32³ GPU sequence. No new hydro,
shock finder or spatial grouping was run. Both temporal modes use the same
validated periodic spatial partitions. The frozen maximum-five model, coverage,
signed-normal, exclusivity, score and ambiguity rules remain unchanged.

`interval_0001.json` through `interval_0020.json` record ordinary and periodic
matching at both frozen physical gates, their accepted events, admitted and
ambiguous candidates, unmatched observations, and any translation/reference
checks. `verification.json` records settings, provenance and all interval hashes.

- 35 common-translation checks pass with identical decisions and coverage.
- Seven independent all-pairs support checks pass, with exact covered rows and
  observed nearest-distance difference zero.
- Smaller gate: five accepted continuations; larger gate: seventeen.
- Five continuations agree at both gates; twelve are larger-gate-only.
- Ordinary temporal geometry gives sixteen larger-gate events on the same groups.
- Nineteen child-group observations remain unmatched at the larger gate.
- No score-tied, rejected-qualified, combination or separation events occur in
  this real sequence. Controlled tests exercise ambiguity and branch behavior.

These are interval-event counts, not object counts. All accepted events are
geometric associations, not physical ancestry. Periodic displacement/matching
is implemented; persistent segments, delayed motion support and the complete
streaming tracker are not enabled. The unported delayed stage rejects periodic
results explicitly.

`test_validation.json` records the 52 passing focused/legacy tests. Method,
limits, numerical comparison precision and reproduction commands are in
`experiments/turbulence/MATCHING.md`.
