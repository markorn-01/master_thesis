# GPU per-step trace and comparison with the previous failed run

compgpu1, JAX 0.6.2 GPU / Python 3.12.16, commit
`0bbf3c0d03757fa3be729a7de2bcb8511066bb24`.

The copied run passes its original strict state/product policy. Both saved
manifests verify (84 trace files and 15 validation states); all source
fingerprints match the local implementation. Independent readback confirms
27 identical steps in all three workflows: clocks, dt, OU pattern indices,
complete OU states, and post-hydro/post-kick gas arrays are exact. Every saved
noninitial analysis state equals its corresponding traced post-kick state.

## Which trajectory changed?

The prior run is `outputs/hydro_turbulence_verification_iwr_n032/` at commit
`5a8518d4ad6e215129630d4c7e2a25065e9e77dc`.

| Saved states, at all five events | Comparison |
| --- | --- |
| New traced online vs new traced stored reference | Exact |
| New traced online vs prior stored reference | Exact |
| New traced online vs prior stored repeat | Exact |
| New traced online vs prior online | Different; first exceeds tolerance at t=0.05 |

Thus the observer changed the online trajectory to the previous stored-state
trajectory. It did not move both trajectories to a third one. The initial
states and requested/recorded times match. The recorded driving, shock-finder
and configuration sources are unchanged; the runner and time-integrator
changes introduce tracing and its plumbing.

All 235 saved diagnostic comparisons pass. For identical inputs all surface
catalogs and histograms are exact. Four global flow-history reductions differ
in their last bits (mass, kinetic energy, internal energy, RMS local Mach),
with maximum absolute differences at most 5.96e-8, inside the original policy.

## Conclusion and scope

This is direct evidence of an observer-sensitive online GPU trajectory in the
paired setup. It is consistent with changes to compiled floating-point
execution when intermediate arrays become observable. The exact compiler
operation is not identified, and the previous untraced intermediate schedule
was not saved. This trace does not prove that old schedule was identical.
The earlier failed run stays failed and preserved.

Complete per-step recording is validation-only and is not an online production
solution or performance result. A bounded next control is to retain an explicit
hydro/driving computation boundary without full per-step host transfers, then
compare the normal compact online and stored-state workflows. Any such boundary
must be tested rather than assumed to preserve the observed agreement.

The configured dt_max=0.005 is not enforced by the current unsplit CFL branch;
all traced paths reach dt=0.0125 and obey the separate driving cap. This existing
behavior is preserved here and is not established as the mismatch cause.

`measurement_review.json` contains the cross-run full-state comparisons and
independently recomputed trace/product summaries. `copy_checks.json` preserves
hashes of all original copied files before these readback notes were added.
