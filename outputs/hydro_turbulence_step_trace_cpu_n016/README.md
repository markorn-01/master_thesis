# CPU check of per-step turbulence evolution tracing

Five-event 16³ hydrodynamic startup pilot through t=0.10 on JAX 0.6.2 CPU.
Forty relevant unique tests pass across step tracing, state verification,
saved-product audits, the pilot, callback timing and turbulence driving.
The four step-trace tests were rerun after the final report-field addition.

All ordinary strict equivalence checks pass. Each workflow takes 14 steps.
Online, stored reference and stored repeat have exactly matching clocks,
timesteps, driving indices, full OU states, post-hydro gas arrays and post-kick
gas arrays. The stored trace counts match both reported iteration counts.
All source fingerprints and both state/trace hash manifests were verified.

The configured dt_max is 0.005, but the observed maximum step is 0.0125 for all
three paths. The current unsplit FV CFL estimator does not apply that parameter;
the driving half-interval cap still applies. This diagnostic preserves that
existing behavior to compare the earlier setup. It is not evidence that the
nominal dt_max was enforced or the cause of the GPU discrepancy.

Per-step arrays and transfers are validation-only, not compact products or
benchmark output. Adding the observer changes the compiled recording graph.
These CPU results do not resolve or override the failed GPU comparison.
The next run is the same explicit tracing mode on the user's chosen free GPU.
