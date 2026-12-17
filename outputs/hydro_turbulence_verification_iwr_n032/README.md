# GPU turbulence verification: state evolution and identical-input analysis

Copied from compgpu1, using JAX 0.6.2 GPU / Python 3.12.16 at commit
`5a8518d4ad6e215129630d4c7e2a25065e9e77dc`.

The original run remains failed. All 15 saved-state hashes and every recorded
source fingerprint match. Readback independently reproduces the full-state
comparison and exact agreement of the two stored-state runs.

| Comparison | Result |
| --- | --- |
| Online vs independent stored evolution | Fails original tolerance |
| Online vs standalone analysis of identical captured inputs | All 235 saved fields pass original tolerance |
| Repeated stored evolution | All captured arrays exact; reported iteration counts 27 / 27 |
| Repeated standalone analysis | All 235 saved fields exact |
| Histograms, detected indices and validity flags across independent workflows | Exact |

Initial states and the five recorded event times agree exactly. The first
saved differing state is at t=0.025, when no shocks are detected. It remains
within tolerance. At t=0.05, pressure and velocities first fail the policy;
density first fails at t=0.10. Final maximum absolute differences are
2.3842e-6 (density), 1.9073e-6 (largest velocity component), and 1.3486e-6
(pressure). These are small differences, but they are not an equivalence pass.

Independent workflow products reproduce the previous 23 failed saved fields,
including a downstream endpoint selection change. Matching histograms do not
remove the full-state and sampled-diagnostic failures. Identical-input analysis
passes within tolerance; four of its saved fields are not bitwise exact.

The discrepancy is present in gas evolution before shock detections. This
separates it from disagreement in analysis of identical inputs. The saved data
do not identify its cause: per-step clocks, online iteration count, and internal
driving states were not recorded. Identical event times do not establish an
identical sequence of adaptive timesteps. Compiler-dependent roundoff is a
possible explanation, not an established finding.

Next bounded diagnostic: compare per-step time, dt and driving pattern index
between the two evolution paths before changing physics or tolerances. If those
match, inspect the first differing update and its driving/hydro substeps.
A higher resolution or new clustering method is not required for that check.

`full_state_difference_summary.csv` summarizes the five full-state comparisons.
`measurement_review.json` records the readback conclusions. `copy_checks.json`
retains hashes of every original copied artifact before adding these notes.
Full states are validation-only output, excluded from compact-output claims.
