# First GPU pilot: completed evolution, failed strict product comparison

32³ ideal-gas hydrodynamics, periodic gas boundaries, no winds or magnetic
fields, JAX 0.6.2 GPU, five events over t=0–0.10. The run was made on the
remote thesis checkout recorded in `metadata.json`. Both online and stored
reference evolution completed. The runner failed its comparison assertion;
the original metadata is retained with `status: failed`. No equivalence pass
or final full-state comparison is claimed.

## Readback findings

`comparison_audit.json` checks all 235 saved array/table fields using the
original policy: exact histograms/discrete arrays and rtol=1e-6, atol=1e-8 for
other floating values. There are no missing events, schema mismatches or
structural problems. Twenty-three fields exceed the strict policy.

- Surface counts are 0, 0, 0, 7 and 1382 in both paths. Grid indices,
  numerical validity flags and histogram counts match exactly.
- Every flow-history field passes the original tolerance. Mass differences
  between paths are at most 5.96e-8, and kinetic/internal energy differences
  are at most 7.45e-9. Total gas-energy histories are exactly equal in the
  saved scalar outputs. These are global summaries, not full-state equality.
- Density slice differences are at most 1.07e-6 and pass the relative policy.
  Pressure differences grow from 2.24e-8 at t=0.025 to 1.09e-6 at t=0.10;
  pressure slices at t=0.05, 0.075 and 0.10 fail the strict policy.
- At t=0.10 the maximum shock-Mach difference is 3.04e-5 (maximum relative
  difference 1.60e-5). Maximum normal-direction difference is 0.00355 degrees.
  Refined surface-coordinate component differences are at most 7.15e-7.
- One downstream sample at grid index [4,15,28] changes its distance from
  the refined surface from 0.75 to 1.00 cell. Its sampled density ratio changes
  from 1.8146702 to 1.8172427, a relative difference of about 0.142%.
  The detection cell and its validity flags do not change. The saved products
  do not show which internal exit/extremum-selection decision caused this.

The observed flow differences are small, but local sampling choices amplify
some differences. Identical counts and histogram bins do not make every
sample equivalent. The precise source of the GPU differences is not yet
isolated: both evolving states and analysis compilation context may contribute.
Do not describe the run as a strict pass or simply widen all tolerances.

## What is missing

The failed run wrote no `equivalence.json`. Complete gas states were not saved,
so its local readback cannot perform the final-state comparison or isolate
the analyzer on exactly the same input states. That is the next focused
verification target. No detector thresholds, physics or tolerances were
changed by this readback audit.

`measurement_review.json` records per-event spatial differences and the
changed downstream sample. The recorded remote source fingerprints match
the local phase-6 checkout after mapping the remote repository prefix.
`copy_checks.json` fingerprints the original copied files separately from
these added audit products. The established nonwrapping shock-boundary
limitation of the hydro pilot still applies.
