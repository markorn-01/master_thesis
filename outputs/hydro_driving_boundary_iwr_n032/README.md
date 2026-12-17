# GPU compact boundary candidate: negative result

The paired compgpu1 32³ run completes both comparisons and both fail the original
policy (rtol=1e-6, atol=1e-8). Readback verifies all recorded sources and reproduces
23 failed saved-product fields per case, with no missing products. Histograms
and global flow histories pass, while surface fields, pressure slices and some
scalar summaries fail. The final gas states fail the strict comparison.

The candidate and control have identical final online hashes, identical final
offline hashes, and all 235 saved fields match exactly across configurations
within each workflow. Thus the hydro/driving barrier has no observed effect on
this mismatch. It remains disabled by default; this candidate is not a fix.

The next experimental execution path compiles gas evolution separately from
analysis and preserves full loop carry across analysis intervals. It must be
validated in its own scope; these failed runs remain failed and unchanged.

`measurement_review.json` records final-state comparisons and readback results.
`copy_checks.json` preserves hashes of every original copied artifact.
