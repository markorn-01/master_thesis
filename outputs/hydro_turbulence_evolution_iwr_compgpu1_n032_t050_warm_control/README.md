# Longer periodic hydro control: validated GPU run

Run on compgpu1 GPU 1 using revision
`4a4722eede675c08ff745ef9841a3a94c498fe53`, JAX 0.6.2 and Python 3.12.16.
Source-free 32³ ideal adiabatic hydro with periodic analysis, seed 42, initial
pressure 0.50, driving velocity parameter 2.0 and CFL 0.4. Twenty-one events
cover t=0 to 0.50 at a nominal interval of 0.025. The driver's nominal correlation
time is 0.25; two such times are not proof of developed stationary turbulence.

## Validation and local copy review

- The GPU workflow passes all 980 saved-field comparisons at the original
  relative/absolute tolerances 1e-6/1e-8. Local readback finds every saved field
  exactly equal between online and offline workflows.
- The recorded GPU final gas and driving-carry comparisons are exact. Both
  workflows take 409 steps, with matching counts in every analysis interval.
- All 33 recorded implementation fingerprints match the local sources.
- All 21 histogram files reconstruct exactly from their sparse catalogs.
- Periodic positions and endpoints satisfy the wrapped `[0,1)` convention and
  match the stored unwrapped ray image after wrapping. No endpoint geometry is
  unknown. All 21 events have matching counts across histories and catalogs.
- The separately generated evolution summary reproduces exactly from copied
  inputs; its recorded input and reviewer source hashes match.
- Recorded gas extrema are finite and positive. Maximum relative mass drift
  over saved events is 5.96e-8.

`copy_review.json` records these local checks and hashes of the copied run files.
Original reports are preserved. No hydro simulation or tests were rerun as part
of this copy review.

## Reading the six-panel overview

The figure is in the sibling directory
`../hydro_turbulence_evolution_review_iwr_compgpu1_n032_t050_warm_control/`.

| Panel | Measurement | Observation |
| --- | --- | --- |
| Top left | Whole-box kinetic/internal gas energies | Kinetic energy rises from 0 to 1.184; internal energy rises from 0.750 to 2.361. These are gas energies, not an integrated shock-flux estimate. |
| Top middle | Volume-weighted RMS local gas Mach | Peaks at 1.669 at t=0.25, then declines to 1.114. This is different from the shock Mach estimator. |
| Top right | Minimum and maximum gas density | The initially uniform gas develops density contrasts; both density and pressure remain positive at saved events. |
| Bottom left | Detected/valid surface-cell sample counts | Peaks at 6272 at t=0.25 and ends at 3790. At the final event, 3789 have valid Mach and density-ratio measurements. Samples are not persistent physical shock objects. |
| Bottom middle | Surface-sample shock Mach percentiles | Median peaks at 2.671 at t=0.20 and ends at 1.835. Shading is the 16th–84th percentile range, not uncertainty. |
| Bottom right | Directly sampled downstream/upstream density ratios | Median peaks at 3.580 at t=0.20 and ends at 2.018. The sampled ratio is not an RH ratio inferred from Mach. |

All shock summaries count samples equally, without surface-area weighting.
Positive sampled density ratios above the uniform ideal-gas RH limit are
retained by the existing definition; they do not establish an individually
resolved RH transition in this inhomogeneous flow. One final surface sample
fails numerical sampling validity and is excluded from distribution summaries.

The internal-energy rise and Mach decline are consistent with heating in this
adiabatically driven box; these histories alone do not quantify the separate
roles of compression, shock heating and numerical errors. Changing detected
sample counts is not by itself evidence that a tracking algorithm lost objects.
No periodic group tracking is enabled in this run.

## Limits

The warmer initial pressure is a deliberate change of physical initial
conditions. It does not repair or validate the cold pressure-0.05 extension,
which became nonfinite in the CPU tests. The earlier short cold GPU startup
validation remains separate. Complete intermediate online gas states were not
saved, so local readback cannot independently compare the full trajectory or
the final gas arrays. Exact final-state agreement is a recorded GPU result.
Both workflows intentionally share a compiled hydro executable. This does not
validate stationary turbulence, physical shock completeness, convergence,
periodic grouping/tracking, per-group energy or computational performance.

## Reproduce

Use the recorded revision and a fresh output directory:

```sh
"$THESIS_PY" -m experiments.turbulence.run_separated_pilot \
  --num-cells 32 --num-analysis 21 --t-end 0.50 \
  --pressure 0.50 --cfl 0.4 \
  --periodic-analysis --verify-offline --require-gpu \
  --output-dir outputs/hydro_turbulence_evolution_iwr_n032_t050_warm_repeat
```
