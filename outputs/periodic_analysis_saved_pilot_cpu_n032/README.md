# Saved-state periodic geometry check

One existing 32³ gas state at t=0.10 was analyzed on CPU with native and opt-in
periodic boundary handling. No hydrodynamic evolution was performed. The input
path, gas/file hashes and analysis source hashes are in `periodic_readback.json`.
The state comes from the earlier GPU step-trace experiment; it is not a full
state from the accepted separated compact experiment.

Native analysis exports 1382 surface samples; periodic analysis exports 1495,
including 137 from the outermost cell layer. All 1495 have valid sampling.
These are cell-sample counts, not physical shock counts or completeness claims.

All exported periodic positions lie in `[0,1)`. The original local ray images
are retained in `*_unwrapped`. Independent float64 NumPy trilinear interpolation
at the exported upstream/downstream positions reproduces sampled density and
pressure within the original `rtol=1e-6, atol=1e-8` (zero mismatches).

`initial_geometry_readback.json` records the failed first implementation, which
rebuilt endpoint coordinates from float32 directions/distances on the CPU.
Several endpoint readbacks narrowly exceeded the tolerance. The final path
exports the actual sampler query coordinates and converts to float64 before
removing the halo origin. The tolerance and sampled physical estimator were
not changed. The initial failure is not an equivalence pass.

Reproduce with a fresh output directory:

```sh
python -m experiments.turbulence.check_periodic_analysis \
  --state-path outputs/hydro_turbulence_step_trace_iwr_n032/validation_states/online/state_0004.npz \
  --output-dir outputs/periodic_analysis_saved_pilot_cpu_n032_repeat
```

No periodic group identities, surface mesh, convergence or runtime claim is
established here. The 16-cell halo is a first implementation of periodic
analysis and increases temporary dense-grid work.
