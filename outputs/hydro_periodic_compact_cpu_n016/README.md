# CPU periodic compact workflow check

The separated hydro pilot was run at 16³ with five events from t=0 to 0.10,
`--periodic-analysis --verify-offline`, JAX 0.6.2 on CPU.

- All 260 saved-field comparisons pass at the original tolerance.
- Histogram counts match exactly; sparse catalogs, slices and histories match.
- Final gas states and event driving carry match exactly.
- Both modes take `[2,3,4,5]` steps between events.
- The final gas hash matches the earlier native-analysis 16³ CPU control
  (`native_control_comparison.json`).
- Finite positive flow, driven motion and the mass-conservation check pass.

Both workflows deliberately reuse one compiled hydro executable. This tests
execution and output handling, not independent hydrodynamic accuracy. Complete
intermediate online gas states were not recorded. Final exact agreement is not
a claim of recorded full-trajectory agreement. The short run does not establish
stationary turbulence, performance, convergence or periodic group tracking.

The old nonwrapping GPU baseline remains separate. A normal 32³ GPU run of this
new periodic option is still required.

```sh
python -m experiments.turbulence.run_separated_pilot \
  --num-cells 16 --num-analysis 5 --t-end 0.10 \
  --periodic-analysis --verify-offline \
  --output-dir outputs/hydro_periodic_compact_cpu_n016_repeat
```
