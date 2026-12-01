# Dense-cadence periodic hydro GPU run

Completed warmer source-free 32³ hydrodynamic turbulence run: 81 events over
t=0–0.50 at interval 0.00625, initial pressure 0.50, seed 42, CFL 0.4 and driving
velocity parameter 2. MHD and wind sources are disabled. The user ran this on
compgpu1 with physical GPU 5 selected. Metadata records GPU backend, JAX 0.6.2,
Python 3.12.16 and revision `51214ee656169ad9f0885166e87d6e8c1c1b0422`.

`online/` and `offline_reference/` each contain 81 surface catalogs,
histogram files and density/pressure slices, plus flow and scalar histories.
The reference reuses the same dense analysis schedule and compiled hydro
advance executable. It is not a second coarse-cadence simulation.

`equivalence.json` passes all 3,680 saved-field comparisons and records exact
final complete gas arrays, exact driving carry and matching integration counts.
Local readback independently reproduces all 3,680 saved fields exactly.
Complete gas-state arrays are not saved for independent local verification;
the recorded final-state check must not be called a local full-trajectory test.

The downstream comparison uses every event and every fourth event of THIS
trajectory. It does not substitute the older independent 21-event realization.
Results and local verification are in
`../hydro_turbulence_cadence_comparison_iwr_n032/`.

See [`TRACKING_CADENCE.md`](../../experiments/turbulence/TRACKING_CADENCE.md)
for the frozen experiment and conclusions. This warmer setup does not repair
the earlier cold-run instability or establish stationary turbulence.
