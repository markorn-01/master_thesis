# Bounded turbulence-duration preflight

See `extension_comparison.json` and `experiments/turbulence/EVOLUTION.md`.
Reports and CSV histories are curated here. Complete raw outputs remain in
ignored `.codex-build/turbulence_evolution_runs/<case>/` locally; reproduction
commands regenerate them in fresh output directories. Sparse catalogs,
background slices and per-event histogram files are intentionally omitted from
this compact evidence directory. Recorded equivalence reports were generated
with the complete raw outputs present; they are not a new local readback of
the curated subset.

The original cold 32³ setup fails before t=0.25, including with shock analysis
omitted. A smaller CFL factor does not remove that failure. No assertion is
made about the first invalid internal solver operation. A warmer initial
pressure control completes t=0.50 and passes all 980 saved-field comparisons,
exact final gas/driving carry and equal solver iteration counts on CPU.
This changes the physical setup and does not fix the cold run.

Sixteen relevant local tests passed. No GPU extension, stationary turbulence,
physical shock completeness or periodic grouping/tracking is claimed.

To repeat the hydro-only failing-case probe from the repository root:

```sh
PYTHONPATH=. python outputs/hydro_turbulence_extension_cpu/hydro_turbulence_evolution_cpu_n032_t050/flow_health_probe.py
```

This writes `hydro_only_probe.json` beside that script. It does not use a shock
finder or save full gas arrays.
