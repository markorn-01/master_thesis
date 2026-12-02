# Local preparation: one wind source in turbulence

GPU execution is pending. See `experiments/turbulence/WIND_PILOT.md` for the
bounded scope, numerical conventions and run command.

- `gpu_plan_n032.json`: preflight only; 32³, 61 events to t=0.375, wind start
  0.25, centered radius 0.0625, mass parameter 0.1 and terminal velocity 10.
- `preparation.json`: 53 focused tests and final CPU smoke summary, plus
  current source fingerprints. Eight tests cover the new integration directly.
- `cpu_smoke_n016/`: unchanged copy of the complete final CPU smoke output
  originally written to `.codex-build/wind_turbulence_smoke_cpu_n016_final/`.
  Original path references are retained for provenance, not rewritten as a
  fresh experiment. The copy contains compact products, not full gas states.

The final smoke used 16³, nine events through t=0.10, start≈0.03 and a larger
0.125 radius to retain a nonempty injection mask. These are explicitly
different settings from the prepared GPU pilot. All 458 primary fields,
recorded final gas and driving state, and nine tracking records match exactly;
there are nine nonempty group observations. No physical-identity, long-lived
continuation, stationary turbulence, energy-budget or GPU claim follows.

Reproduce the smoke in a fresh directory from the repository root:

```sh
python -m experiments.turbulence.run_wind_pilot \
  --num-cells 16 --num-analysis 9 --t-end 0.10 \
  --wind-start 0.03 --wind-radius 0.125 --verify-offline \
  --output-dir NEW_CPU_SMOKE_DIRECTORY

python -m experiments.turbulence.run_wind_pilot --preflight-only --verify-offline

python -m unittest \
  tests.experiments.test_wind_turbulence_pilot \
  tests.experiments.test_periodic_tracking_runner \
  tests.experiments.test_batched_tracking_integration \
  tests.experiments.test_batched_periodic_support \
  tests.experiments.test_source_activation \
  tests.experiments.test_periodic_streaming_history \
  tests.experiments.test_two_bubbles
```

The earlier five-event exploratory smoke is ignored under `.codex-build/`
and predates solver-precision activation bookkeeping. It is not the final
preparation evidence.
