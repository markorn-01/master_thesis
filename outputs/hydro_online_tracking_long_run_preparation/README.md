# 81-event online-tracking run: preparation only

`gpu_plan.json` records the passed runner preflight for 32³, 81 events over
t=0–0.50, pressure 0.50, CFL 0.4, seed 42 and driving velocity 2. Live
periodic grouping/tracking and online/offline verification are enabled.

`setup_comparison.json` checks the recorded schedule and selected physical
settings against `outputs/hydro_turbulence_cadence_iwr_n032_81events/metadata.json`.
There are no differences in those settings. This does not establish agreement
of a new trajectory or replace the pending GPU execution.

Twenty-one tests pass. The new `animate_tracked_run.py` was exercised on the
already accepted 25-event GPU32 run: 25 decoded frames, 2 fps, 12.5 seconds.
Initial, combination and final previews were visually inspected. Outputs:
`outputs/hydro_online_tracking_animation_preflight_n032_t015/`.

See `experiments/turbulence/ONLINE_LONG_RUN.md` for the GPU command, subsequent
review/render commands, panel meanings and finite completion criteria.

Status: **81-event tracked GPU execution and visualization remain pending**.
No numerical kernels, shock finding, grouping thresholds or matching policy
were changed for this preparation.
