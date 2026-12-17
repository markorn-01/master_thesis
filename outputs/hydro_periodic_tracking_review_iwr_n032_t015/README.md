# GPU32 online periodic tracking: copied-data review

Input: `outputs/hydro_periodic_tracking_iwr_n032_t015/`, copied from compgpu1.
The recorded run uses JAX 0.6.2, Python 3.12.16, 32³ cells, seed 42,
initial pressure 0.50, CFL 0.4 and driving velocity 2. Analysis runs at
25 events over t=0–0.15 (approximately 0.00625 apart).

## Checked locally

- All 200 unique fingerprints from the recorded source/input manifests match
  this checkout and the copied files. Remote checkout prefixes are resolved
  locally without rewriting the original manifests.
- All 1,160 saved primary fields agree exactly between online and offline
  reference products; histogram accounting and finite/positive flow pass.
- Reprocessing the online catalogs reproduces every partition, segment ID,
  relationship, group statistic and final tracking counter. The group CSV
  matches the per-event records.
- 21/25 complete local replay records are exact. Four have candidate-score
  roundoff no larger than 3.553e-15, below the existing 1e-12 reproduction
  tolerance. Grouping and tracking acceptance rules are unchanged.
- The GPU's online/offline tracking comparison reports 25/25 exact records.
  Its final complete gas arrays and driving carry are recorded as exact.
  Full gas arrays were not retained, so those comparisons cannot be repeated
  from this copied compact dataset. Intermediate full states were not checked.
- Maximum recorded mass relative error: 5.96e-8, within the unchanged 1e-5 limit.
  This GPU32 run passes; the separately recorded CPU32 mass-health failure
  remains a rejected control and has not been resolved by this review.

## What the histories show

There are **56 group observations across 38 segments**, not 38 simultaneous
physical shocks. Twelve segments have at least one accepted continuation;
26 appear at only one event. The graph contains 18 shared continuation links,
three shared combinations and 15 relationships selected at only one distance
gate. Only shared one-to-one continuations inherit IDs; combinations start
new child segments and gate-specific links do not transfer IDs.

The largest current group count is 13 at t≈0.1125. At t≈0.15 there is one
retained group (T35), containing 4,219/4,246 detected samples. The other
27 samples remain outside retained groups. T35 is observed five times from
t=0.125 to 0.15. A large connected group can span several interacting shock
patches: it is not evidence that the flow contains only one physical shock.

## Figure

`tracking_overview.png` shows:

1. **Top left:** all detected samples and samples in retained spatial groups.
2. **Top right:** the number of retained groups at each analysis event.
3. **Bottom left:** segment lifetimes; a dot is one observation and a line is
   an accepted one-to-one continuation. Disconnected IDs are not bridged.
4. **Bottom right:** each group's median shock Mach, with one count per valid
   surface sample. Colors correspond to the lifetime panel; the palette repeats.

No new hydrodynamic run, matching rule, smoothing, power/energy integration,
stationarity assessment or physical shock-identity validation was introduced.
The successful result is an in-simulation grouping/tracking connection that
reproduces the saved-data model; short fragments and large connected networks
remain limitations of that model.

Reproduce in a new destination:

```sh
python -m experiments.turbulence.review_tracked_run \
  outputs/hydro_periodic_tracking_iwr_n032_t015 \
  --output-dir outputs/hydro_periodic_tracking_review_iwr_n032_t015_repeat
```

`local_review.json` records the checks and input/source fingerprints. The
original GPU result files are preserved unchanged.
