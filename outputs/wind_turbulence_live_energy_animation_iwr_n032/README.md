# Wind in turbulence: geometry, power and accumulated measured energy

![Combined live-energy animation](wind_turbulence_live_energy.gif)

This animation uses the accepted 32³ GPU live-energy run:
`outputs/wind_turbulence_live_energy_iwr_n032/`. All 61 saved events are
shown at 2 fps, giving 30.5 seconds of playback. The simulation covers
0–0.375; the wind turns on at t=0.25 while turbulent driving continues.
It is a visualization of saved results, not a new simulation.

## Reading the panels

- **Left:** all original detected surface samples, colored by saved geometric
  segment ID. Gray points have no retained segment. The star marks the source
  and turns gold when it is active. The camera, axes and point display stay
  fixed; no mesh smoothing or interpolation is added. A periodic coordinate
  cut can place parts of one connected group on opposite box faces.
- **Top right:** instantaneous measured dissipated power for retained groups.
  Filled points are fully usable; open points have partial measurements.
- **Middle right:** accumulated measured dissipated energy. Solid circles use
  usable measured surface power. Dashed crosses require strict endpoint
  quality. Lines join included adjacent intervals only; excluded intervals
  remain gaps. A new combination/separation child starts a fresh ledger,
  keeping parent totals separate.
- **Bottom right:** included interval duration divided by the observed duration
  of that segment, with the same solid/dashed policies. Coverage is undefined
  at a first observation. This is time coverage, not detected physical area.

The lower table lists the four largest current groups, or all current groups
when fewer than four exist. All retained histories are still plotted and all
selected samples are displayed. `Area%` is current usable estimated patch
area divided by current estimated group area; `Time%` is usable included-time
coverage. Both percentages describe measurements, not physical completeness.
The table's energy is the usable-surface integral. A valid first observation
initializes it to zero, with undefined time coverage; no earlier physical
heating is inferred. The branch note shows only relationships available by
the current event. Colors preserve IDs across panels but can repeat.

Histories reveal saved measurements only through the current event. Fixed
axes use the complete sequence only to set consistent display limits. Gray
ungrouped samples have no segment-energy curves; their separate instantaneous
power remains available in the raw energy products.

## Checked result

- All 61 GIF frames were decoded and their durations checked: 1600×1050,
  500 ms per event, 30.5 seconds total.
- Every event's geometry, IDs, sample counts and energy time match exactly.
- The accepted input/source fingerprints are rechecked before rendering and
  the input fingerprints rechecked afterward.
- Nineteen focused tests passed, including no-future history reveal, excluded
  interval gaps, missing/zero energy, gray-sample accounting and alignment.
- Preview PNGs cover the initial event, the first accepted combination, before/
  at/after source activation, a later event and the final event. Initial,
  combination, activation and final layouts were visually inspected; an
  overlapping header was corrected before the final GIF was regenerated.

At the final time T35 contains 5,117 samples, has measured power 3.61611 and
accumulated measured energy 0.91087393. Its current usable estimated-area
coverage is 99.9585% and usable included-time coverage 100%. T35 existed
before wind activation, so its heating includes the background network and
cannot be labeled wind-only energy. T42 has only one observation and no
integrated interval. These are geometric measurements, not established
physical identities, complete shock energies or a conserved gas-energy budget.

## Reproduction

```sh
python -m experiments.turbulence.animate_live_energy \
  outputs/wind_turbulence_live_energy_iwr_n032 \
  --fps 2 --output-dir NEW_ANIMATION_DIRECTORY
python -m unittest tests.experiments.test_live_energy_animation \
  tests.experiments.test_live_energy_review tests.experiments.test_periodic_group_energy
```

`render_verification.json` records frame accounting, limits, previews and
input/source/output fingerprints. No simulation, raw products, groups,
tracking decisions, power measurements or energy integrals are changed.
