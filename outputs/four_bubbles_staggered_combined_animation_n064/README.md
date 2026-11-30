# Final Phase 5 combined animation

Open **`staggered_bubbles_combined.gif`**. It contains all 21 saved events
from the completed 64³ staggered four-source GPU run, t=0–0.20, at one frame
per second (21 seconds per loop). Rendering adds no simulation or detector run.

## Read the panels

**Left — detected surfaces.** The same G color is used in the surface,
plots and current-group table. Smooth geometry is independently reconstructed
at each saved event using the existing checked method. Colored points retain
any unapproved group; gray points are ungrouped samples. The fixed z<=0.75
cutaway reveals interior structures. Hidden/occluded samples still contribute
to the full-group measurements. Source stars S1–S4 are distinct from G labels;
filled black stars are active and outlined gray stars are waiting.

**Top right — instantaneous power histories.** Curves show the measured
thermalization rate for each group, using original sampled fluxes and area
weights. Filled markers meet the strict complete-patch criterion; open markers
measure a usable subset. No missing-area extrapolation is applied.

**Middle right — accumulated measured energy.** Solid curves integrate usable
surface power along accepted continuations. Dashed crosses show the original
strict series. Lines are drawn only over included intervals; gaps indicate
omitted data. Different colors/IDs are separate continuation segments, so the
curves do not connect across combinations. A new segment's initial zero has
zero accumulated duration and is not a statement of zero physical heating.

**Bottom right — instantaneous area coverage.** This is the usable fraction
of the estimated group area at each event, rather than an energy-error bound.
The table also reports Time%: the fraction of the observed segment duration
included in its usable-surface integral. Dashes denote undefined measurements.
Coverage close to 100% is not rounded to a false claim of exact completeness.

**Combination box.** Accepted combinations appear at t=0.11, 0.12, 0.13 and
0.16, only once their child observation is available. The latest accepted event
remains labeled afterward. Each child starts a fresh integral; parent energies
remain in their separate segment records. Conditional and gate-specific links
never transfer energy.

All axes, camera and colors remain fixed. Only observations available at the
displayed event are plotted. Fixed axis limits use whole-run maxima for layout,
not prediction. Sampled simulation times, rather than assumed exact cadence,
are used for the energy calculations.

## Key example

G07 continues from t=0.13 to 0.20. Its usable-surface energy reaches
0.0272925 code units over all seven observed continuation intervals, with
100% observed-time coverage and 99.8719% integrated-area coverage. The strict
series has no included interval for G07 and remains at its initialized zero.
This measures the usable subset; it does not recover unknown patch heating.

G labels identify geometric continuation segments, not source ownership or a
complete set of physical shock identities. Meshes do not supply diagnostic
areas or energies. The display does not establish physical topology, resolve
unresolved same-group sheets, fill holes or interpolate intermediate states.

## Checks and reproduction

The builder and renderer preserve original samples, partitions, group IDs,
energy tables and source-overlap flags. Meshes retain the existing support,
defect/orientation and >=95%-within-0.25-cell checks. The encoded GIF is decoded
to verify all frame headers, order and durations. Original run files remain
unchanged. `verification.json` records per-event visibility, camera/axes,
fixed segment colors and source/input/output fingerprints. Static PNG frames
show the initial state, before/after combinations and the final event.

See `experiments/wind_bubble/FINAL_GROUP_ENERGY_ANIMATION.md` for the builder
and rendering commands. This is a controlled four-source demonstration, not
a turbulence experiment or an online-runtime benchmark. The existing energy
validation and definitions remain in the staggered-run documentation.
