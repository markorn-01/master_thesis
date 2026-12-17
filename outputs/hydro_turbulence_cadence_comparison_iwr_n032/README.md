# Tracking cadence comparison: GPU result, locally reviewed

Input is one 81-event 32³ warmer periodic hydro run. Dense tracking uses all
events (interval 0.00625); coarse tracking uses every fourth event (21 events,
interval 0.025). Both use the same physical samples and spatial partitions at
shared times. No second coarse-schedule simulation or threshold tuning occurs.

Start with `cadence_comparison.png`:

1. Top: accepted connections between identical endpoint group observations.
   Dense sampling follows all four short intervals; coarse sampling tests a
   direct link over the same time span. The curves are connection counts, not
   physical shock trajectories.
2. Middle: accepted segment spans from all 81 observations.
3. Bottom: accepted segment spans from every fourth observation. IDs are local
   to each cadence; equal ID numbers across panels have no correspondence.

Result: 16 dense common-endpoint connections versus four coarse, with all four
coarse pairs retained and twelve additional dense pairs. Longest accepted
duration: 0.375 versus about 0.050. The long dense segment T35 spans 61 events
from t=0.125 to 0.50 and contains about 90.1–100% of retained samples at each
event. It is the dominant connected geometric network, not one independently
verified physical shock. Dense tracking still has 35 single-observation
segments out of 54, and three shared geometric combinations. Branches start
new IDs and do not silently inherit parent identities.

`comparison.json` contains the GPU-host comparison and fingerprints.
`dense.json` and `coarse.json` contain all matcher records and segment graphs.
`common_endpoints.json`/`.csv` retain exact paired group IDs for 20 common
intervals; 16/36 and 4/36 refer to the SAME child-group observation denominator,
not fractions of gas, shock area or independently known physical objects.
`groups/` retains checked native/periodic partitions and grouping checks.

`local_review.json` checks 468 fingerprints, all 81 periodic partitions, all
3,680 saved online/offline fields (exact), recomputed decisions at 200 gate
comparisons, both exact segment graphs and all 20 common-endpoint rows. All
decisions and coverage fractions reproduce. Eight complete matcher records
have score/exclusion-gap roundoff no larger than about 3.56e-15; 192 are fully
exact. The recorded GPU final gas/carry equality is not independently repeated
locally because complete gas arrays were not saved. GPU manifests are preserved.

Cadence substantially affects accepted geometric continuity in this tested
setup. The result does not validate physical shock identities, completeness,
stationarity, general cadence scaling or the remaining short-fragment ancestry.
See [`TRACKING_CADENCE.md`](../../experiments/turbulence/TRACKING_CADENCE.md).
