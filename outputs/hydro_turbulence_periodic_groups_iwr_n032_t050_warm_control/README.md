# Periodic spatial-grouping check

Offline grouping of the 21 saved 32³ warmer-control GPU events. The input gas
simulation is not rerun. Existing graph settings are fixed at radius 1.5 cells,
signed-normal angle 60° and minimum displayed size 20. Only the neighbor
distance changes to periodic minimum-image geometry.

`verification.json` records all input/source fingerprints, grouping settings,
all 21 native/periodic partitions' statistics and 105 passing translation
checks. Independent all-pairs periodic edge checks and row-permutation checks
pass at events 4, 10 and 20 (t=0.10, 0.25 and 0.50). Every native edge is
preserved; every added edge crosses a periodic cut. No sample arrays changed.

`native_groups_*.npz` and `periodic_groups_*.npz` contain labels, raw labels,
eligible rows, raw component sizes and graph edges in original sample-row
order. These are per-event partitions, not temporal labels. Labels -1 are
small components; -2 means invalid geometry. Raw output preserves all
components even when not displayed as groups. `group_counts.csv` summarizes
all events. The accompanying test record reports 27 passing focused and legacy
tests; no new GPU tests or evolution were needed.

At t=0.50, displayed groups change from 10 to 4, while raw components change
from 52 to 33. At t=0.25, one retained network contains 6251 of 6272 samples.
Connected geometric networks do not establish individual physical shocks.
The correction removes coordinate-cut dependence for the tested partitions;
it does not validate physical completeness, object identity or tracking.

See `experiments/turbulence/GROUPING.md` for method, tests, results and commands.
