# Checked display meshes for staggered four-source run

These CPU-generated display meshes reuse the original 64³ run and frozen
same-group reconstruction and approval rules. No gas evolution, shock finding,
grouping, flux measurement or energy integration was rerun here.

All 66 retained group observations across 21 events passed mesh approval.
The initial event has no detections. Unassigned samples remain gray points;
mesh approval does not make them members of a retained group.

At t=0.20 all five retained groups pass. Across the combined retained samples,
99.74% lie within 0.25 cell of the displayed mesh; the 95th-percentile distance
is 0.152 cell. The checks report no nonmanifold edges/vertices, inconsistent
shared-edge winding, or self-intersections in this final frame. Open boundaries
remain permitted: these are supported surface patches, not closed objects.

Each event has its own JSON check report and NPZ mesh. Original sample fields,
partition labels and continuation segments are retained in each NPZ so the
combined renderer can verify exact correspondence before displaying energy.
`verification.json` fingerprints the inputs, builder dependencies and outputs;
`environment.json` records the CPU display library versions. No physical
surface-topology claim or temporal mesh interpolation is made.

See `experiments/wind_bubble/FINAL_GROUP_ENERGY_ANIMATION.md` for reproduction.
The final movie is in `outputs/four_bubbles_staggered_combined_animation_n064/`.
