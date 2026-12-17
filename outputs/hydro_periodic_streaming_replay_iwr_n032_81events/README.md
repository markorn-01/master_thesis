# Independent incremental periodic tracking replay

The existing warmer 32³ GPU catalogs were processed one at a time in a fresh
local Python process. No new hydro simulation or batch reference was used by
the replay. A separate checker loaded references only after replay completed.

`equivalence.json` passes:

- All 81 periodic partitions reproduce.
- All 144 graph observations and group-statistic rows are exact.
- The same 54 segment IDs and all 108 graph relationships reproduce.
- Shared continuations: 90; shared combinations: 3; gate-specific links: 15.
- All 160 adjacent gate decisions reproduce. Of the full matcher records,
  154 are exact and six have numeric differences no larger than about 3.56e-15.
  Original acceptance/tie rules are unchanged.

The tracker retains one owned geometry catalog between events and uses two
during a push. Maximum retained positions/normals/labels occupy 251,800 bytes;
the two-catalog geometry maximum is 503,440 bytes. These exclude input/output,
matcher temporaries and Python metadata and are not total RAM/GPU memory or
benchmark figures. Geometry and mappings are released on closing.

`event_NNNN.json.gz` stores each emitted delta; `partition_NNNN.npz` stores its
partition arrays. `footprint.csv` records geometry bounds, `finish.json`
records final release, and `replay.json` fingerprints the independent replay.
`equivalence.json` is the subsequent comparison result. All data needed to
reproduce the old saved-data animation's IDs and measurements are preserved.

Thirty-eight focused/legacy tests pass. No future support, relaxed matching,
physical shock identity or energy integration is added. This tracker is ready
for runner integration but is **not yet called inside the turbulence run**.
See [PERIODIC_STREAMING.md](../../experiments/turbulence/PERIODIC_STREAMING.md)
for the contract, checks and reproduction commands.
