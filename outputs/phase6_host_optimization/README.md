# Host reduction checkpoint — 7 December 2026

| Saved application | Original median | Optimized median | Host speedup |
| --- | ---: | ---: | ---: |
| 32³; 73 events; 132 group observations | 6.128 s | 4.568 s | 1.34× |
| 64³; 73 events; 408 group observations | 53.735 s | 36.943 s | 1.45× |

One excluded warmup and three measured replays per version. The measurements
include host writer construction, tracking, patch power, energy, compact
writes and close. Catalog reads and result comparisons are excluded. Both
warmup and all measured pairs reproduced complete partitions, tracking records
and energy records exactly. Grouping and acceptance rules were unchanged.

The reference functions were loaded directly from Git revision
`5f9d1f74529f1256304d7f6f2039a91b1839a1ee`. Each JSON report records both
source versions, run path, timings, machine and interpreter. No duplicate
simulation catalogs or temporary replay products are retained here.

**Scope:** local CPU host replay. This does not measure hydrodynamics, device
transfers, full GPU workflow speedup, or 256³ memory/performance. The previous
GPU benchmark remains historical evidence and has not been overwritten.

Implementation, pseudocode and GPU memory/benchmark commands:
`experiments/turbulence/HOST_OPTIMIZATION.md`.
