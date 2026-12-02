# Copied live-energy GPU result: local verification passed

Input: `outputs/wind_turbulence_live_energy_iwr_n032/`. The review evolves no
gas and preserves the original GPU reports. Known `/export/home/mngo/master_thesis/`
path prefixes are resolved to the local checkout solely for fingerprint checks.

## Verified locally

- All copied source/product fingerprints match recorded evidence.
- All 2,902 online/offline primary fields are exact.
- Source geometry, activation and the prescribed mass ledger pass; the maximum
  relative mass error is 1.19209e-7 under the unchanged 1e-5 health bound.
- Tracking partitions, decisions and group statistics reproduce exactly.
  57/61 full tracking records are exact on this CPU. Four records have only
  candidate-score roundoff, at most 3.55271e-15 under the existing 1e-12 bound.
- All 101 energy observation rows match offline replay exactly, and fresh local
  power/energy calculation reproduces them exactly. CSV readback passes.
- Independent batch checks confirm 58 usable-surface intervals, 23 strict
  intervals and three accepted combinations. Fifteen distance-specific
  relationships carry no energy.
- Nineteen focused tests passed, including three new controls for metadata
  provenance/policy, evidence tampering and read-only fingerprint validation.

There are 43 segment ledgers: 14 have measured continuation intervals and 29
have only one observation. At the final event:

| Segment | Observed time | Accumulated measured energy | Strict energy | Usable included time | Strict included time |
| --- | --- | ---: | ---: | ---: | ---: |
| T35 | 0.125–0.375 | 0.91087393 | 0.09634578 | 100% | 12.5% |
| T42 | First observation at 0.375 | 0 (initialization) | 0 (initialization) | Undefined | Undefined |

T35 has 99.8896% integrated usable estimated-area coverage. Its smaller strict
integral reflects fewer included intervals, not a second simulation or physical
energy loss. T42 has no measured interval yet. Its initialized zero does not
establish zero physical dissipation before detection.

## Figure

![Checked live group power, accumulated measured energy and included time](live_group_energy.png)

Top: instantaneous group power, with open points for partial measurements.
Middle: usable-surface and strict energy curves; lines join included adjacent
intervals only. Bottom: included duration / observed segment duration.
The orange line marks wind activation. Colors preserve the original T IDs;
colors can repeat. The PNG was visually inspected.

T35 predates wind activation. Its heating includes the background network and
cannot be labeled wind-only energy. These results validate copied products and
numerical bookkeeping, not physical identity, shock completeness, time-cadence
convergence or a conserved gas-energy budget. The GPU-reported final-state
equality is preserved, but full final arrays are not available for an independent
local full-state comparison.

`local_review.json` records checks, scope and fingerprints.
`segment_energy_summary.json` preserves terminal ledgers, including ended
parents. The input reports and raw data remain unchanged apart from the added
descriptive README.

```sh
python -m experiments.turbulence.review_live_energy \
  outputs/wind_turbulence_live_energy_iwr_n032 \
  --output-dir NEW_LOCAL_REVIEW_DIRECTORY
```
