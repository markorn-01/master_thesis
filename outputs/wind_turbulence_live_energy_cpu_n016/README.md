# Live energy: coarse 16³ CPU wiring smoke

An actual 16³ CPU hydro run with nine events over 0–0.10, wind activation 0.05
and injection radius 0.125. Strict primary/final-state checks, driving carry,
tracking and energy replay pass; 458 primary fields and eight retained group
observations are compared. Final gas and driving state are exact.

There are no accepted continuation intervals at this cadence. The initialized
zero energy ledgers therefore test writing and replay but do not validate a
nonzero live integral. This limitation motivated the denser 33-event control,
which includes 19 usable energy intervals and one accepted combination.

The maximum relative prescribed-mass-budget error is 1.37091e-6, within the
existing 1e-5 health bound. No physical or performance validation is claimed.

See [the dense result](../wind_turbulence_live_energy_cpu_n016_dense33/README.md)
and [LIVE_ENERGY.md](../../experiments/turbulence/LIVE_ENERGY.md).
