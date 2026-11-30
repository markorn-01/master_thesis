"""NumPy-only audit of source activation and prescribed integrated budgets."""
import numpy as np


def activation_plan(starts, weighted, t_end, requested_times):
    count = len(weighted['discrete_mass_rates'])
    values = np.zeros(count) if starts is None else np.asarray(starts, dtype=float)
    if (values.shape != (count,) or not np.isfinite(values).all()
            or (values < 0).any() or (values >= t_end).any()):
        raise ValueError(f'Require {count} finite source start times in [0, t-end).')
    durations = t_end-values
    times = np.asarray(requested_times)
    event_starts = values.astype(times.dtype) if np.issubdtype(times.dtype, np.floating) else values
    return dict(source_start_times=values.tolist(), source_active_durations=durations.tolist(),
                prescribed_integrated_mass=(durations*np.asarray(weighted['discrete_mass_rates'])).tolist(),
                prescribed_integrated_mechanical_energy=(durations*np.asarray(weighted['discrete_energy_rates'])).tolist(),
                source_active_at_requested_times=(times[:, None] >= event_starts).tolist(),
                activation_convention='Source active on [start, t-end]; starts are absolute simulation times. '
                    'A state recorded exactly at a start precedes any injection by that newly active source.',
                time_integrated_budget_scope='Prescribed coefficients times active duration, not measured net gas-energy deposition.')
