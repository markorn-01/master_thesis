"""Small validation-only traces; never used as compact online products."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.audit_pilot_comparison import array_difference
from experiments.turbulence.verification import state_difference


VARIABLES = ['density', 'velocity_x', 'velocity_y', 'velocity_z', 'pressure']
SIDES = ('online', 'offline_reference', 'stored_repeat')


class StepTrace:
    """Route a single compiled observer to one sequential, synchronized run."""

    def __init__(self, root):
        self.root = Path(root)/'step_trace'
        self.root.mkdir(parents=True, exist_ok=False)
        self.active = None
        self.rows = {}

    def begin(self, side):
        if side not in SIDES or side in self.rows:
            raise ValueError('Unknown or repeated trace workflow.')
        (self.root/side).mkdir()
        self.rows[side] = []
        self.active = side

    def receive(self, time, end, dt, pattern, phases, key, amplitude, hydro, driven):
        if self.active is None:
            raise ValueError('No active trace workflow.')
        values = dict(time_start=np.asarray(time), time_end=np.asarray(end), dt=np.asarray(dt),
            pattern_index=np.asarray(pattern), ou_phases=np.asarray(phases),
            driving_key=np.asarray(key), amplitude=np.asarray(amplitude),
            post_hydro=np.asarray(hydro), post_kick=np.asarray(driven))
        if (not all(np.isfinite(x).all() for x in values.values())
                or float(dt) <= 0 or float(end) <= float(time)
                or values['post_hydro'].ndim != 4
                or values['post_hydro'].shape[0] != 5
                or values['post_hydro'].shape != values['post_kick'].shape):
            raise ValueError('Invalid step trace.')
        rows = self.rows[self.active]
        if rows and float(time) != rows[-1]['time_end']:
            raise ValueError('Trace clock is discontinuous within one workflow.')
        index = len(rows)
        path = self.root/self.active/f'step_{index:04d}.npz'
        np.savez_compressed(path, **values)
        rows.append(dict(step=index, time_start=float(time), time_end=float(end),
            dt=float(dt), pattern_index=int(pattern),
            ou_sha256=hashlib.sha256(values['ou_phases'].tobytes()).hexdigest(),
            post_hydro_sha256=hashlib.sha256(values['post_hydro'].tobytes()).hexdigest(),
            post_kick_sha256=hashlib.sha256(values['post_kick'].tobytes()).hexdigest()))

    def close(self):
        for side, rows in self.rows.items():
            with (self.root/side/'steps.csv').open('w', newline='') as stream:
                names = list(rows[0]) if rows else ['step', 'time_start', 'time_end', 'dt', 'pattern_index']
                writer = csv.DictWriter(stream, fieldnames=names)
                writer.writeheader(); writer.writerows(rows)


def compare_step_traces(root, actual='online', reference='offline_reference'):
    root = Path(root)/'step_trace'
    paths = [sorted((root/side).glob('step_*.npz')) for side in (actual, reference)]
    if not paths[0] or len(paths[0]) != len(paths[1]):
        return dict(comparison_complete=False, step_counts=list(map(len, paths)),
                    reason='different_or_empty_step_sequences')
    expected = [f'step_{i:04d}.npz' for i in range(len(paths[0]))]
    if any([p.name for p in files] != expected for files in paths):
        return dict(comparison_complete=False, reason='noncontiguous_step_files')
    results = []
    for i, (a_path, b_path) in enumerate(zip(*paths)):
        with np.load(a_path) as a, np.load(b_path) as b:
            scalar = {key:array_difference(a[key], b[key], exact=key in ('pattern_index','driving_key'))
                      for key in ('time_start','time_end','dt','pattern_index','driving_key','ou_phases','amplitude')}
            results.append(dict(step=i, time_start=float(a['time_start']),
                fields=scalar,
                post_hydro=state_difference(a['post_hydro'], b['post_hydro'], VARIABLES),
                post_kick=state_difference(a['post_kick'], b['post_kick'], VARIABLES)))
    def field_status(keys, status):
        return all(row['fields'][key][status] for row in results for key in keys)
    groups = dict(schedule=('time_start','time_end','dt'), patterns=('pattern_index',),
                  driving_state=('pattern_index','driving_key','ou_phases','amplitude'))
    summary = dict(comparison_complete=True, compared_steps=len(results),
        **{f'{name}_{status}':field_status(keys,status)
           for name,keys in groups.items() for status in ('exact','passed')},
        **{f'{stage}_{status}':all(r[stage][status] for r in results)
           for stage in ('post_hydro','post_kick') for status in ('exact','passed')})
    first = {}
    for stage in (*groups, 'post_hydro', 'post_kick'):
        for status in ('exact','passed'):
            mismatch = next((r for r in results if not (
                all(r['fields'][k][status] for k in groups[stage]) if stage in groups else r[stage][status])), None)
            first[f'{stage}_first_{"nonexact" if status=="exact" else "strict_failure"}'] = (
                dict(step=mismatch['step'],time_start=mismatch['time_start']) if mismatch else None)
    return dict(summary, first_differences=first, steps=results)


def finish_trace(root, trace, stored_iterations):
    trace.close()
    independent = compare_step_traces(root)
    repeat = compare_step_traces(root, 'offline_reference','stored_repeat')
    counts = {side:len(trace.rows.get(side, [])) for side in SIDES}
    metadata_path=Path(root)/'metadata.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    maximum_dt={side:max((r['dt'] for r in trace.rows.get(side,[])),default=0.) for side in SIDES}
    report = dict(independent_workflows=independent, stored_repeat=repeat,
        step_counts=counts, stored_iteration_counts=list(map(int,stored_iterations)),
        observed_maximum_dt=maximum_dt, configured_dt_max=metadata.get('dt_max'),
        stored_trace_counts_match_iterations=(counts['offline_reference']==int(stored_iterations[0])
            and counts['stored_repeat']==int(stored_iterations[1])),
        scope='Instrumented validation only; recording can change compilation. Not a performance run or proof of an uninstrumented compiler cause.')
    (Path(root)/'step_trace_comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    hashes = {str(p.relative_to(trace.root)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in trace.root.rglob('*') if p.is_file()}
    (trace.root/'manifest.json').write_text(json.dumps(dict(validation_only=True,files_sha256=hashes),indent=2)+'\n')
    return report
