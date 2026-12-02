"""Read back schema-5 wind/turbulence products and reference tracking.

No gas evolution, new detections, source ownership or matching-rule changes.
The saved online partitions/IDs define the figures; replay verifies them.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_cadence_tracking import evidence_path
from experiments.turbulence.animate_spatial import periodic_slab_mask
from experiments.turbulence.animate_tracked_run import bind_segments
from experiments.turbulence.audit_pilot_comparison import compare_saved
from experiments.turbulence.check_periodic_streaming import reproduction_difference
from experiments.turbulence.group_periodic import sorted_edges
from experiments.turbulence.review_evolution import read_table
from experiments.turbulence.tracking_products import GROUP_FIELDS, load_delta
from experiments.turbulence.wind_integration import WindStreamingShockHistory, validate_wind_catalog
from experiments.wind_bubble.run_online_bubble import distribution, MACH_EDGES, DENSITY_EDGES


def validate_source_ledger(path, metadata, times, initial_mass):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(times):
        raise ValueError('Source ledger event count differs from the flow.')
    start = metadata['wind_start']; rate = metadata['discrete_mass_rate']
    power = metadata['prescribed_discrete_mechanical_power']
    expected_mass = []
    for row, time in zip(rows, times):
        duration = max(0., float(time)-start)
        if (float(row['time']) != time or row['source_active'] not in ('True', 'False')
                or (row['source_active'] == 'True') != (time >= start)):
            raise ValueError('Source ledger time or activation differs from the solver gate.')
        expected = [duration, initial_mass+rate*duration, power*duration]
        actual = [float(row[k]) for k in ('active_duration', 'expected_mass',
                                         'prescribed_accumulated_mechanical_input')]
        if not np.array_equal(actual, expected):
            raise ValueError('Source ledger differs from its prescribed discrete budget.')
        expected_mass.append(expected[1])
    return np.asarray(expected_mass)


def review(root):
    root = Path(root)
    metadata = json.loads((root/'metadata.json').read_text())
    recorded = json.loads((root/'equivalence.json').read_text())
    tracking = json.loads((root/'tracking_equivalence.json').read_text())
    checks = json.loads((root/'checks.json').read_text())
    if (metadata.get('status') != 'complete' or not metadata.get('winds') or metadata.get('mhd')
            or not metadata.get('periodic_analysis') or metadata.get('catalog_schema') != 5
            or not metadata.get('group_tracking_enabled')
            or not all(r.get('passed') for r in (recorded, tracking, checks))):
        raise ValueError('Require a completed, accepted periodic single-wind tracking pilot.')
    fingerprints = {}
    for mapping in (metadata['source_sha256'], tracking['source_sha256'], tracking['input_sha256']):
        for name, sha in mapping.items():
            path = evidence_path(name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError('Recorded evidence differs: '+str(path))
            fingerprints[str(path)] = sha
    primary = compare_saved(root)
    if not primary['summary']['saved_products_pass_strict_policy']:
        raise ValueError('Copied primary products fail the unchanged comparison policy.')
    flow = read_table(root/'online/flow_history.csv'); shocks = read_table(root/'online/history.csv')
    times = flow['time']; start = float(metadata['wind_start'])
    if (len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.array_equal(times, shocks['time'])):
        raise ValueError('Invalid or different source/flow/shock event times.')
    for key in ('requested_times', 'actual_times'):
        if np.shape(metadata[key]) != times.shape:
            raise ValueError('Missing source/flow events.')
        np.testing.assert_allclose(metadata[key], times, rtol=0, atol=1e-6)
    if (not all(np.isfinite(v).all() for v in flow.values())
            or any(np.any(flow[k] <= 0) for k in ('mass', 'density_min', 'pressure_min', 'internal_energy'))
            or any(np.any(flow[k] < 0) for k in ('kinetic_energy', 'velocity_rms', 'rms_local_mach'))
            or np.any(flow['density_min'] > flow['density_max']) or np.any(flow['pressure_min'] > flow['pressure_max'])):
        raise ValueError('Invalid or nonpositive gas history.')
    expected_mass = validate_source_ledger(root/'source_history.csv', metadata, times, flow['mass'][0])
    mass_error = float(np.max(np.abs(flow['mass']-expected_mass)/flow['mass'][0]))
    if mass_error > 1e-5:
        raise ValueError('Mass including prescribed injection fails the existing health bound.')
    n = metadata['num_cells']; dx = 1./n; radius = float(metadata['injection_radius'])
    position = np.asarray(metadata['wind_position'])
    axis = (np.arange(n)+.5)*dx
    centers = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)
    injection_count = int((np.linalg.norm(centers-position, axis=-1) <= radius-dx/2).sum())
    expected_rate = metadata['wind_mass_parameter']*injection_count*dx**3/(4*np.pi*radius**3/3)
    if injection_count != metadata['injection_cell_count'] or not np.isclose(
            expected_rate, metadata['discrete_mass_rate'], rtol=1e-14, atol=0):
        raise ValueError('Recorded source budget differs from its actual cell mask.')
    np.testing.assert_allclose(.5*metadata['wind_terminal_velocity']**2*expected_rate,
                               metadata['prescribed_discrete_mechanical_power'], rtol=1e-14, atol=0)
    for prefix in ('surfaces', 'slice', 'histograms'):
        if sorted((root/'online').glob(prefix+'_*.npz')) != [root/'online'/f'{prefix}_{i:04d}.npz' for i in range(len(times))]:
            raise ValueError('Missing or duplicated spatial event files: '+prefix)

    stream = WindStreamingShockHistory(support_backend='reference')
    frames = []; rows = []; relationships = []; accounting = []; quality = []
    exact = 0; roundoff = 0.
    for i, time in enumerate(times):
        surface_path = root/'online'/f'surfaces_{i:04d}.npz'
        with np.load(surface_path, allow_pickle=False) as archive:
            catalog = {k:archive[k].copy() for k in archive.files}
        box, shape, spacing = validate_wind_catalog(catalog)
        if (not np.array_equal(shape, [n]*3) or spacing != dx or not np.array_equal(box, [1.]*3)
                or float(catalog['time']) != time or float(catalog['injection_radius']) != radius
                or not np.array_equal(catalog['source_positions'], position[None,:])
                or not np.array_equal(catalog['source_start_times'], [start])):
            raise ValueError('Event wind/grid geometry differs from the run metadata.')
        selected = len(catalog['positions']); total = shocks['surface_cells_all'][i]
        if (total < selected or total != int(total) or selected != shocks['surface_cells_outside_injection'][i]
                or (time < start and total != selected)):
            raise ValueError('Invalid pre/post-activation sample accounting.')
        for key, actual in (('sample_positions_unknown', (~catalog['sample_positions_valid']).sum()),
                            ('upstream_inside_any_source', catalog['upstream_inside_any_source'].sum()),
                            ('downstream_inside_any_source', catalog['downstream_inside_any_source'].sum())):
            if shocks[key][i] != actual:
                raise ValueError('Sampling-quality history differs from catalog: '+key)
        histogram_path = root/'online'/f'histograms_{i:04d}.npz'
        with np.load(histogram_path, allow_pickle=False) as histogram:
            if float(histogram['time']) != time:
                raise ValueError('Histogram time differs from the flow.')
            for name, edges, values in (('mach', MACH_EDGES, catalog['mach']),
                                        ('density_jump', DENSITY_EDGES, catalog['density_jump'])):
                counts, stats = distribution(values, edges)
                np.testing.assert_array_equal(histogram[name+'_edges'], edges)
                np.testing.assert_array_equal(histogram[name+'_counts'], counts)
                for key, value in stats.items():
                    np.testing.assert_allclose(shocks[name+'_'+key][i], value, rtol=1e-6, atol=1e-8, equal_nan=True)
        slice_path = root/'online'/f'slice_{i:04d}.npz'
        with np.load(slice_path, allow_pickle=False) as archive:
            density = archive['density'].copy(); pressure = archive['pressure'].copy(); z = float(archive['z_coordinate'])
            if (float(archive['time']) != time or float(archive['grid_spacing']) != dx
                    or z != (n//2+.5)*dx or density.shape != (n,n) or pressure.shape != (n,n)
                    or not np.isfinite(density).all() or not np.isfinite(pressure).all()
                    or np.any(density <= 0) or np.any(pressure <= 0)):
                raise ValueError('Invalid or mismatching density/pressure slice.')
        reproduced = stream.push(catalog); partition = reproduced.pop('partition')
        saved = load_delta(root/'online/tracking', i)
        for key in reproduced.keys()-{'adjacent_records'}:
            if reproduced[key] != saved[key]:
                raise ValueError(f'Wind tracking {key} differs at event {i}.')
        roundoff = max(roundoff, reproduction_difference(reproduced['adjacent_records'], saved['adjacent_records']))
        exact += reproduced == saved
        with np.load(root/'online/tracking'/f'partition_{i:04d}.npz', allow_pickle=False) as archive:
            if set(archive.files) != set(partition)|{'time'} or float(archive['time']) != time:
                raise ValueError('Invalid tracking partition schema or time.')
            for key, value in partition.items():
                a,b = (sorted_edges(value), sorted_edges(archive[key])) if key == 'edges' else (value, archive[key])
                np.testing.assert_array_equal(a,b)
        frame = dict(time=float(time), positions=catalog['positions'], box=box, dx=dx, z=z,
                     density=density, pressure=pressure, active=bool(catalog['source_active'][0]),
                     slab=periodic_slab_mask(catalog['positions'], z, box[2], .5*dx),
                     surface_path=surface_path, slice_path=slice_path)
        frame['segment_ids'] = bind_segments(frame, saved, partition['labels'], i)
        frames.append(frame); rows.extend(saved['group_statistics'])
        relationships.extend(saved['relationships']); accounting.append(saved['accounting'])
        quality.append(dict(event=i, time=float(time), active=frame['active'], detected=int(total),
                            selected=selected, excluded=int(total)-selected,
                            unknown_positions=int((~catalog['sample_positions_valid']).sum()),
                            upstream_inside=int(catalog['upstream_inside_any_source'].sum()),
                            downstream_inside=int(catalog['downstream_inside_any_source'].sum())))
        for path in (surface_path, slice_path, histogram_path):
            fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if stream.finish() != json.loads((root/'online/tracking/finish.json').read_text()):
        raise ValueError('Final wind tracking counters differ.')
    with (root/'online/tracking/group_history.csv').open() as file:
        expected = [{k:'' if r[k] is None else str(r[k]) for k in GROUP_FIELDS} for r in rows]
        if list(csv.DictReader(file)) != expected:
            raise ValueError('Tracking CSV differs from saved event observations.')
    segments = defaultdict(list)
    for row in rows: segments[row['segment_id']].append(row)
    longest = max(segments.values(), key=lambda rs:rs[-1]['time']-rs[0]['time'], default=[])
    summary = dict(review_passed=True, num_cells=n, events=len(times), wind_start=start,
                   source_geometry_and_activation_passed=True, histogram_accounting_passed=True,
                   primary_fields_checked=len(primary['comparisons']),
                   primary_fields_exact=sum(r['exact'] for r in primary['comparisons']),
                   local_tracking_records_exact=exact, local_tracking_decisions_and_statistics_exact=True,
                   local_candidate_score_max_absolute_difference=roundoff, reproduction_score_atol=1e-12,
                   group_observations=len(rows), segments=len(segments),
                   single_observation_segments=sum(len(rs)==1 for rs in segments.values()),
                   segments_with_continuation=sum(len(rs)>1 for rs in segments.values()),
                   relationship_counts=dict(Counter(r['status']+':'+r['kind'] for r in relationships)),
                   longest_segment=None if not longest else dict(label=longest[0]['segment_label'],
                       observations=len(longest), start=longest[0]['time'], end=longest[-1]['time']),
                   final_accounting=accounting[-1], sampling_quality=quality,
                   mass_expected_injection_max_relative_error=mass_error,
                   expected_final_mass=float(expected_mass[-1]), measured_final_mass=float(flow['mass'][-1]),
                   final_mach_median=float(shocks['mach_median'][-1]),
                   final_density_jump_median=float(shocks['density_jump_median'][-1]),
                   recorded_final_state_exact=recorded['final_gas_state_exact'],
                   final_state_independently_rechecked=False, physical_identity_established=False,
                   source_ownership_established=False, energy_integration=False,
                   checked_fingerprints=len(fingerprints), input_sha256=fingerprints,
                   scope='Copied products, prescribed source geometry/mass accounting and reference-model replay. Not full-trajectory, physical identity, wind ownership, stationarity or energy-budget validation.')
    for path in (root/'metadata.json', root/'checks.json', root/'equivalence.json',
                 root/'source_history.csv', root/'tracking_equivalence.json'):
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary['review_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(metadata=metadata, frames=frames, rows=rows, relationships=relationships,
                accounting=accounting, flow=flow, shocks=shocks, expected_mass=expected_mass, summary=summary)


def render_overview(data, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13,9))
    time = data['flow']['time']; start = data['metadata']['wind_start']; shocks = data['shocks']
    axes[0,0].plot(time, shocks['surface_cells_all'], label='All detections')
    axes[0,0].plot(time, shocks['surface_cells_outside_injection'], '--', label='Outside active injection sphere')
    axes[0,0].set(title='Detected surface samples', ylabel='Sample count'); axes[0,0].legend(fontsize=9)
    axes[0,1].step(time, [r['retained_groups'] for r in data['accounting']], where='mid')
    axes[0,1].set(title='Current retained groups', ylabel='Geometric group count')
    axes[1,0].plot(time, data['flow']['mass'], label='Measured box mass')
    axes[1,0].plot(time, data['expected_mass'], '--', label='Initial mass + prescribed injection')
    axes[1,0].set(title='Mass including source input', ylabel='Mass (code units)'); axes[1,0].legend(fontsize=9)
    quality = data['summary']['sampling_quality']
    for key, label in (('upstream_inside','Upstream inside source'), ('downstream_inside','Downstream inside source')):
        axes[1,1].plot(time, [r[key] for r in quality], label=label)
    axes[1,1].set(title='Flagged endpoint samples', ylabel='Selected-sample count'); axes[1,1].legend(fontsize=9)
    for ax in axes.flat:
        ax.axvline(start, ls=':', c='#c65d00', label='Wind enabled')
        ax.set_xlim(time[0],time[-1]); ax.set_xlabel('Actual simulation time'); ax.grid(alpha=.22)
    fig.suptitle(f"Single wind in turbulence | {data['metadata']['num_cells']}³ | wind enabled at t={start:g}", fontsize=15)
    fig.text(.07,.025,'Dotted line: prescribed source activation. Source overlap is an endpoint-quality flag, not source ownership.\n'
             'Groups are geometric segments; these plots do not establish physical identities, stationarity or energy budgets.', fontsize=10)
    fig.tight_layout(rect=(0,.08,1,.95)); fig.savefig(path,dpi=160); plt.close(fig)


def run(args):
    data = review(args.run_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    render_overview(data, args.output_dir/'wind_pilot_overview.png')
    (args.output_dir/'local_review.json').write_text(json.dumps(data['summary'], indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in data['summary'].items() if k not in
                      ('input_sha256','review_source_sha256','sampling_quality')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    run(parser.parse_args())
