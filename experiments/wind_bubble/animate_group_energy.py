"""Checked group surfaces, power, usable-surface energy and coverage in one GIF.

Reuses saved meshes and schema-2 energy replays; never evolves gas, changes a
partition or derives energy from the display mesh. Plot curves contain only
observations available at the displayed event. Fixed axes use whole-run limits.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.wind_bubble.animate_multi_source_groups import digest, segment_palette


def energy_palette(count):
    # Reserve neutral gray for ungrouped samples rather than a named segment.
    colors = [c for c in segment_palette(28) if max(c)-min(c) > .08]
    if count > len(colors):
        raise ValueError('More segments than distinct non-gray colors.')
    return colors[:count]


def source_activity(time, starts):
    # The saved solver clock and activation comparisons use float32. An event
    # printed as 0.02 can otherwise compare below the Python float start 0.02.
    return np.asarray(time, dtype=np.float32) >= np.asarray(starts, dtype=np.float32)


def visible_rows(rows, event):
    return [r for r in rows if r['event'] <= event and r['segment_id'] is not None]


def combination_text(events, nodes, event):
    available = [e for e in events if e['available_event'] <= event
                 and e['status'] == 'shared' and e['kind'] in ('combination', 'separation')]
    if not available:
        return 'No accepted combination or separation recorded yet.'
    newest = max(e['available_event'] for e in available)
    messages = []
    for edge in available:
        if edge['available_event'] != newest:
            continue
        parent = '+'.join(f'G{nodes[n]["segment_id"]:02d}' for n in edge['parents'])
        child = '+'.join(f'G{nodes[n]["segment_id"]:02d}' for n in edge['children'])
        time = nodes[edge['children'][0]]['time']
        label = 'COMBINATION' if edge['kind'] == 'combination' else 'SEPARATION'
        if newest < event:
            label = 'Latest '+label.lower()
        messages.append(f'{label} t={time:.2f}: {parent} → {child}')
    return '\n'.join(messages)


def percent(value):
    if value is None or not np.isfinite(value):
        return '—'
    if 0 <= value < 1 and round(100*value, 2) >= 100:
        return '>99.99'
    return f'{100*value:.2f}'


def join_energy(catalog, labels, nodes, rows, event, time):
    """Require the energy table to describe exactly this original partition."""
    labels = np.asarray(labels)
    if labels.shape != (len(catalog['positions']),):
        raise ValueError('Partition/catalog length mismatch.')
    retained = {int(n['group']): n for n in nodes}
    groups = set(map(int, np.unique(labels[labels >= 0])))
    selected = [r for r in rows if r['node_id'] is not None]
    if groups != set(retained) or len(selected) != len(retained) or {r['group'] for r in selected} != groups:
        raise ValueError('Energy records must contain each retained group once.')
    if sum(r['surface_samples'] for r in rows) != len(labels):
        raise ValueError('Energy accounting omitted or duplicated samples.')
    for row in rows:
        if row['event'] != event or row['time'] != time:
            raise ValueError('Energy event/time differs from the catalog.')
        if row['surface_samples'] != int((labels == row['group']).sum()):
            raise ValueError('Energy group population differs from its partition.')
        if row['node_id'] is not None:
            node = retained[row['group']]
            if row['node_id'] != node['node_id'] or row['segment_id'] != node['segment_id']:
                raise ValueError('Energy node/segment differs from original tracking.')
            if 'cumulative_usable_surface_energy' not in row:
                raise ValueError('Schema-2 usable-surface energy is required.')
    return selected


def load_inputs(root, display, energy):
    from experiments.wind_bubble.check_adaptive_mesh_times import verify_report
    hashes = {}
    meshes = verify_report(display/'verification.json', hashes)
    tables = verify_report(display/'tables/verification.json', hashes)
    measured = verify_report(energy/'verification.json', hashes)
    verify_report(energy/'artifact_checks.json', hashes)
    paired = verify_report(energy/'comparison_checks.json', hashes)
    if not paired['online_offline_replay_all_fields_exact'] or not paired['original_strict_json_and_csv_values_exact']:
        raise ValueError('Require passing paired replays and unchanged strict records.')
    if not measured['saved_fields_exact'] or not measured['usable_surface_energy_batch_matches']:
        raise ValueError('Require exact legacy values and passing energy batch checks.')
    if Path(measured['root']).resolve() != root.resolve() or measured['side'] != 'online':
        raise ValueError('Energy replay belongs to a different run or side.')
    metadata = root/'metadata.json'
    hashes[str(metadata)] = digest(metadata)
    meta = json.loads(metadata.read_text())
    if meta['status'] != 'complete' or len(meta['source_positions']) != 4:
        raise ValueError('Require the completed four-source run.')
    times = meta['actual_times']
    if meshes['events'] != len(times) or tables['events'] != len(times) or measured['events'] != len(times):
        raise ValueError('Input event counts differ.')
    graph_path = display/'tables/graph.json'
    events_path = display/'tables/tracking_events.json'
    for path in (graph_path, events_path): hashes[str(path)] = digest(path)
    graph = json.loads(graph_path.read_text())
    events = json.loads(events_path.read_text())
    frames = []
    all_rows = []
    for i, time in enumerate(times):
        paths = [display/f'mesh_{i:04d}.npz', root/'online'/f'surfaces_{i:04d}.npz',
                 root/'online/tracking'/f'groups_{i:04d}.npz', energy/'replay'/f'event_{i:04d}.json']
        for path in paths: hashes[str(path)] = digest(path)
        with np.load(paths[0]) as a, np.load(paths[1]) as b, np.load(paths[2]) as c:
            mesh = {k: a[k].copy() for k in a.files}
            catalog = {k: b[k].copy() for k in b.files}
            labels = c['labels'].copy()
        for field in ('positions', 'normals', 'mach', 'upstream_inside_any_source', 'downstream_inside_any_source'):
            np.testing.assert_array_equal(mesh['original_'+field], catalog[field])
        np.testing.assert_array_equal(mesh['original_labels'], labels)
        if float(mesh['time']) != time or float(catalog['time']) != time:
            raise ValueError('Mesh/catalog event clock mismatch.')
        nodes = [n for n in graph['nodes'] if n['event'] == i]
        rows = json.loads(paths[3].read_text())
        selected = join_energy(catalog, labels, nodes, rows, i, time)
        for n in nodes:
            np.testing.assert_array_equal(mesh['original_segments'][labels == n['group']], n['segment_id'])
        faces = mesh['faces']
        if len(faces) and (np.ptp(mesh['vertex_groups'][faces], axis=1) != 0).any():
            raise ValueError('Display triangle crosses groups.')
        frames.append(dict(mesh=mesh, nodes=nodes, rows=selected, summary=meshes['summaries'][i]))
        all_rows.extend(selected)
    return meta, graph, events, frames, all_rows, hashes


def render(root, display, energy, output, fps=1., cutaway_z=.75):
    if output.exists() or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Use a fresh directory and positive finite FPS.')
    if not np.isfinite(cutaway_z) or not 0 < cutaway_z <= 1:
        raise ValueError('Cutaway must lie in (0, 1].')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from experiments.wind_bubble.animate_adaptive_sequence import verify_encoded_frames

    meta, graph, events, frames, rows, hashes = load_inputs(root, display, energy)
    times = np.asarray(meta['actual_times'])
    palette = energy_palette(graph['segment_count'])
    node_lookup = {n['node_id']: n for n in graph['nodes']}
    max_power = max([r['measured_power'] for r in rows if r['measured_power'] is not None]+[1e-6])*1.20
    max_energy = max([r[k] for r in rows for k in ('cumulative_usable_surface_energy', 'cumulative_measured_energy') if r[k] is not None]+[1e-6])*1.20
    output.mkdir(parents=True)
    fig = plt.figure(figsize=(17.5, 10.5), dpi=100)
    grid = fig.add_gridspec(3, 2, left=.055, right=.955, bottom=.245, top=.86,
                          width_ratios=[1.08, 1.25], wspace=.22, hspace=.43)
    view = fig.add_subplot(grid[:, 0], projection='3d')
    power_ax, energy_ax, coverage_ax = [fig.add_subplot(grid[i, 1]) for i in range(3)]
    table_ax = fig.add_axes([.045, .04, .435, .18]); table_ax.axis('off')
    title = fig.suptitle('', y=.985, fontsize=19, fontweight='bold')
    source_notes = [fig.text(.055+.23*i, .932, '', fontsize=11) for i in range(4)]
    fig.text(.055, .897, 'Fixed camera and axes | same G colors in surfaces, curves and table | all measurements in code units', fontsize=11, color='#53616b')
    quality = fig.text(.055, .232, '', fontsize=10)
    event_note = fig.text(.535, .11, '', fontsize=11, va='top', color='#9b4c0f',
                          bbox=dict(boxstyle='round,pad=.5', facecolor='#fff5e8', edgecolor='#f3d8b7'))
    fig.text(.535, .175, 'Energy: solid = usable-surface integral; dashed × = strict integral.\n'
             'Area% = current usable area; Time% = included / observed segment duration.', fontsize=10)
    fig.text(.535, .04, 'A combination starts a new integral. Parent energies stay separate.\n'
             'G labels identify geometric segments; S labels identify wind sources.\n'
             'Mesh shape is for display; energy uses the original sampled fluxes.', fontsize=10, color='#53616b')
    fig.text(.055, .012, 'Statistics use full groups, including the hidden cutaway. Gray ungrouped samples have no segment-energy curve.',
             fontsize=9, color='#53616b')
    headers = [None]*len(frames)
    visibility = []
    drawn = set()

    def update(i):
        now = times[i]; frame = frames[i]; mesh = frame['mesh']
        current = sorted(frame['rows'], key=lambda r: r['segment_id'])
        prefix = visible_rows(rows, i)
        for ax in (view, power_ax, energy_ax, coverage_ax, table_ax): ax.clear()
        table_ax.axis('off')
        mapping = {n['group']: n['segment_id'] for n in frame['nodes']}
        v, faces, groups = mesh['vertices'], mesh['faces'], mesh['vertex_groups']
        shown = faces[(v[faces, 2] <= cutaway_z).all(axis=1)]
        if len(shown):
            colors = np.asarray([palette[mapping[int(g)]] for g in groups[shown[:, 0]]])
            surface = Poly3DCollection(v[shown], facecolors=colors,
                linewidths=0, antialiased=False, shade=True, lightsource=matplotlib.colors.LightSource(315, 45))
            surface.set_edgecolor('none')
            view.add_collection3d(surface)
        p = mesh['original_positions']; labels = mesh['original_labels']; segments = mesh['original_segments']
        fallback = (p[:, 2] <= cutaway_z) & ~np.isin(labels, mesh['approved_groups'])
        for segment in np.unique(segments[fallback]):
            mask = fallback & (segments == segment)
            color = '#858585' if segment < 0 else palette[int(segment)]
            view.scatter(*p[mask].T, color=[color], s=4, depthshade=False, linewidths=0)
        active = source_activity(now, meta['source_start_times'])
        sources = np.asarray(meta['source_positions'])
        view.scatter(*sources[active].T, marker='*', color='black', s=70, depthshade=False)
        view.scatter(*sources[~active].T, marker='*', facecolors='none', edgecolors='#aaaaaa', s=65, depthshade=False)
        for j, pos in enumerate(sources): view.text(*pos, f' S{j+1}', fontsize=8, color='black' if active[j] else '#999999')
        view.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1), box_aspect=(1, 1, 1),
                 xlabel='x', ylabel='y', zlabel='z', title=f'Checked detected surfaces | z ≤ {cutaway_z:g} cutaway')
        view.view_init(25, -35)
        for segment in sorted({r['segment_id'] for r in prefix}):
            data = [r for r in prefix if r['segment_id'] == segment]
            color = palette[segment]; t = [r['time'] for r in data]
            values = [np.nan if r['measured_power'] is None else r['measured_power'] for r in data]
            power_ax.plot(t, values, '-', color=color, lw=1.5)
            for strict in (True, False):
                selected = [r for r in data if r['measured_power'] is not None and r['integration_eligible'] == strict]
                power_ax.scatter([r['time'] for r in selected], [r['measured_power'] for r in selected], s=22,
                    facecolors=[color] if strict else 'none', edgecolors=[color], zorder=4)
            for key, flag, linestyle, marker in (
                ('cumulative_usable_surface_energy', 'usable_surface_interval_valid', '-', 'o'),
                ('cumulative_measured_energy', 'interval_valid', '--', 'x')):
                selected = [r for r in data if r[key] is not None]
                energy_ax.scatter([r['time'] for r in selected], [r[key] for r in selected], color=[color],
                                  s=16 if marker == 'o' else 22, marker=marker, alpha=1 if marker == 'o' else .65)
                for previous, row in zip(data, data[1:]):
                    if row[flag]:
                        energy_ax.plot([previous['time'], row['time']], [previous[key], row[key]],
                                       color=color, ls=linestyle, lw=1.5 if linestyle == '-' else 1.)
            coverage_ax.plot(t, [np.nan if r['power_coverage_fraction'] is None else 100*r['power_coverage_fraction'] for r in data],
                             '.-', color=color, markersize=4, lw=1.2)
        for ax, key, limit in ((power_ax, 'measured_power', max_power),
                               (energy_ax, 'cumulative_usable_surface_energy', max_energy)):
            named = sorted([r for r in current if r[key] is not None and r[key] > limit*.025], key=lambda r:r[key])
            label_y = []
            for row in named:
                label_y.append(max(row[key], label_y[-1]+limit*.08 if label_y else limit*.04))
            if label_y and label_y[-1] > limit*.96:
                shift = label_y[-1]-limit*.96
                label_y = [y-shift for y in label_y]
            for row, y in zip(named, label_y):
                color = palette[row['segment_id']]
                ax.annotate(f'G{row["segment_id"]:02d}', (now, row[key]), xytext=(now+.007, y),
                    fontsize=8, color='#203039', va='center',
                    bbox=dict(boxstyle='round,pad=.12',facecolor='white',edgecolor=color,linewidth=.8),
                    arrowprops=dict(arrowstyle='-',color=color,linewidth=.7))
        for ax in (power_ax, energy_ax, coverage_ax):
            ax.set_xlim(times[0]-.003, times[-1]+.024)
            ax.axvline(now, color='#666666', lw=.8)
            ax.grid(alpha=.18)
        power_ax.set(ylim=(0, max_power), ylabel='Power', title='Instantaneous power histories | open points: partial surfaces')
        energy_ax.set(ylim=(-max_energy*.025, max_energy), ylabel='Energy', title='Accumulated measured energy | gaps: excluded intervals')
        coverage_ax.set(ylim=(-3, 105), ylabel='Usable area (%)', xlabel='Actual simulation time', title='Instantaneous measurement coverage')
        coverage_ax.axhline(100, color='#888888', lw=.7, ls=':')
        power_ax.tick_params(labelbottom=False); energy_ax.tick_params(labelbottom=False)
        cells = []
        for row in current:
            fmt = lambda value: '—' if value is None else f'{value:.3g}'
            cells.append([f'G{row["segment_id"]:02d}', f'{row["surface_samples"]:,}', fmt(row['measured_power']),
                fmt(row['cumulative_usable_surface_energy']), percent(row['power_coverage_fraction']),
                percent(row['usable_surface_time_fraction'])])
        if cells:
            table = table_ax.table(cellText=cells, colLabels=['Group', 'Samples', 'Power', 'Usable energy', 'Area%', 'Time%'],
                cellLoc='center', bbox=[0, 0, 1, 1], colWidths=[.12, .15, .16, .22, .17, .18])
            table.auto_set_font_size(False); table.set_fontsize(8.5)
            for (r, c), cell in table.get_celld().items():
                cell.set_edgecolor('#e4e8eb'); cell.set_linewidth(.5)
                if r == 0: cell.set_facecolor('#e9f2f2'); cell.set_text_props(weight='bold')
                elif c == 0:
                    color = palette[current[r-1]['segment_id']]
                    cell.set_facecolor(color)
                    cell.set_text_props(color='white' if np.dot(color, [.2126,.7152,.0722]) < .45 else '#17252d', weight='bold')
        else:
            table_ax.text(.5, .5, 'No detected group at this event.', ha='center', va='center', color='#66717a')
        title.set_text(f'Four staggered wind sources | t = {now:.2f} | event {i:02d}/{len(frames)-1:02d}')
        for j, text in enumerate(source_notes):
            text.set_text(f'S{j+1}: strength {meta["source_strengths"][j]:g} | start {meta["source_start_times"][j]:.2f} | '+('ON' if active[j] else 'waiting'))
            text.set_color('#26343c' if active[j] else '#999999')
        summary = frame['summary']
        quality.set_text(f'Mesh-approved groups: {summary["approved_groups"]}/{summary["retained_groups"]} | '
                         f'colored points: mesh fallback; gray points: ungrouped')
        event_note.set_text(combination_text(events, node_lookup, i))
        fig.canvas.draw()
        headers[i] = np.asarray(fig.canvas.buffer_rgba())[:90, :, :3].copy()
        if i not in drawn and (i % 5 == 0 or i == len(frames)-1):
            print(f'Rendered event {i}/{len(frames)-1}: t={now:.2f}', flush=True)
        drawn.add(i)

    movie = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=False)
    gif = output/'staggered_bubbles_combined.gif'
    movie.save(gif, writer=PillowWriter(fps=fps), dpi=100)
    encoded = verify_encoded_frames(gif, headers)
    branch_indices = [e['child_event'] for e in events if e['status']=='shared' and e['kind']=='combination']
    selected = sorted({0, len(frames)-1, *branch_indices, *[max(0, i-1) for i in branch_indices]})
    for i in selected:
        update(i); fig.savefig(output/f'event_{i:04d}.png', dpi=120)
    plt.close(fig)
    for i in range(len(frames)):
        visibility.append(dict(event=i, time=times[i], current_segments=[r['segment_id'] for r in frames[i]['rows']],
            visible_energy_nodes=[r['node_id'] for r in visible_rows(rows, i)],
            visible_combination_ids=[e['event_id'] for e in events if e['available_event'] <= i and e['status']=='shared' and e['kind']=='combination'],
            source_active=source_activity(times[i], meta['source_start_times']).tolist()))
    for path, expected in hashes.items():
        if digest(path) != expected: raise ValueError('Validated animation input changed: '+path)
    report = dict(passed=True, **encoded, events=len(frames), fps=fps,
        group_observations=len(rows), continuation_segments=graph['segment_count'],
        fixed_bounds=[[0, 1]]*3, camera=[25, -35], cutaway_z=cutaway_z,
        power_limit=max_power, energy_limit=max_energy, colors=[list(c) for c in palette],
        per_event_visibility=visibility, future_measurements_shown=False,
        excluded_intervals_not_connected=True, mesh_used_for_power=False,
        physical_samples_changed=False, tracking_changed=False, energy_changed=False,
        physical_ancestry_established=False, same_group_close_sheets_resolved=False,
        input_sha256=hashes, source_sha256={str(Path(__file__)):digest(__file__)},
        output_sha256={str(p):digest(p) for p in output.iterdir()})
    (output/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('passed', 'events', 'decoded_frames', 'playback_seconds', 'group_observations')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--display-dir', required=True, type=Path)
    parser.add_argument('--energy-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--fps', type=float, default=1.)
    parser.add_argument('--cutaway-z', type=float, default=.75)
    args = parser.parse_args()
    render(args.root, args.display_dir, args.energy_dir, args.output_dir, args.fps, args.cutaway_z)
