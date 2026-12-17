"""Persistent-color review of checked conservative periodic segment histories."""
import argparse
import colorsys
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_groups import load_group_frames
from experiments.turbulence.build_segment_history import event_rows, sample_segment_ids


def segment_color(segment):
    """An ID's color does not depend on size rank, current frame or future IDs."""
    if segment < 0:
        return (.65, .65, .65)
    return colorsys.hsv_to_rgb((segment * .6180339887498949) % 1., .68, .75)


def visible_history(rows, event):
    """Never show future measurements, zero-fill a gap, or join different IDs."""
    result = {}
    for row in rows:
        if row['event'] <= event:
            result.setdefault(row['segment_id'], []).append(row)
    return result


def load_history(root, groups, history):
    frames, _ = load_group_frames(root, groups)
    history = Path(history)
    report = json.loads((history/'verification.json').read_text())
    if not report['passed'] or report['events'] != len(frames):
        raise ValueError('Require successful segment history for this schedule.')
    for kind in ('input_sha256', 'source_sha256', 'output_sha256'):
        for name, expected in report[kind].items():
            path = history/name if kind == 'output_sha256' else Path(name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('Segment evidence changed: '+str(path))
    graph = json.loads((history/'graph.json').read_text())
    rows = json.loads((history/'group_history.json').read_text())
    relationships = json.loads((history/'relationships.json').read_text())
    for i, frame in enumerate(frames):
        nodes = [n for n in graph['nodes'] if n['event'] == i]
        with np.load(frame['surface_path'], allow_pickle=False) as archive:
            catalog = {key: archive[key].copy() for key in archive.files}
        expected, _ = event_rows(catalog, frame['periodic_labels'], nodes, i)
        current = [r for r in rows if r['event'] == i]
        if len(current) != len(expected) or any(
                any(row[key] != value for key, value in source.items())
                for row, source in zip(current, expected)):
            raise ValueError('History statistics do not reproduce the original samples.')
        ids = sample_segment_ids(frame['periodic_labels'], nodes)
        with np.load(history/f'segments_{i:04d}.npz', allow_pickle=False) as archive:
            if (float(archive['time']) != frame['time']
                    or not np.array_equal(archive['group_labels'], frame['periodic_labels'])
                    or not np.array_equal(archive['sample_segment_ids'], ids)):
                raise ValueError('Segment colors do not preserve checked row membership.')
        frame['segment_ids'] = ids
    return frames, rows, relationships, report


def render(root, groups, history, output, *, fps=2):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be finite and positive.')
    frames, rows, relationships, history_report = load_history(root, groups, history)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(14, 8.5))
    grid = fig.add_gridspec(2, 2, left=.04, right=.97, top=.80, bottom=.26,
                            width_ratios=(1.1, 1), hspace=.45, wspace=.23)
    cloud = fig.add_subplot(grid[:, 0], projection='3d')
    count_ax = fig.add_subplot(grid[0, 1])
    mach_ax = fig.add_subplot(grid[1, 1])
    title = fig.suptitle('', y=.96, fontsize=17)
    fig.text(.5, .91, 'T labels follow ONLY continuations accepted at both distance gates.',
             ha='center', fontsize=12, color='#146570')
    fig.text(.5, .875, 'Geometric segments, not established physical shock identities | warmer P = 0.50 control',
             ha='center', fontsize=10, color='#455260')
    info = fig.text(.045, .185, '', fontsize=10, va='top')
    legend = [None]
    fig.text(.045, .035,
        'Same T label = accepted adjacent continuation. A new label may reflect uncertain association, not a physical birth.\n'
        'Isolated points are single observations; lines join accepted intervals only. Gray: small/invalid components.\n'
        'Counts and Mach percentiles use original surface samples, not area weights. No smoothing, interpolation or new hydro run.',
        fontsize=9, color='#455260')
    max_count = max((r['surface_samples'] for r in rows), default=1)
    max_mach = max((r['mach_p84'] for r in rows if r['mach_p84'] is not None), default=1.)
    time_limits = (frames[0]['time'], frames[-1]['time'])
    frame_accounting = []
    for i, frame in enumerate(frames):
        visible = visible_history(rows, i)
        frame_accounting.append(dict(event=i, time=frame['time'],
            current_segments=sorted(set(map(int, frame['segment_ids'][frame['segment_ids'] >= 0]))),
            displayed_samples=len(frame['positions']),
            visible_history_observations=sum(map(len, visible.values())),
            visible_relationships=sum(r['available_event'] <= i for r in relationships),
            current_gate_specific_relationships=sum(r['available_event'] == i and
                r['status'] == 'distance_specific' for r in relationships)))

    def update(index):
        frame = frames[index]
        current = [r for r in rows if r['event'] == index]
        visible = visible_history(rows, index)
        cloud.clear()
        colors = np.array([segment_color(int(s)) for s in frame['segment_ids']]).reshape(-1, 3)
        cloud.scatter(*frame['positions'].T, c=colors, s=3, alpha=.72,
                      linewidths=0, depthshade=False)
        box = frame['box']
        cloud.set(xlim=(0, box[0]), ylim=(0, box[1]), zlim=(0, box[2]),
                  xlabel='x', ylabel='y', zlabel='z', title='Detected surface samples | persistent segment colors')
        cloud.view_init(elev=24, azim=35)
        cloud.set_box_aspect(box)
        if not len(frame['positions']):
            cloud.text2D(.1, .9, 'No detected surface samples', transform=cloud.transAxes, color='0.4')
        for ax in (count_ax, mach_ax):
            ax.clear()
            ax.set_xlim(*time_limits)
            ax.grid(alpha=.22)
            ax.axvline(frame['time'], color='0.4', lw=.8)
        count_ax.set(title='Surface samples per segment', ylabel='Number of samples', ylim=(0, max_count*1.10))
        mach_ax.set(title='Mach number per segment | median and 16–84% sample range',
                    xlabel='Actual simulation time', ylabel='Mach number', ylim=(0, max_mach*1.10))
        for segment, observations in visible.items():
            color = segment_color(segment)
            times = [r['time'] for r in observations]
            count_ax.plot(times, [r['surface_samples'] for r in observations], '-o',
                          color=color, ms=3, lw=1.6)
            # Missing Mach is omitted, never assigned zero. Separate contiguous valid runs.
            valid_runs = [[]]
            for row in observations:
                if row['median_mach'] is None:
                    if valid_runs[-1]:valid_runs.append([])
                else:valid_runs[-1].append(row)
            for run in valid_runs:
                if not run:continue
                x = [r['time'] for r in run]
                mach_ax.plot(x, [r['median_mach'] for r in run], '-o', color=color, ms=3, lw=1.6)
                mach_ax.fill_between(x, [r['mach_p16'] for r in run], [r['mach_p84'] for r in run],
                                     color=color, alpha=.12)
                if len(run) == 1:
                    mach_ax.vlines(x, run[0]['mach_p16'], run[0]['mach_p84'], color=color, alpha=.4, lw=1)
        title.set_text(f"Conservative periodic segment histories | t = {frame['time']:.3f} | event {index+1}/{len(frames)}")
        gate_only = frame_accounting[index]['current_gate_specific_relationships']
        info.set_text(f"Current groups: {len(current)} | samples: {len(frame['positions']):,} | gray: {(frame['segment_ids']<0).sum():,}\n"
            f"Gate-specific connections into this event: {gate_only} (recorded, no inherited ID)\n"
            f"Accepted continuation links so far: {sum(r['inherited'] for rs in visible.values() for r in rs)}")
        if legend[0] is not None:legend[0].remove()
        handles = [Line2D([], [], marker='o', ls='', color=segment_color(r['segment_id']),
            label=f"{r['segment_label']}: {r['surface_samples']:,} samples" + (' | continued' if r['inherited'] else ' | new segment'))
            for r in current]
        if handles:
            legend[0] = fig.legend(handles=handles, loc='lower right', bbox_to_anchor=(.97, .125),
                                  ncol=2, fontsize=9, frameon=False)
        else:legend[0] = None
        return []

    animation = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=False, repeat=True)
    animation.save(output/'periodic_segment_histories.gif', writer=PillowWriter(fps=fps), dpi=110)
    for index in sorted(set([0, min(4, len(frames)-1), min(10, len(frames)-1), min(17, len(frames)-1), len(frames)-1])):
        update(index)
        fig.savefig(output/f'preview_{index:04d}.png', dpi=140)
    plt.close(fig)

    # Full timeline makes the intentionally short accepted segments easy to inspect.
    overview, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                                  gridspec_kw={'height_ratios': (1, 1, .85)})
    for segment, observations in visible_history(rows, len(frames)-1).items():
        x = [r['time'] for r in observations]
        color = segment_color(segment)
        axes[0].plot(x, [r['surface_samples'] for r in observations], '-o', color=color, ms=4)
        y = [np.nan if r['median_mach'] is None else r['median_mach'] for r in observations]
        axes[1].plot(x, y, '-o', color=color, ms=4)
        axes[2].plot(x, np.full(len(x), segment), '-o', color=color, ms=4)
    axes[0].set(ylabel='Surface samples', title='Counts and Mach histories join only shared adjacent continuations')
    axes[1].set(ylabel='Median Mach')
    axes[2].set(ylabel='Segment ID', xlabel='Actual simulation time', xlim=time_limits)
    for ax in axes:ax.grid(alpha=.22)
    overview.suptitle('Periodic turbulence: conservative segment history', fontsize=16)
    overview.text(.08, .025,
        f"{history_report['group_observations']} group observations → {history_report['segments']} geometric segments; "
        f"{history_report['inherited_observations']} accepted continuation links. "
        f"{history_report['gate_specific_relationships']} gate-specific links kept separate.\n"
        'An isolated point records one observation, not a measured lifetime or proven shock birth/death. No gap bridging.', fontsize=10)
    overview.subplots_adjust(left=.085, right=.97, top=.91, bottom=.12, hspace=.23)
    overview.savefig(output/'segment_history_overview.png', dpi=150)
    plt.close(overview)
    from PIL import Image
    durations = []
    with Image.open(output/'periodic_segment_histories.gif') as gif:
        if gif.n_frames != len(frames):raise AssertionError('GIF omitted saved events.')
        size = gif.size
        for i in range(gif.n_frames):
            gif.seek(i);gif.load();durations.append(gif.info.get('duration', 0))
    report = dict(passed=True, events=len(frames), decoded_frames=len(frames), fps=fps,
        frame_size=list(size), frame_durations_ms=durations, total_duration_ms=sum(durations),
        physical_identity_established=False, inherited_connections=history_report['inherited_observations'],
        persistent_segment_colors=True, future_measurements_displayed=False, gap_bridging=False,
        all_detected_samples_displayed=True, frame_accounting=frame_accounting,
        color_by_segment={str(s):list(segment_color(s)) for s in range(history_report['segments'])},
        fixed_camera=dict(elevation=24, azimuth=35), fixed_box=frames[0]['box'].tolist(),
        fixed_time_limits=list(time_limits), fixed_count_limits=[0, max_count*1.1], fixed_mach_limits=[0, max_mach*1.1],
        history_directory=str(history), history_verification_sha256=hashlib.sha256((Path(history)/'verification.json').read_bytes()).hexdigest(),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),)},
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Saved-data visualization of checked conservative geometric segments. No new simulation, full online tracking, delayed support, energy or physical identity validation.')
    (output/'render_metadata.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('passed', 'events', 'decoded_frames', 'total_duration_ms', 'inherited_connections')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('groups_dir', type=Path)
    parser.add_argument('history_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=2)
    args = parser.parse_args()
    render(args.run_dir, args.groups_dir, args.history_dir, args.output_dir, fps=args.fps)
