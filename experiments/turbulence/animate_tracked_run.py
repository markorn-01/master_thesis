"""Visualize saved in-simulation periodic tracking records and their samples.

Postprocessing only. The saved online partitions and IDs define the display;
the readback review reproduces them before rendering. No new associations,
surface reconstruction, gas evolution or energy measurements are added.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_cadence_tracking import available_branches
from experiments.turbulence.animate_segment_history import segment_color, visible_history
from experiments.turbulence.animate_spatial import load_events
from experiments.turbulence.build_segment_history import sample_segment_ids
from experiments.turbulence.review_tracked_run import review
from experiments.turbulence.tracking_products import load_delta


def bind_segments(frame, delta, labels, index):
    """Preserve source-row order and account for every colored/gray sample."""
    labels = np.asarray(labels)
    if (delta['event'] != index or delta['time'] != frame['time']
            or labels.shape != (len(frame['positions']),) or labels.dtype.kind not in 'iu'):
        raise ValueError('Tracking partition must match this spatial event and its source rows.')
    ids = sample_segment_ids(labels, delta['nodes'])
    counts = delta['accounting']
    if (counts['detected_samples'] != len(ids)
            or counts['retained_samples'] != int((ids >= 0).sum())
            or counts['unretained_samples'] != int((ids < 0).sum())
            or counts['retained_groups'] != len(delta['nodes'])):
        raise ValueError('Tracking population differs from the displayed samples.')
    if len(delta['group_statistics']) != len(delta['nodes']):
        raise ValueError('Missing group statistics.')
    for row in delta['group_statistics']:
        if (row['event'] != index or row['time'] != frame['time']
                or not any(n['group'] == row['group'] and n['segment_id'] == row['segment_id'] for n in delta['nodes'])
                or int((labels == row['group']).sum()) != row['surface_samples']):
            raise ValueError('Group statistics do not describe the displayed source rows.')
    return ids


def frame_accounting(frame, rows, relationships, index):
    history = visible_history(rows, index)
    return dict(event=index, time=frame['time'], displayed_samples=len(frame['positions']),
        retained_samples=int((frame['segment_ids'] >= 0).sum()),
        gray_samples=int((frame['segment_ids'] < 0).sum()),
        slab_samples=int(frame['slab'].sum()),
        current_groups=sum(r['event'] == index for r in rows),
        visible_history_observations=sum(map(len, history.values())),
        available_shared_combinations=len(available_branches(relationships, index)))


def load_tracked_events(root):
    root = Path(root)
    _, _, rows, _, _, checked = review(root)
    frames, _, _, health = load_events(root)
    relationships = []
    for index, frame in enumerate(frames):
        delta = load_delta(root/'online/tracking', index)
        with np.load(root/'online/tracking'/f'partition_{index:04d}.npz', allow_pickle=False) as archive:
            frame['segment_ids'] = bind_segments(frame, delta, archive['labels'], index)
        relationships.extend(delta['relationships'])
    return frames, rows, relationships, checked, health


def render(root, output, *, fps=2):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be finite and positive.')
    frames, rows, relationships, checked, health = load_tracked_events(root)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm

    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(2, 2, left=.07, right=.97, top=.80, bottom=.22,
        hspace=.55, wspace=.25, height_ratios=(1.35, 1))
    cloud = fig.add_subplot(grid[0, 0], projection='3d')
    plane = fig.add_subplot(grid[0, 1])
    count_ax = fig.add_subplot(grid[1, 0]); mach_ax = fig.add_subplot(grid[1, 1])
    title = fig.suptitle('', y=.97, fontsize=16)
    fig.text(.5, .925, f"{health['num_cells']}³ periodic hydro | saved online tracking | same T color in geometry and histories",
        ha='center', fontsize=11)
    branch_text = fig.text(.5, .88, '', ha='center', fontsize=10, color='#8b3c18')
    info = fig.text(.07, .16, '', fontsize=10, va='top')
    fig.text(.07, .045, 'T labels identify accepted geometric segments, not established physical shock identities. Gray: samples outside retained groups.\n'
        'Right: XY density slice with samples within ±0.5 cell, not an all-z projection. Curves use the complete 3D groups.\n'
        'Combinations start new IDs; unsupported gaps are not bridged. Mach bands show 16–84% sample ranges, not uncertainty or area weights.\n'
        'Fixed camera, axes and color limits. Points are original detections; no smoothing or interpolation between saved events.', fontsize=9, color='#455260')
    box = frames[0]['box']; z = frames[0]['z']
    low = min(float(f['density'].min()) for f in frames)
    high = max(float(f['density'].max()) for f in frames)
    image = plane.imshow(frames[0]['density'].T, origin='lower', extent=(0, box[0], 0, box[1]),
        cmap='Greys', norm=LogNorm(low, max(high, low*1.01)), interpolation='nearest')
    fig.colorbar(image, ax=plane, orientation='horizontal', pad=.15, fraction=.05, label='Gas density | fixed logarithmic scale')
    plane.set(xlim=(0, box[0]), ylim=(0, box[1]), xlabel='x', ylabel='y',
        title=f'XY density slice at z={z:.4f} | nearby shock samples')
    plane.set_aspect('equal')
    overlay = [None]
    maximum_count = max((r['surface_samples'] for r in rows), default=20)
    maximum_mach = max((r['mach_p84'] for r in rows if r['mach_p84'] is not None), default=1.)
    accounting = [frame_accounting(f, rows, relationships, i) for i, f in enumerate(frames)]

    def update(index):
        frame = frames[index]; ids = frame['segment_ids']
        colors = np.asarray([segment_color(int(s)) for s in ids]).reshape(-1, 3)
        cloud.clear()
        cloud.scatter(*frame['positions'].T, c=colors, s=3, alpha=.72, linewidths=0, depthshade=False)
        cloud.set(xlim=(0, box[0]), ylim=(0, box[1]), zlim=(0, box[2]), xlabel='x', ylabel='y', zlabel='z',
            title='3D detected surface samples | persistent T colors')
        cloud.view_init(elev=24, azim=35); cloud.set_box_aspect(box.copy())
        if not len(ids):
            cloud.text2D(.1, .9, 'No detected surface samples', transform=cloud.transAxes, color='0.4')
        image.set_data(frame['density'].T)
        if overlay[0] is not None:
            overlay[0].remove()
        mask = frame['slab']
        overlay[0] = plane.scatter(*frame['positions'][mask, :2].T, c=colors[mask], s=15,
            edgecolors='white', linewidths=.25)
        for ax in (count_ax, mach_ax):
            ax.clear(); ax.set_xlim(frames[0]['time'], frames[-1]['time']); ax.grid(alpha=.22)
            ax.axvline(frame['time'], color='0.4', lw=.8)
            ax.set_xlabel('Actual simulation time')
        count_ax.set(yscale='log', ylim=(10, max(30, maximum_count*1.15)), ylabel='Surface samples (log scale)',
            title='Sample count per segment | complete 3D groups')
        mach_ax.set(ylim=(0, maximum_mach*1.1), ylabel='Shock Mach number',
            title='Median Mach | shaded 16–84% sample range')
        for segment, observations in visible_history(rows, index).items():
            x = [r['time'] for r in observations]; color = segment_color(segment)
            count_ax.plot(x, [r['surface_samples'] for r in observations], '-o', color=color, ms=2.5, lw=1.5)
            values = [[np.nan if r[k] is None else r[k] for r in observations]
                for k in ('median_mach', 'mach_p16', 'mach_p84')]
            mach_ax.plot(x, values[0], '-o', color=color, ms=2.5, lw=1.5)
            mach_ax.fill_between(x, values[1], values[2], color=color, alpha=.10)
            if len(x) == 1:
                mach_ax.vlines(x, values[1], values[2], color=color, alpha=.3, lw=.8)
        current = [r for r in rows if r['event'] == index]
        # Label the largest few for orientation; every point/curve remains shown.
        for row in sorted(current, key=lambda r:r['surface_samples'], reverse=True)[:3]:
            count_ax.annotate(row['segment_label'], (row['time'], row['surface_samples']),
                xytext=(-5, 5), textcoords='offset points', ha='right', fontsize=8,
                color=segment_color(row['segment_id']), bbox=dict(fc='white', ec='none', alpha=.7, pad=.5))
        branches = available_branches(relationships, index)
        if branches:
            latest = max(r['available_event'] for r in branches)
            newest = [r for r in branches if r['available_event'] == latest]
            equations = ['+'.join(f'T{s:02d}' for s in r['parent_segments'])+' → '+
                '+'.join(f'T{s:02d}' for s in r['child_segments']) for r in newest]
            branch_text.set_text(f"Latest shared combination at t={newest[0]['available_time']:.5f}: "+'; '.join(equations)+' | new child IDs')
        else:
            branch_text.set_text('No shared geometric combination available yet')
        a = accounting[index]
        info.set_text(f"Detected: {a['displayed_samples']:,} | grouped: {a['retained_samples']:,} | gray: {a['gray_samples']:,} | nearby slice samples: {a['slab_samples']:,}\n"
            f"Current groups: {a['current_groups']} | observed group measurements so far: {a['visible_history_observations']}\n"
            'Only accepted one-to-one continuations carry the same T label forward.')
        title.set_text(f"Online turbulence tracking | t={frame['time']:.5f} | event {index+1}/{len(frames)}")
        return []

    movie = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=False, repeat=True)
    movie.save(output/'online_tracking_evolution.gif', writer=PillowWriter(fps=fps), dpi=100)
    preview_indices = sorted({0, len(frames)//2, len(frames)-1,
        *[r['available_event'] for r in relationships if r['status'] == 'shared' and r['kind'] != 'continuation']})
    for index in preview_indices:
        update(index); fig.savefig(output/f'preview_{index:04d}.png', dpi=120)
    plt.close(fig)
    from PIL import Image
    with Image.open(output/'online_tracking_evolution.gif') as gif:
        if gif.n_frames != len(frames):
            raise AssertionError('GIF omitted analysis events.')
        size = gif.size; durations = []
        for index in range(gif.n_frames):
            gif.seek(index); gif.load(); durations.append(gif.info.get('duration', 0))
    if any(not np.array_equal(f['box'], box) for f in frames):
        raise AssertionError('Rendering changed the periodic box.')
    inputs = dict(checked['input_sha256'])
    for frame in frames:
        for key in ('slice_path', 'surface_path'):
            path = frame[key]; inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = [Path('experiments/turbulence')/(name+'.py') for name in (
        'animate_tracked_run', 'review_tracked_run', 'animate_spatial', 'animate_segment_history',
        'animate_cadence_tracking', 'build_segment_history')]
    report = dict(render_passed=True, events=len(frames), decoded_frames=len(frames), frame_size=list(size),
        fps=fps, duration_seconds=sum(durations)/1000, preview_events=preview_indices,
        all_surface_samples_displayed=True, slice_halfwidth_cells=.5, frame_accounting=accounting,
        matching_rules_changed=False, energy_integration=False, physical_identity_established=False,
        checked_run_review={k:v for k,v in checked.items() if k not in ('input_sha256', 'review_source_sha256')},
        input_sha256=inputs, source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        scope='Visualization of checked online geometric tracking; full-sequence axis limits, progressively revealed histories. No physical-identity, stationarity or cost validation.')
    (output/'render_verification.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('render_passed', 'events', 'decoded_frames', 'duration_seconds')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=2)
    args = parser.parse_args()
    render(args.run_dir, args.output_dir, fps=args.fps)
