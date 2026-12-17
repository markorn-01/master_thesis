"""Spatial review of the checked 81-event cadence graph, without new matching."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.astrolink.surface_history import HistorySettings
from experiments.turbulence.animate_groups import load_group_frames
from experiments.turbulence.animate_segment_history import segment_color, visible_history
from experiments.turbulence.build_segment_history import checked_graph, event_rows, sample_segment_ids, write_rows


def evidence_path(name):
    """Resolve the known copied checkout prefix without changing the manifest."""
    prefix = '/export/home/mngo/master_thesis/'
    return Path(name[len(prefix):] if str(name).startswith(prefix) else name)


def check_fingerprints(mapping, base=None):
    for name, expected in mapping.items():
        path = Path(base)/name if base is not None else evidence_path(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Evidence changed: '+str(path))


def available_branches(relationships, event):
    return [r for r in relationships if r['status'] == 'shared'
            and r['kind'] != 'continuation' and r['available_event'] <= event]


def periodic_focus(points, box, padding):
    """Smallest per-axis periodic arc, padded for one common local display cut."""
    p = np.asarray(points, dtype=float);box = np.asarray(box, dtype=float)
    if (p.ndim != 2 or p.shape[1:] != (3,) or not len(p) or not np.isfinite(p).all()
            or box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0)
            or not np.isfinite(padding) or padding <= 0):
        raise ValueError('Require nonempty finite 3D points, positive box and padding.')
    center = [];halfwidth = []
    for axis in range(3):
        values = np.sort(np.mod(p[:, axis], box[axis]))
        gaps = np.diff(np.r_[values, values[0]+box[axis]])
        start = values[(int(np.argmax(gaps))+1) % len(values)]
        width = box[axis]-float(gaps.max())
        center.append(start+width/2)
        halfwidth.append(min(box[axis]/2, width/2+padding))
    return np.asarray(center), np.asarray(halfwidth)


def local_coordinates(points, center, box):
    """Display-only translation; original rows/coordinates remain untouched."""
    p = np.asarray(points, dtype=float)
    return (p-center+box/2) % box-box/2


def load_review(root, comparison):
    root, comparison = Path(root), Path(comparison)
    report = json.loads((comparison/'comparison.json').read_text())
    if not report.get('comparison_completed') or not report.get('proposed_81_event_experiment'):
        raise ValueError('Require the completed proposed 81-event cadence experiment.')
    check_fingerprints(report['input_sha256'])
    check_fingerprints(report['source_sha256'])
    check_fingerprints(report['output_sha256'], comparison)
    frames, group_report = load_group_frames(root, comparison/'groups')
    dense = json.loads((comparison/'dense.json').read_text())
    if dense['source_events'] != list(range(len(frames))) or len(frames) != 81:
        raise ValueError('Dense graph must refer to all original events in order.')
    settings = HistorySettings(max_partners=5)
    records = []
    if len(dense['intervals']) != len(frames)-1:
        raise ValueError('Missing adjacent matching interval.')
    for i, interval in enumerate(dense['intervals']):
        if (interval['parent_source_event'] != i or interval['child_source_event'] != i+1
                or interval['parent_time'] != frames[i]['time'] or interval['child_time'] != frames[i+1]['time']
                or [g['gate_physical'] for g in interval['gates']] != list(settings.association_gates)):
            raise ValueError('Matcher timing or frozen gates do not match these samples.')
        for gate in interval['gates']:
            parameters = gate['result']['parameters']
            if parameters['periodic_box'] != frames[i]['box'].tolist() or parameters['gate'] != gate['gate_physical']:
                raise ValueError('Matcher geometry changed.')
            records.append(dict(parent_event=i, child_event=i+1,
                gate_reference_cells=gate['gate_physical']*64, result=gate['result']))
    groups = [sorted(map(int, np.unique(f['periodic_labels'][f['periodic_labels'] >= 0]))) for f in frames]
    graph = checked_graph(groups, [f['time'] for f in frames], records)
    if graph != dense['graph']:
        raise ValueError('Saved segment graph does not reproduce checked causal assembly.')
    lookup = {n['node_id']:n for n in graph['nodes']}
    relationships = [dict(r, available_event=r['child_event'], available_time=frames[r['child_event']]['time'],
        parent_segments=[lookup[n]['segment_id'] for n in r['parents']],
        child_segments=[lookup[n]['segment_id'] for n in r['children']]) for r in graph['events']]
    rows = [];accounting = []
    for i, frame in enumerate(frames):
        nodes = [n for n in graph['nodes'] if n['event'] == i]
        with np.load(frame['surface_path'], allow_pickle=False) as archive:
            catalog = {key:archive[key].copy() for key in archive.files}
        current, counts = event_rows(catalog, frame['periodic_labels'], nodes, i)
        frame['segment_ids'] = sample_segment_ids(frame['periodic_labels'], nodes)
        if sum(r['surface_samples'] for r in current) != int((frame['segment_ids'] >= 0).sum()):
            raise AssertionError('Some retained rows were omitted or counted twice.')
        for row in current:
            row['segment_label'] = f"T{row['segment_id']:02d}"
            incoming = [r for r in relationships if row['node_id'] in r['children']]
            row['start_reason'] = ('shared_continuation' if row['inherited'] else
                'shared_branch_new_segment' if any(r['status'] == 'shared' and r['kind'] != 'continuation' for r in incoming) else
                'gate_specific_no_inheritance' if any(r['status'] == 'distance_specific' for r in incoming) else 'no_shared_continuation')
        rows.extend(current);accounting.append(counts)
    if len(rows) != report['dense']['group_observations'] or sum(r['inherited'] for r in rows) != report['dense']['inherited_child_observations']:
        raise AssertionError('Statistics and comparison summary disagree.')
    inputs = dict(report['input_sha256'])
    for p in (comparison/'comparison.json', root/'verification_detailed.json'):
        inputs[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return frames, rows, relationships, graph, accounting, inputs


def review_windows(rows, relationships):
    """Offline examples; window selection does not modify any matching decision."""
    branches = available_branches(relationships, max(r['event'] for r in rows))
    by_id = {}
    for row in rows:by_id.setdefault(row['segment_id'], []).append(row)
    longest = max(by_id.values(), key=lambda rs:rs[-1]['time']-rs[0]['time'])
    # Prefer a single-observation fragment alongside the established long network.
    singles = [rs[0] for rs in by_id.values() if len(rs) == 1 and rs[0]['event'] >= longest[0]['event']]
    selected = max(singles, key=lambda r:r['surface_samples']) if singles else None
    return branches, longest, selected


def render_closeups(frames, rows, branches, fragment, output, plt):
    from matplotlib.lines import Line2D
    reports = []

    def local_cloud(ax, frame, selected, center, halfwidth):
        p = local_coordinates(frame['positions'], center, frame['box'])
        in_box = np.all(np.abs(p) <= halfwidth+1e-12, axis=1)
        ids = frame['segment_ids'];highlight = in_box & np.isin(ids, selected)
        context = in_box & ~highlight
        if context.any():ax.scatter(*p[context].T, c='0.8', s=3, alpha=.25, linewidths=0, depthshade=False)
        for segment in selected:
            mask = highlight & (ids == segment)
            if mask.any():ax.scatter(*p[mask].T, color=segment_color(segment), s=12, alpha=.9, linewidths=0, depthshade=False)
        ax.set(xlim=(-halfwidth[0], halfwidth[0]), ylim=(-halfwidth[1], halfwidth[1]), zlim=(-halfwidth[2], halfwidth[2]),
               xlabel='local x', ylabel='local y', zlabel='local z')
        # Matplotlib may normalize the supplied array in place. Keep the shared
        # physical cut untouched so both panels retain exactly the same limits.
        ax.set_box_aspect(halfwidth.copy());ax.view_init(elev=25, azim=35)
        return int(highlight.sum()), int(context.sum())

    for branch in branches:
        a = frames[branch['parent_event']];b = frames[branch['child_event']]
        pa = a['positions'][np.isin(a['segment_ids'], branch['parent_segments'])]
        pb = b['positions'][np.isin(b['segment_ids'], branch['child_segments'])]
        center, width = periodic_focus(np.vstack([pa, pb]), a['box'], 2*a['dx'])
        original_width=width.copy()
        fig = plt.figure(figsize=(13, 7))
        counts = []
        for number, (f, segments, label) in enumerate(((a, branch['parent_segments'], 'Parents'), (b, branch['child_segments'], 'New child segment'))):
            ax = fig.add_subplot(1, 2, number+1, projection='3d')
            shown, context = local_cloud(ax, f, segments, center, width)
            if shown != int(np.isin(f['segment_ids'],segments).sum()) or not np.array_equal(width,original_width):
                raise AssertionError('Local view lost selected rows or changed the shared display cut.')
            ax.set_title(f"{label} | t={f['time']:.5f}")
            handles = [Line2D([], [], marker='o', ls='', color=segment_color(s),
                label=f"T{s:02d}: {int((f['segment_ids']==s).sum())} samples") for s in segments]
            ax.legend(handles=handles, loc='upper left', fontsize=9)
            counts.append(dict(event=branch['parent_event'] if number == 0 else branch['child_event'],
                               highlighted=shown, context=context))
        equation = ' + '.join(f'T{s:02d}' for s in branch['parent_segments'])+' → '+' + '.join(f'T{s:02d}' for s in branch['child_segments'])
        fig.suptitle(f"Shared geometric combination | {equation}", fontsize=16)
        fig.text(.05, .06, 'Accepted independently at both distance gates. The child starts a new ID; no parent ID is inherited.\n'
            'Both panels use the same local periodic cut. Gray: nearby context. This is not independent proof of a physical shock merger.', fontsize=10)
        fig.subplots_adjust(left=.01, right=.97, top=.86, bottom=.16, wspace=.06)
        name=f"combination_{branch['event_id']}.png"
        fig.savefig(output/name, dpi=140);plt.close(fig)
        reports.append(dict(kind='shared_combination', event_id=branch['event_id'], file=name,
            parent_event=branch['parent_event'], child_event=branch['child_event'],
            parent_segments=branch['parent_segments'], child_segments=branch['child_segments'],
            periodic_display_center=center.tolist(), periodic_display_halfwidth=width.tolist(), counts=counts))

    if fragment is not None:
        event = fragment['event'];segment = fragment['segment_id'];f = frames[event]
        center, width = periodic_focus(f['positions'][f['segment_ids'] == segment], f['box'], 2*f['dx'])
        original_width=width.copy()
        fig = plt.figure(figsize=(15, 6.5));counts=[]
        selected_events=range(max(0,event-1), min(len(frames),event+2))
        for number, i in enumerate(selected_events):
            ax=fig.add_subplot(1, len(selected_events), number+1, projection='3d')
            shown, context=local_cloud(ax, frames[i], [segment], center, width)
            if not np.array_equal(width,original_width):raise AssertionError('Fragment close-up changed its shared display cut.')
            if i==event and shown!=fragment['surface_samples']:raise AssertionError('Fragment view lost selected source samples.')
            ax.set_title(f"t={frames[i]['time']:.5f}\n"+(f'T{segment:02d}: {shown} samples' if i == event else 'Adjacent samples: context only'))
            counts.append(dict(event=i, highlighted=shown, context=context))
        fig.suptitle(f"Single-observation fragment T{segment:02d} | no accepted shared continuation", fontsize=16)
        fig.text(.04,.04,'Fixed local periodic cut across all three events. Gray: detected context; it is not assigned this fragment ID.\n'
            'A one-event segment means unresolved temporal correspondence, not proven physical creation/destruction.',fontsize=10)
        fig.subplots_adjust(left=.01,right=.97,top=.81,bottom=.18,wspace=.10)
        name=f'short_fragment_T{segment:02d}.png';fig.savefig(output/name,dpi=140);plt.close(fig)
        reports.append(dict(kind='single_observation_fragment',file=name,segment_id=segment,event=event,
            periodic_display_center=center.tolist(),periodic_display_halfwidth=width.tolist(),counts=counts))
    return reports


def render(root, comparison, output, *, fps=2):
    if not np.isfinite(fps) or fps <= 0:raise ValueError('FPS must be finite and positive.')
    frames, rows, relationships, graph, accounting, inputs = load_review(root, comparison)
    branches, longest, fragment = review_windows(rows, relationships)
    output = Path(output);output.mkdir(parents=True, exist_ok=False)
    write_rows(output/'group_history.csv',rows,['event','segment_id','surface_samples','median_mach'])
    write_rows(output/'event_accounting.csv',accounting,['event','time','retained_samples'])
    (output/'group_history.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    (output/'relationships.json').write_text(json.dumps(relationships,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation,PillowWriter
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(15, 12))
    grid = fig.add_gridspec(2, 2, left=.065, right=.96, top=.81, bottom=.31,
                           height_ratios=(1.5, .85), hspace=.50, wspace=.20)
    cloud=fig.add_subplot(grid[0,0],projection='3d');plane=fig.add_subplot(grid[0,1])
    counts_ax=fig.add_subplot(grid[1,0]);mach_ax=fig.add_subplot(grid[1,1])
    title=fig.suptitle('',y=.975,fontsize=17)
    fig.text(.5,.935,'Persistent T colors link geometry and histories | IDs inherit only through continuations accepted at both gates',ha='center',fontsize=11)
    fig.text(.5,.905,'32³ periodic hydro | warmer P=0.50 control | geometric groups, not established physical shock identities',ha='center',fontsize=10,color='#455260')
    branch_text=fig.text(.5,.875,'',ha='center',fontsize=10,color='#8b3c18')
    box=frames[0]['box'];z=frames[0]['z']
    density_limits=(min(float(f['density'].min()) for f in frames),max(float(f['density'].max()) for f in frames))
    image=plane.imshow(frames[0]['density'].T,origin='lower',extent=(0,box[0],0,box[1]),
        cmap='Greys',norm=LogNorm(*density_limits),interpolation='nearest')
    fig.colorbar(image,ax=plane,orientation='horizontal',pad=.13,fraction=.05,label='Gas density | fixed logarithmic scale')
    plane.set(xlim=(0,box[0]),ylim=(0,box[1]),xlabel='x',ylabel='y',
              title=f'XY density slice at z={z:.4f}\nColored samples within ±0.5 cell (not all-z projection)')
    plane.set_aspect('equal')
    overlay=[None];legend=[None]
    info=fig.text(.065,.16,'',fontsize=10,va='top')
    fig.text(.065,.065,'Same T color = accepted geometric segment. New child IDs at combinations; gaps are never filled.\n'
        'Gray: small/invalid components. Mach ranges: 16–84% of valid surface samples, not uncertainty or area weights.\n'
        'The slice samples only a thin slab; histories use the complete 3D groups. Fixed camera, axes and colors; no smoothing or new hydro.',fontsize=9,color='#455260')
    max_count=max(r['surface_samples'] for r in rows)
    max_mach=max(r['mach_p84'] for r in rows if r['mach_p84'] is not None)
    timeline=(frames[0]['time'],frames[-1]['time'])
    frame_accounting=[]
    for i,f in enumerate(frames):
        frame_accounting.append(dict(event=i,time=f['time'],all_samples=len(f['positions']),
            retained_samples=int((f['segment_ids']>=0).sum()),gray_samples=int((f['segment_ids']<0).sum()),
            slab_samples=int(f['slab'].sum()),groups=len([r for r in rows if r['event']==i]),
            visible_history_observations=sum(len(rs) for rs in visible_history(rows,i).values()),
            available_shared_combinations=len(available_branches(relationships,i))))

    def update(index):
        f=frames[index];current=[r for r in rows if r['event']==index]
        colors=np.array([segment_color(int(s)) for s in f['segment_ids']]).reshape(-1,3)
        cloud.clear();cloud.scatter(*f['positions'].T,c=colors,s=3,alpha=.72,linewidths=0,depthshade=False)
        cloud.add_collection3d(Poly3DCollection([[(0,0,z),(box[0],0,z),(box[0],box[1],z),(0,box[1],z)]],
            facecolors='0.5',edgecolors='0.5',alpha=.05,linewidths=.5))
        cloud.set(xlim=(0,box[0]),ylim=(0,box[1]),zlim=(0,box[2]),xlabel='x',ylabel='y',zlabel='z',title='3D detected surface samples | persistent segment colors')
        cloud.view_init(elev=24,azim=35);cloud.set_box_aspect(box.copy())
        if not len(f['positions']):cloud.text2D(.1,.9,'No detected surface samples',transform=cloud.transAxes,color='0.4')
        image.set_data(f['density'].T)
        if overlay[0] is not None:overlay[0].remove()
        mask=f['slab'];overlay[0]=plane.scatter(*f['positions'][mask,:2].T,c=colors[mask],s=15,edgecolors='white',linewidths=.25)
        for ax in (counts_ax,mach_ax):
            ax.clear();ax.set_xlim(*timeline);ax.grid(alpha=.22);ax.axvline(f['time'],color='0.4',lw=.8)
        counts_ax.set(yscale='log',ylim=(10,max_count*1.15),ylabel='Surface samples (log scale)',xlabel='Actual simulation time',title='Sample counts | complete 3D groups')
        mach_ax.set(ylim=(0,max_mach*1.08),ylabel='Shock Mach number',xlabel='Actual simulation time',title='Median Mach | shaded 16–84% sample range')
        for segment,observations in visible_history(rows,index).items():
            color=segment_color(segment);x=[r['time'] for r in observations]
            counts_ax.plot(x,[r['surface_samples'] for r in observations],'-o',color=color,ms=2.5,lw=1.5)
            y=[np.nan if r['median_mach'] is None else r['median_mach'] for r in observations]
            lo=[np.nan if r['mach_p16'] is None else r['mach_p16'] for r in observations]
            hi=[np.nan if r['mach_p84'] is None else r['mach_p84'] for r in observations]
            mach_ax.plot(x,y,'-o',color=color,ms=2.5,lw=1.5)
            mach_ax.fill_between(x,lo,hi,color=color,alpha=.10)
            if len(x)==1:mach_ax.vlines(x,lo,hi,color=color,alpha=.35,lw=.8)
        title.set_text(f"Turbulence: detected surfaces and segment histories | t={f['time']:.5f} | event {index+1}/{len(frames)}")
        visible=available_branches(relationships,index)
        if visible:
            last_time=max(r['available_time'] for r in visible)
            newest=[r for r in visible if r['available_time']==last_time]
            equations=['+'.join(f'T{s:02d}' for s in r['parent_segments'])+'→'+'+'.join(f'T{s:02d}' for s in r['child_segments']) for r in newest]
            branch_text.set_text(f"Latest shared geometric combination(s), t={last_time:.5f}: "+'; '.join(equations)+' | new child IDs')
        else:branch_text.set_text('No shared geometric combination available yet')
        if legend[0] is not None:legend[0].remove()
        handles=[Line2D([],[],marker='o',ls='',color=segment_color(r['segment_id']),
            label=f"{r['segment_label']}: {r['surface_samples']:,}"+(' continued' if r['inherited'] else ' new segment')) for r in current]
        legend[0]=fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.205),ncol=5,fontsize=8,frameon=False) if handles else None
        a=frame_accounting[index]
        info.set_text(f"All samples: {a['all_samples']:,} | retained: {a['retained_samples']:,} | gray: {a['gray_samples']:,} | slice-slab samples: {a['slab_samples']:,}\n"
            f"Current segments: {a['groups']} | shared continuation links so far: {sum(r['inherited'] for r in rows if r['event']<=index)} | available shared combinations: {len(visible)}")
        return []

    animation=FuncAnimation(fig,update,frames=len(frames),interval=1000/fps,blit=False,repeat=True)
    animation.save(output/'turbulence_tracking_spatial.gif',writer=PillowWriter(fps=fps),dpi=105)
    selected=sorted(set([0,17,18,19,20,len(frames)//2,len(frames)-1]+([] if fragment is None else [fragment['event']])))
    for i in selected:update(i);fig.savefig(output/f'preview_{i:04d}.png',dpi=130)
    plt.close(fig)
    if not all(np.array_equal(f['box'],frames[0]['box']) for f in frames):
        raise AssertionError('Plotting changed the source grid geometry.')
    closeups=render_closeups(frames,rows,branches,fragment,output,plt)
    (output/'review_windows.json').write_text(json.dumps(closeups,indent=2,allow_nan=False)+'\n')
    from PIL import Image
    durations=[]
    with Image.open(output/'turbulence_tracking_spatial.gif') as gif:
        if gif.n_frames!=len(frames):raise AssertionError('GIF omitted saved events.')
        size=gif.size
        for i in range(gif.n_frames):gif.seek(i);gif.load();durations.append(gif.info.get('duration',0))
    sources=[Path(__file__),Path('experiments/turbulence/animate_segment_history.py'),Path('experiments/turbulence/animate_spatial.py'),
        Path('experiments/turbulence/build_segment_history.py'),Path('experiments/wind_bubble/build_group_history_table.py')]
    report=dict(passed=True,events=len(frames),decoded_frames=len(frames),fps=fps,frame_size=list(size),
        frame_durations_ms=durations,total_duration_ms=sum(durations),group_observations=len(rows),segments=graph['segment_count'],
        shared_continuation_links=sum(r['inherited'] for r in rows),shared_combination_closeups=len(branches),
        short_fragment_id=None if fragment is None else fragment['segment_id'],
        longest_segment_id=longest[0]['segment_id'],longest_segment_first_time=longest[0]['time'],longest_segment_last_time=longest[-1]['time'],
        frame_accounting=frame_accounting,original_sample_accounting_checked=True,persistent_segment_colors=True,
        future_measurements_displayed=False,future_branch_decisions_displayed=False,gap_bridging=False,
        all_detected_samples_displayed=True,physical_identity_established=False,
        fixed_box=box.tolist(),fixed_camera=dict(elevation=24,azimuth=35),fixed_density_limits=list(density_limits),
        fixed_count_limits=[10,max_count*1.15],count_scale='logarithmic',fixed_mach_limits=[0,max_mach*1.08],
        slice_z=z,slab_half_width_cells=.5,history_weighting='one count per retained 3D surface sample; Mach requires valid finite positive values',
        color_by_segment={str(s):list(segment_color(s)) for s in range(graph['segment_count'])},input_sha256=inputs,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Visualization and statistics of the immutable dense cadence graph; no new matching, hydro, smoothing, physical merger/identity, streaming or energy validation.')
    (output/'render_metadata.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','events','decoded_frames','total_duration_ms','group_observations','segments','shared_continuation_links','shared_combination_closeups','short_fragment_id')},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('comparison_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--fps',type=float,default=2)
    args=parser.parse_args();render(args.run_dir,args.comparison_dir,args.output_dir,fps=args.fps)
