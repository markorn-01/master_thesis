"""Synchronize checked live geometric samples with measured power and energy.

Saved-data visualization only. No new hydro, grouping, mesh reconstruction,
interpolated states, filled energy gaps or causal wind ownership.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.animate_wind_pilot import activation_state, preview_events
from experiments.turbulence.review_live_energy import review, check_fingerprints
from experiments.turbulence.review_periodic_energy import energy_links


def visible_energy(sequence, event):
    if not 0 <= event < len(sequence):
        raise ValueError('Require a saved event index.')
    result = {}
    for rows in sequence[:event+1]:
        for row in rows:
            if row['segment_id'] is not None:
                result.setdefault(row['segment_id'], []).append(row)
    return result


def frame_accounting(frame, rows, event):
    current = {row['segment_id']: row for row in rows if row['segment_id'] is not None}
    ids = frame['segment_ids']; segments = sorted(map(int, np.unique(ids[ids >= 0])))
    if set(current) != set(segments) or any(row['event'] != event or row['time'] != frame['time'] for row in rows):
        raise ValueError('Geometry and energy identities or event times differ.')
    for segment in segments:
        if current[segment]['surface_samples'] != np.count_nonzero(ids == segment):
            raise ValueError('Group energy statistics do not cover the original displayed samples.')
    if sum(row['surface_samples'] for row in rows) != len(ids):
        raise ValueError('Group/ungrouped sample accounting differs from geometry.')
    return dict(event=event, time=frame['time'], displayed_samples=len(ids),
        retained_samples=int((ids >= 0).sum()), ungrouped_samples=int((ids < 0).sum()),
        current_segments=segments, current_group_observations=len(current),
        current_usable_intervals=sum(row['usable_surface_interval_valid'] for row in current.values()),
        current_strict_intervals=sum(row['interval_valid'] for row in current.values()),
        table_segments=[r['segment_id'] for r in sorted(current.values(), key=lambda r:r['surface_samples'], reverse=True)[:4]])


def render(root, output, *, fps=2):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be finite and positive.')
    checked = review(root); data = checked['data']; sequence = checked['sequence']
    frames, meta = data['frames'], data['metadata']
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    accounting = [frame_accounting(frame, rows, event) for event, (frame, rows) in enumerate(zip(frames, sequence))]
    retained = [row for rows in sequence for row in rows if row['segment_id'] is not None]
    max_power = max([row['measured_power'] for row in retained if row['measured_power'] is not None]+[1e-6])
    max_energy = max([row['cumulative_usable_surface_energy'] for row in retained if row['cumulative_usable_surface_energy'] is not None]+[1e-6])
    start = meta['wind_start']; box = frames[0]['box']; source = np.asarray(meta['wind_position'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(16,10.5))
    grid = fig.add_gridspec(3,2,left=.04,right=.97,top=.81,bottom=.29,
                           width_ratios=(1.03,1),hspace=.58,wspace=.22)
    cloud = fig.add_subplot(grid[:,0],projection='3d')
    axes = [fig.add_subplot(grid[i,1]) for i in range(3)]
    title = fig.suptitle('',y=.97,fontsize=17)
    fig.text(.5,.925,f"{meta['num_cells']}³ periodic hydrodynamics | wind enabled at t={start:g} | driving continues | code units",
             ha='center',fontsize=11)
    fig.text(.5,.885,'Same T colors in geometry, curves and table | T35 predates the wind: these are geometric groups, not wind-owned shocks',
             ha='center',fontsize=10,color='#455260')
    info = fig.text(.05,.245,'',va='top',fontsize=10)
    table_ax = fig.add_axes((.05,.10,.53,.105)); table_ax.axis('off')
    branch_text = fig.text(.62,.235,'',va='top',fontsize=9,color='#805424')
    fig.text(.62,.142,'Energy: solid circles = usable surface; dashed crosses = strict.\n'
             'A branch starts fresh; parent ledgers stay separate.\n'
             'Time coverage = included / observed segment duration.\n'
             'Gray samples have no segment-energy curve.',fontsize=9,color='#455260',va='top')
    fig.text(.05,.025,'Original detected samples, fixed camera and axes; no smoothing or state interpolation. Periodic coordinate cuts can split a group across box faces.\n'
             'Measured subsets can change with time; no missing-area correction, physical-identity, wind-only energy or gas-energy-budget claim.',fontsize=9,color='#455260')
    source_label = 'Star: source (gold when active)'
    relationships = data['relationships']

    def update(index):
        frame = frames[index]; rows = sequence[index]; ids = frame['segment_ids']
        active, age = activation_state(frame['time'],start)
        if active != frame['active']:
            raise ValueError('Displayed activation differs from the checked event.')
        cloud.clear()
        colors = np.asarray([segment_color(int(s)) for s in ids]).reshape(-1,3)
        cloud.scatter(*frame['positions'].T,c=colors,s=3,alpha=.72,linewidths=0,depthshade=False)
        cloud.scatter(*source,marker='*',s=110,c='#f5a000' if active else 'white',
                      edgecolors='black',linewidths=.8,depthshade=False)
        cloud.set(xlim=(0,box[0]),ylim=(0,box[1]),zlim=(0,box[2]),xlabel='x',ylabel='y',zlabel='z',
                  title='3D detected surface samples | '+source_label)
        cloud.set_box_aspect(box.copy()); cloud.view_init(elev=24,azim=35)
        if not len(ids):
            cloud.text2D(.05,.93,'No detected surface samples',transform=cloud.transAxes,color='0.4')
        for ax in axes:
            ax.clear(); ax.set_xlim(frames[0]['time'],frames[-1]['time']); ax.grid(alpha=.22)
            ax.axvline(start,ls=':',c='#c65d00',lw=1.)
            ax.axvline(frame['time'],c='0.45',lw=.8)
        axes[0].set(title='Instantaneous group power | open points: partial measurements',
                    ylabel='Measured power',ylim=(-.04*max_power,1.14*max_power))
        axes[1].set(title='Accumulated measured dissipated energy | gaps: excluded intervals',
                    ylabel='Measured energy',ylim=(-.04*max_energy,1.14*max_energy))
        axes[2].set(title='Included duration / observed segment duration',ylabel='Time coverage (%)',
                    xlabel='Actual simulation time',ylim=(-3,103))
        visible = visible_energy(sequence,index)
        for segment, history in visible.items():
            color = segment_color(segment); times = [r['time'] for r in history]
            axes[0].plot(times,[np.nan if r['measured_power'] is None else r['measured_power'] for r in history],
                         '-',color=color,lw=1.2)
            for full in (True,False):
                points = [r for r in history if r['measured_power'] is not None and r['fully_usable'] == full]
                axes[0].scatter([r['time'] for r in points],[r['measured_power'] for r in points],s=12,
                                facecolors=[color] if full else 'none',edgecolors=[color])
            for strict, style, marker, key, available in (
                    (False,'-','o','cumulative_usable_surface_energy','usable_surface_measurement_available'),
                    (True,'--','x','cumulative_measured_energy','integration_eligible')):
                for x,y in energy_links(history,strict=strict):
                    axes[1].plot(x,y,style,color=color,lw=1.2)
                points = [r for r in history if r[available] and r[key] is not None]
                axes[1].plot([r['time'] for r in points],[r[key] for r in points],marker,
                             color=color,ms=2.8,linestyle='none')
                coverage = 'strict_time_fraction' if strict else 'usable_surface_time_fraction'
                axes[2].plot(times,[np.nan if r[coverage] is None else 100*r[coverage] for r in history],style,color=color,lw=1.)
        current = sorted([r for r in rows if r['segment_id'] is not None],key=lambda r:r['surface_samples'],reverse=True)
        for row in current[:2]:
            for ax,key in ((axes[0],'measured_power'),(axes[1],'cumulative_usable_surface_energy')):
                if row[key] is not None:
                    ax.annotate(f"T{row['segment_id']:02d}",(frame['time'],row[key]),xytext=(-3,5),
                        textcoords='offset points',ha='right',fontsize=8,color=segment_color(row['segment_id']),
                        bbox=dict(fc='white',ec='none',alpha=.7,pad=.5))
        axes[1].legend(handles=[Line2D([],[],c='0.3',marker='o',label='Usable surface'),
                                Line2D([],[],c='0.5',ls='--',marker='x',label='Strict')],loc='upper left',fontsize=8)
        a = accounting[index]
        info.set_text(f"Selected samples: {a['displayed_samples']:,} | groups: {a['current_group_observations']} | gray: {a['ungrouped_samples']:,}\n"
                      f"Table: largest {min(4,len(current))} current groups | Area% = current usable estimated area | Time% = usable included time")
        table_ax.clear(); table_ax.axis('off')
        def fmt(value):
            return '—' if value is None else f'{value:.4g}'
        def percent(value):
            return '—' if value is None else f'{100*value:.2f}'
        text = [[f"T{r['segment_id']:02d}",f"{r['surface_samples']:,}",fmt(r['measured_power']),
                 fmt(r['cumulative_usable_surface_energy']),percent(r['power_coverage_fraction']),
                 percent(r['usable_surface_time_fraction'])] for r in current[:4]]
        if text:
            table = table_ax.table(cellText=text,colLabels=['Group','Samples','Power','Measured energy','Area%','Time%'],
                                   cellLoc='center',bbox=(0,0,1,1))
            table.auto_set_font_size(False);table.set_fontsize(9)
            for col in range(6):
                table[(0,col)].set_facecolor('#e9f1f3')
            for i,row in enumerate(current[:4],1):
                table[(i,0)].set_facecolor((*segment_color(row['segment_id']),.55))
        else:
            table_ax.text(.01,.5,'No retained group measurements at this event.',fontsize=10,color='0.4')
        branches = [r for r in relationships if r['status']=='shared' and r['kind']!='continuation' and r['available_event']<=index]
        if branches:
            branch = branches[-1]
            branch_text.set_text(f"Latest accepted branch: {branch['kind']}\n"
                                 f"available at event {branch['available_event']+1}/{len(frames)}\n"
                                 'New child ledgers start at zero; earlier physical heating is not inferred.')
        else:
            branch_text.set_text('No accepted branch yet.\nFirst measurements initialize ledgers;\nzero at initialization is not zero earlier physical heating.')
        title.set_text(f"Wind in turbulence | t={frame['time']:.5f} | wind {'ON' if active else 'OFF'}"
                       +(f" (age {age:.5f})" if active else '')+f" | {index+1}/{len(frames)}")
        return []

    movie = FuncAnimation(fig,update,frames=len(frames),interval=1000/fps,blit=False,repeat=True)
    movie.save(output/'wind_turbulence_live_energy.gif',writer=PillowWriter(fps=fps),dpi=100)
    previews = set(preview_events([f['time'] for f in frames],start))
    branch_events = [r['available_event'] for r in relationships if r['status']=='shared' and r['kind']!='continuation']
    if branch_events:
        previews.add(min(branch_events))
    for index in sorted(previews):
        update(index);fig.savefig(output/f'preview_{index:04d}.png',dpi=120)
    plt.close(fig)
    from PIL import Image
    durations = []
    with Image.open(output/'wind_turbulence_live_energy.gif') as gif:
        if gif.n_frames != len(frames):
            raise AssertionError('GIF omitted saved analysis events.')
        size = gif.size
        for i in range(gif.n_frames):
            gif.seek(i);gif.load();durations.append(gif.info.get('duration',0))
    check_fingerprints(checked['summary']['input_sha256'])
    report = dict(render_passed=True,events=len(frames),decoded_frames=len(frames),fps=fps,
        duration_seconds=sum(durations)/1000,frame_size=list(size),preview_events=sorted(previews),
        all_selected_samples_displayed=True,table_max_groups=4,all_retained_group_histories_displayed=True,
        future_measurements_displayed=False,excluded_energy_intervals_bridged=False,
        simulation_evolved=False,grouping_changed=False,tracking_changed=False,mesh_smoothing_added=False,
        wind_start=start,source_ownership_established=False,physical_identity_established=False,
        fixed_limits=dict(power=[-.04*max_power,1.14*max_power],energy=[-.04*max_energy,1.14*max_energy],time_coverage=[-3,103]),
        frame_accounting=accounting,input_sha256=checked['summary']['input_sha256'],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path('experiments/turbulence/review_live_energy.py'),
             Path('experiments/turbulence/review_periodic_energy.py'),Path('experiments/turbulence/animate_segment_history.py'))},
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Synchronized original saved geometry and validated live measured-power/segment-energy histories. No physical shock identity, wind-owned heating or gas-energy-budget claim.')
    (output/'render_verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:report[key] for key in ('render_passed','events','decoded_frames','duration_seconds','preview_events')},indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=2)
    args = parser.parse_args()
    render(args.run_dir,args.output_dir,fps=args.fps)
