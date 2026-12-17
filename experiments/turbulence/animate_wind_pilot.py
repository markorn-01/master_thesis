"""Show checked wind/turbulence samples, density, pressure and Mach histories.

Postprocessing only: no hydro evolution, extra detections, new tracking,
interpolated states, mesh smoothing or causal wind-shock ownership labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color, visible_history
from experiments.turbulence.animate_tracked_run import frame_accounting
from experiments.turbulence.review_wind_pilot import review


def activation_state(time, start):
    """Use recorded solver-precision time; no rounded display-time decisions."""
    return bool(time >= start), max(0., float(time)-float(start))


def preview_events(times, start):
    times = np.asarray(times)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Require strictly increasing saved times.')
    after = np.flatnonzero(times >= start)
    if not len(after):
        raise ValueError('Sequence never reaches source activation.')
    first = int(after[0])
    return sorted({0, max(0, first-1), first, min(len(times)-1, first+1),
                   (first+len(times)-1)//2, len(times)-1})


def render(root, output, *, fps=2):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be finite and positive.')
    data = review(root)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    frames = data['frames']; rows = data['rows']; meta = data['metadata']
    start = float(meta['wind_start']); source = np.asarray(meta['wind_position'])
    radius = float(meta['injection_radius']); box = frames[0]['box']; z = frames[0]['z']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle

    fig = plt.figure(figsize=(14,11))
    grid = fig.add_gridspec(2,2,left=.07,right=.95,top=.83,bottom=.20,hspace=.48,wspace=.27)
    cloud = fig.add_subplot(grid[0,0], projection='3d')
    density_ax = fig.add_subplot(grid[0,1]); pressure_ax = fig.add_subplot(grid[1,0])
    mach_ax = fig.add_subplot(grid[1,1])
    title = fig.suptitle('',y=.97,fontsize=17)
    fig.text(.5,.925,f"{meta['num_cells']}³ periodic hydrodynamics | wind enabled at t={start:g} | turbulent driving continues",
             ha='center',fontsize=11)
    fig.text(.5,.89,'Same T colors in points and Mach histories | star: source | dashed circle: active injection sphere at slice plane',
             ha='center',fontsize=10,color='#455260')
    information = fig.text(.07,.145,'',fontsize=10,va='top')
    fig.text(.07,.04,'All shown shock samples are outside the active injection sphere; the gas slices retain all physical cells.\n'
             'Slice overlays select samples within ±0.5 cell in z, not a projection of every 3D sample. T colors identify geometric segments, not wind ownership.\n'
             'Mach curves: group medians and 16–84% sample ranges; equal sample weights, not uncertainty or area weighting. Colors repeat.\n'
             'Fixed camera, spatial axes and color limits. Original detected points; no mesh smoothing, future associations or state interpolation.',
             fontsize=9,color='#455260')
    images = []; overlays = [None,None]; stars = []; circles = []
    plane_offset = (z-source[2]+box[2]/2)%box[2]-box[2]/2
    circle_radius = np.sqrt(max(0.,radius**2-plane_offset**2))
    limits = {}
    for ax,key,cmap,label in ((density_ax,'density','Greys','Gas density'),
                              (pressure_ax,'pressure','magma','Gas pressure')):
        low = min(float(f[key].min()) for f in frames)
        high = max(float(f[key].max()) for f in frames)
        limits[key] = [low,max(high,low*1.01)]
        image = ax.imshow(frames[0][key].T,origin='lower',extent=(0,box[0],0,box[1]),
                          interpolation='nearest',cmap=cmap,norm=LogNorm(*limits[key]))
        images.append(image)
        ax.set(xlim=(0,box[0]),ylim=(0,box[1]),xlabel='x',ylabel='y',
               title=f'XY {key} at z={z:.4f} | nearby detections')
        ax.set_aspect('equal')
        fig.colorbar(image,ax=ax,orientation='horizontal',pad=.17,fraction=.055,
                     label=label+' | fixed logarithmic scale')
        circle = Circle(source[:2],circle_radius,fill=False,ls='--',lw=1.5,color='#f5a000')
        ax.add_patch(circle);circles.append(circle)
        stars.append(ax.scatter(*source[:2],marker='*',s=110,c='white',edgecolors='black',linewidths=.8,zorder=6))
    maximum_mach = max((r['mach_p84'] for r in rows if r['mach_p84'] is not None),default=1.)
    accounting = [frame_accounting(f,rows,data['relationships'],i) for i,f in enumerate(frames)]

    def update(index):
        frame = frames[index]; ids = frame['segment_ids']
        active,age = activation_state(frame['time'],start)
        if active != frame['active']:
            raise AssertionError('Display source state differs from the checked catalog.')
        colors = np.asarray([segment_color(int(s)) for s in ids]).reshape(-1,3)
        cloud.clear()
        cloud.scatter(*frame['positions'].T,c=colors,s=3,alpha=.72,linewidths=0,depthshade=False)
        cloud.scatter(*source,marker='*',s=100,c='#f5a000' if active else 'white',
                      edgecolors='black',linewidths=.8,depthshade=False)
        cloud.set(xlim=(0,box[0]),ylim=(0,box[1]),zlim=(0,box[2]),xlabel='x',ylabel='y',zlabel='z',
                  title='3D detected samples | saved geometric segment colors')
        cloud.set_box_aspect(box.copy());cloud.view_init(elev=24,azim=35)
        if not len(ids):
            cloud.text2D(.05,.93,'No detected surface samples',transform=cloud.transAxes,color='0.4')
        for j,key in enumerate(('density','pressure')):
            images[j].set_data(frame[key].T)
            if overlays[j] is not None: overlays[j].remove()
            ax = density_ax if j==0 else pressure_ax
            mask = frame['slab']
            overlays[j] = ax.scatter(*frame['positions'][mask,:2].T,c=colors[mask],s=13,
                                     edgecolors='white',linewidths=.25,zorder=4)
            circles[j].set_visible(active and circle_radius>0)
            stars[j].set_facecolors('#f5a000' if active else 'white')
        mach_ax.clear(); mach_ax.set_xlim(frames[0]['time'],frames[-1]['time'])
        mach_ax.set_ylim(0,maximum_mach*1.12);mach_ax.grid(alpha=.22)
        mach_ax.axvline(start,ls=':',c='#c65d00',lw=1.2)
        mach_ax.axvline(frame['time'],c='0.5',lw=.8)
        mach_ax.set(xlabel='Actual simulation time',ylabel='Shock Mach number',
                    title='Group median Mach | shaded 16–84% sample range')
        for segment,observations in visible_history(rows,index).items():
            x = [r['time'] for r in observations]
            values = [[np.nan if r[k] is None else r[k] for r in observations]
                      for k in ('median_mach','mach_p16','mach_p84')]
            color = segment_color(segment)
            mach_ax.plot(x,values[0],'-o',color=color,ms=2.5,lw=1.5)
            mach_ax.fill_between(x,values[1],values[2],color=color,alpha=.10)
        current = sorted([r for r in rows if r['event']==index],
                         key=lambda r:r['surface_samples'],reverse=True)
        for row in current[:3]:
            if row['median_mach'] is not None:
                mach_ax.annotate(row['segment_label'],(row['time'],row['median_mach']),
                                 xytext=(-4,6),textcoords='offset points',ha='right',fontsize=8,
                                 color=segment_color(row['segment_id']),
                                 bbox=dict(fc='white',ec='none',alpha=.7,pad=.5))
        a = accounting[index]; quality = data['summary']['sampling_quality'][index]
        information.set_text(f"All detections: {quality['detected']:,} | outside active injection: {quality['selected']:,} | excluded: {quality['excluded']:,}\n"
                             f"Current groups: {a['current_groups']} | grouped: {a['retained_samples']:,} | gray: {a['gray_samples']:,} | slice samples: {a['slab_samples']:,}\n"
                             f"Endpoint source overlap: upstream {quality['upstream_inside']}, downstream {quality['downstream_inside']} | unknown positions: {quality['unknown_positions']}")
        title.set_text(f"One wind in turbulent gas | t={frame['time']:.5f} | wind {'ON' if active else 'OFF'}"
                       +(f" (age {age:.5f})" if active else '')+f" | {index+1}/{len(frames)}")
        return []

    movie = FuncAnimation(fig,update,frames=len(frames),interval=1000/fps,blit=False,repeat=True)
    movie.save(output/'wind_turbulence_evolution.gif',writer=PillowWriter(fps=fps),dpi=100)
    previews = preview_events([f['time'] for f in frames],start)
    for index in previews:
        update(index);fig.savefig(output/f'preview_{index:04d}.png',dpi=120)
    plt.close(fig)
    from PIL import Image
    durations = []
    with Image.open(output/'wind_turbulence_evolution.gif') as gif:
        if gif.n_frames != len(frames): raise AssertionError('GIF omitted saved analysis events.')
        size = gif.size
        for index in range(gif.n_frames):
            gif.seek(index);gif.load();durations.append(gif.info.get('duration',0))
    sources = [Path(__file__),Path('experiments/turbulence/review_wind_pilot.py'),
               Path('experiments/turbulence/animate_segment_history.py'),
               Path('experiments/turbulence/animate_tracked_run.py')]
    report = dict(render_passed=True,events=len(frames),decoded_frames=len(frames),
                  fps=fps,duration_seconds=sum(durations)/1000,frame_size=list(size),
                  wind_start=start,preview_events=previews,fixed_color_limits=limits,
                  all_selected_surface_samples_displayed=True,slice_halfwidth_cells=.5,
                  matching_rules_changed=False,physical_identity_established=False,
                  source_ownership_established=False,energy_integration=False,
                  frame_accounting=accounting,input_sha256=data['summary']['input_sha256'],
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  scope='Checked schema-5 saved geometry, gas slices and progressively revealed group histories. No causal wind ownership, physical identity or stationarity claim.')
    (output/'render_verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('render_passed','events','decoded_frames','duration_seconds','wind_start')},indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=2)
    args = parser.parse_args()
    render(args.run_dir,args.output_dir,fps=args.fps)
