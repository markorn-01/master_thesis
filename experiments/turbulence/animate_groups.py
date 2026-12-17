"""Display checked periodic spatial groups; colors are NOT temporal identities."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_spatial import load_events


def ranked_groups(labels):
    """Frame-local size order; no identity is carried from a different event."""
    labels=np.asarray(labels)
    return sorted(((int(g),int((labels==g).sum())) for g in np.unique(labels[labels>=0])),
                  key=lambda item:(-item[1],item[0]))


def load_group_frames(root,groups):
    events,_,_,_=load_events(root)
    groups=Path(groups);report_path=groups/'verification.json'
    report=json.loads(report_path.read_text())
    if not report['passed'] or report['events']!=len(events) or report['temporal_tracking']:
        raise ValueError('Require a successful matching spatial-only grouping check.')
    for path,expected in report['input_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('Grouping input changed: '+path)
    for name,expected in report['partition_sha256'].items():
        if hashlib.sha256((groups/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Grouping partition changed: '+name)
    for i,e in enumerate(events):
        for mode in ('native','periodic'):
            with np.load(groups/f'{mode}_groups_{i:04d}.npz',allow_pickle=False) as a:
                labels=a['labels'].copy();raw=a['raw_labels'];sizes=a['component_sizes']
                if labels.shape!=(len(e['positions']),) or float(a['time'])!=e['time']:
                    raise ValueError('Grouping and physical event differ.')
                valid=raw>=0
                if (not np.array_equal(np.bincount(raw[valid],minlength=len(sizes)),sizes)
                        or not np.array_equal(labels[valid],np.where(sizes[raw[valid]]>=report['settings']['min_display_size'],raw[valid],-1))
                        or not np.array_equal(labels[~valid],raw[~valid])):
                    raise ValueError('Grouping labels do not preserve raw component accounting.')
                e[mode+'_labels']=labels
    return events,report


def render(root,groups,output,*,fps=2):
    if not np.isfinite(fps) or fps<=0:raise ValueError('FPS must be positive and finite.')
    events,group_report=load_group_frames(root,groups)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation,PillowWriter
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    max_groups=max(len(ranked_groups(e['periodic_labels'])) for e in events)
    palette=list(plt.get_cmap('tab20').colors)
    if max_groups>len(palette):raise ValueError('More groups than distinct palette entries; select an explicit larger palette.')
    gray=(.65,.65,.65,1.)
    def colors(labels):
        rgba=np.tile(gray,(len(labels),1))
        for rank,(group,_) in enumerate(ranked_groups(labels)):rgba[labels==group]=(*palette[rank],1.)
        return rgba

    box=events[0]['box'];z=events[0]['z']
    low=min(float(e['density'].min()) for e in events)
    high=max(float(e['density'].max()) for e in events);high=max(high,low*1.01)
    density_norm=LogNorm(low,high)
    def draw_cloud(ax,e,labels):
        p=e['positions'];ax.clear()
        ax.scatter(*p.T,c=colors(labels),s=3,alpha=.72,linewidths=0,depthshade=False)
        ax.set(xlim=(0,box[0]),ylim=(0,box[1]),zlim=(0,box[2]),xlabel='x',ylabel='y',zlabel='z')
        ax.view_init(elev=24,azim=35);ax.set_box_aspect(box)
        if not len(p):ax.text2D(.1,.92,'No detected shock samples',transform=ax.transAxes,color='0.4')

    fig=plt.figure(figsize=(13.5,8))
    grid=fig.add_gridspec(1,2,left=.035,right=.96,top=.81,bottom=.28,wspace=.22)
    view=fig.add_subplot(grid[0,0],projection='3d');plane=fig.add_subplot(grid[0,1])
    image=plane.imshow(events[0]['density'].T,origin='lower',extent=(0,box[0],0,box[1]),
        cmap='Greys',norm=density_norm,interpolation='nearest')
    fig.colorbar(image,ax=plane,orientation='horizontal',pad=.13,fraction=.055,label='Gas density (fixed logarithmic scale)')
    plane.set(xlim=(0,box[0]),ylim=(0,box[1]),xlabel='x',ylabel='y',
        title=f'XY density slice at z={z:.4f}\nGroup-colored samples within ±0.5 cell');plane.set_aspect('equal')
    title=fig.suptitle('',y=.96,fontsize=17)
    fig.text(.5,.905,'Colors rank groups by size within EACH event; they do not track objects through time.',
        ha='center',fontsize=11,color='#8b3c18')
    info=fig.text(.04,.205,'',fontsize=10)
    legend=[None];overlay=[None]
    fig.text(.04,.055,'Same 1.5-cell distance, 60° signed-normal and 20-sample display thresholds; only the neighbor distance is periodic.\n'
        'Gray: small components or invalid geometry, retained in raw output. Groups are connected geometric networks, not proven individual shocks.\n'
        'No smoothing, mesh reconstruction, new simulation or temporal association. The right view is a thin slab, not an all-point projection.',
        fontsize=8,color='#455260')

    def update(index):
        e=events[index];labels=e['periodic_labels'];ordered=ranked_groups(labels)
        draw_cloud(view,e,labels);view.set_title('Periodic spatial groups: all detected samples')
        view.add_collection3d(Poly3DCollection([[(0,0,z),(box[0],0,z),(box[0],box[1],z),(0,box[1],z)]],
            facecolors='0.5',edgecolors='0.5',alpha=.07,linewidths=.5))
        image.set_data(e['density'].T)
        if overlay[0] is not None:overlay[0].remove()
        overlay[0]=plane.scatter(*e['positions'][e['slab'],:2].T,c=colors(labels)[e['slab']],s=13,
                                 edgecolors='white',linewidths=.25,alpha=.9)
        title.set_text(f"Periodic spatial grouping | t = {e['time']:.3f} | event {index+1}/{len(events)}")
        info.set_text(f"Displayed groups: ordinary distances {len(ranked_groups(e['native_labels']))} → periodic distances {len(ordered)} | all samples {len(labels):,}\n"
                      f"Samples in displayed groups {(labels>=0).sum():,} | gray samples {(labels<0).sum():,} | slice-slab samples {e['slab'].sum():,}")
        if legend[0] is not None:legend[0].remove()
        handles=[Line2D([],[],marker='o',ls='',color=palette[rank],label=f'Local rank {rank+1}: {count:,} samples') for rank,(_,count) in enumerate(ordered)]
        handles.append(Line2D([],[],marker='o',ls='',color=gray,label='Gray: not displayed as a group'))
        legend[0]=fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.105),ncol=3,fontsize=9,frameon=False)
        return []

    animation=FuncAnimation(fig,update,frames=len(events),interval=1000/fps,blit=False,repeat=True)
    animation.save(output/'periodic_spatial_groups.gif',writer=PillowWriter(fps=fps),dpi=110)
    for i in sorted(set([0,*group_report['review_events']])):update(i);fig.savefig(output/f'preview_{i:04d}.png',dpi=140)
    plt.close(fig)
    # Show the distance-only comparison on the same three requested events.
    for i in sorted(set(group_report['review_events'])):
        e=events[i];comparison=plt.figure(figsize=(12,7))
        for number,mode in enumerate(('native','periodic')):
            ax=comparison.add_subplot(1,2,number+1,projection='3d');labels=e[mode+'_labels']
            draw_cloud(ax,e,labels)
            ax.set_title(f"{'Ordinary' if mode=='native' else 'Periodic'} neighbor distances\n{len(ranked_groups(labels))} groups; {(labels>=0).sum():,} retained samples")
        comparison.suptitle(f"Same detected geometry | t={e['time']:.3f} | only boundary distances change",fontsize=15,y=.96)
        comparison.text(.04,.055,'Colors rank components separately within each panel; matching colors are not object identities. Gray: small/invalid components.\n'
                        'Frozen radius 1.5 cells, normal angle 60°, minimum 20 samples. Groups are geometric connectivity, not independent physical shock truth.',fontsize=9)
        comparison.subplots_adjust(left=.02,right=.97,bottom=.17,top=.84,wspace=.05)
        comparison.savefig(output/f'comparison_{i:04d}.png',dpi=140);plt.close(comparison)
    from PIL import Image
    durations=[]
    with Image.open(output/'periodic_spatial_groups.gif') as gif:
        if gif.n_frames!=len(events):raise AssertionError('GIF must retain all saved events.')
        size=gif.size
        for i in range(gif.n_frames):gif.seek(i);gif.load();durations.append(gif.info.get('duration',0))
    report=dict(passed=True,events=len(events),decoded_frames=len(events),fps=fps,frame_size=list(size),
        frame_durations_ms=durations,total_duration_ms=sum(durations),
        all_detected_samples_displayed=True,temporal_identity_colors=False,
        color_meaning='component-size rank independently assigned within each event/panel',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path('experiments/turbulence/animate_spatial.py'))},
        grouping_verification_sha256=hashlib.sha256((Path(groups)/'verification.json').read_bytes()).hexdigest(),
        grouping_directory=str(groups),physical_input_sha256=group_report['input_sha256'],
        partition_sha256=group_report['partition_sha256'],
        fixed_box=box.tolist(),fixed_camera=dict(elevation=24,azimuth=35),
        fixed_density_color_limits=[low,high],slice_z=z,slab_half_width_cells=.5,
        scope='Visualization of independently grouped saved events; no tracking, mesh, physical identity or stationarity validation.')
    (output/'render_metadata.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','events','decoded_frames','frame_size','total_duration_ms','temporal_identity_colors')},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('groups_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--fps',type=float,default=2)
    args=parser.parse_args();render(args.run_dir,args.groups_dir,args.output_dir,fps=args.fps)
