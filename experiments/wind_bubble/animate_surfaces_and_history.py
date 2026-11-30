"""Render checked surfaces and causal group histories without histogram panels.

Reuses saved, checked meshes and original tracking tables; no fitting or analysis.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.wind_bubble.animate_multi_source_groups import digest, segment_palette
from experiments.wind_bubble.build_group_history_table import visible_relationships


def render(root, display, output, fps=1., cutaway_z=.75):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation,PillowWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from experiments.wind_bubble.check_adaptive_mesh_times import verify_report
    from experiments.wind_bubble.animate_adaptive_sequence import verify_encoded_frames
    if output.exists() or not np.isfinite(fps) or fps<=0: raise ValueError('Use fresh output and positive finite FPS.')
    if not np.isfinite(cutaway_z) or not 0<cutaway_z<=1: raise ValueError('Cutaway must lie in (0,1].')
    hashes={}; checked=verify_report(display/'verification.json',hashes)
    verify_report(display/'tables/verification.json',hashes)
    meta=json.loads((root/'metadata.json').read_text()); tables=display/'tables'
    rows=json.loads((tables/'group_history.json').read_text())
    events=json.loads((tables/'tracking_events.json').read_text())
    support=json.loads((tables/'conditional_support.json').read_text())
    accounting=json.loads((tables/'event_accounting.json').read_text())
    table_report=json.loads((tables/'verification.json').read_text())
    palette=segment_palette(table_report['segments']); lookup={r['node_id']:r for r in rows}
    times=np.asarray(meta['actual_times']); frames=[]
    for i in range(len(times)):
        with np.load(display/f'mesh_{i:04d}.npz') as a: frames.append({k:a[k].copy() for k in a.files})
        with np.load(root/'online'/f'surfaces_{i:04d}.npz') as a:
            np.testing.assert_array_equal(frames[-1]['original_positions'],a['positions'])
        with np.load(root/'online/tracking'/f'groups_{i:04d}.npz') as a:
            np.testing.assert_array_equal(frames[-1]['original_labels'],a['labels'])
        if float(frames[-1]['time'])!=times[i]: raise ValueError('Mesh time mismatch.')
    output.mkdir(parents=True)
    fig=plt.figure(figsize=(16,7.6),dpi=95)
    grid=fig.add_gridspec(1,2,left=.045,right=.95,bottom=.14,top=.83,
                         width_ratios=[1,1.25],wspace=.22)
    view=fig.add_subplot(grid[0,0],projection='3d')
    ga=fig.add_subplot(grid[0,1])
    title=fig.suptitle('',y=.98,fontsize=17)
    subtitle=fig.text(.5,.915,'',ha='center',fontsize=11)
    note=fig.text(.045,.035,'',fontsize=10,va='bottom')
    headers=[None]*len(frames); visibility=[]

    def update(i):
        mesh=frames[i]; now=times[i]; current=[r for r in rows if r['event']==i]
        prefix=[r for r in rows if r['event']<=i]; accepted,conditional=visible_relationships(events,support,i)
        for ax in (view,ga): ax.clear()
        mapping={r['group']:r['segment_id'] for r in current}
        v,f,vg=mesh['vertices'],mesh['faces'],mesh['vertex_groups']
        shown=f[(v[f,2]<=cutaway_z).all(axis=1)]
        if len(shown):
            colors=np.array([palette[mapping[int(g)]] for g in vg[shown[:,0]]])
            view.add_collection3d(Poly3DCollection(v[shown],facecolors=colors,edgecolors=colors,linewidths=0,
                shade=True,lightsource=matplotlib.colors.LightSource(azdeg=315,altdeg=45)))
        p=mesh['original_positions']; fallback=(p[:,2]<=cutaway_z)&~np.isin(mesh['original_labels'],mesh['approved_groups'])
        view.scatter(*p[fallback].T,color='#858585',s=3,depthshade=False)
        view.scatter(*mesh['sources'].T,marker='*',color='black',s=45,depthshade=False)
        view.set(xlim=(0,1),ylim=(0,1),zlim=(0,1),xlabel='x',ylabel='y',zlabel='z',box_aspect=(1,1,1),
                 title=f'Detected surfaces | z ≤ {cutaway_z:g} cutaway')
        view.view_init(25,-35)
        # Source labels describe the injection setup only, not ownership of nearby groups.
        for s,(pos,strength) in enumerate(zip(mesh['sources'],meta['source_strengths'])):
            view.text(*pos,f' S{s+1}:{strength:g}',fontsize=7,color='black')
        for edge in accepted:
            nodes=[lookup[n] for n in edge['parents']+edge['children']]
            cx=np.mean([lookup[edge['parents'][0]]['time'],lookup[edge['children'][0]]['time']]);cy=np.mean([n['segment_id'] for n in nodes])
            for node in nodes:
                ga.plot([node['time'],cx],[node['segment_id'],cy],c='#497b7b' if edge['status']=='shared' else '.6',ls='-' if edge['status']=='shared' else ':',lw=1)
        for edge in conditional:
            a,b=lookup[edge['parent_node']],lookup[edge['child_node']]
            ga.plot([a['time'],b['time']],[a['segment_id'],b['segment_id']],c='#e38a24',ls='--',lw=2)
        for row in prefix:
            ga.scatter(row['time'],row['segment_id'],c=[palette[row['segment_id']]],s=16,zorder=4)
        for row in current:
            ga.scatter(row['time'],row['segment_id'],facecolors='none',edgecolors='black',s=55,zorder=5)
            ga.annotate(f'G{row["segment_id"]:02d}',(row['time'],row['segment_id']),xytext=(5,0),textcoords='offset points',fontsize=7,va='center')
        ga.axvline(now,c='black',lw=.8);ga.set(xlim=(times[0]-.003,times[-1]+.018),ylim=(len(palette)-.5,-.7),xlabel='Simulation time',title='Observed group history | only available relationships')
        ga.set_yticks(range(len(palette)),[f'G{s:02d}' for s in range(len(palette))],fontsize=8);ga.grid(axis='x',alpha=.2)
        a=accounting[i]; summary=checked['summaries'][i]
        title.set_text(f'{len(meta["source_positions"])} interacting wind sources | t = {now:.2f} | event {i:02d}/{len(times)-1:02d}')
        subtitle.set_text('Unequal strengths: '+', '.join(f'{v:g}' for v in meta['source_strengths'])+' | same total prescribed input as the equal-source case')
        note.set_text(f'Detected samples: {a["detected_samples"]:,} | retained groups: {a["retained_groups"]} | conditional links visible: {len(conditional)}\n'
                      'Colors identify geometric continuation segments; G labels do not assign physical source ownership.')
        fig.canvas.draw();headers[i]=np.asarray(fig.canvas.buffer_rgba())[:90,:,:3].copy()

    movie=FuncAnimation(fig,update,frames=len(frames),interval=1000/fps,blit=False)
    path=output/'surfaces_and_history.gif'; movie.save(path,writer=PillowWriter(fps=fps),dpi=95)
    encoded=verify_encoded_frames(path,headers)
    for i in (0,9,13,14,15,len(times)-1):
        update(i);fig.savefig(output/f'event_{i:04d}.png',dpi=140)
    plt.close(fig)
    for i in range(len(times)):
        accepted,conditional=visible_relationships(events,support,i)
        visibility.append(dict(event=i,visible_event_ids=[e['event_id'] for e in accepted],visible_support_ids=[e['support_id'] for e in conditional],
                               visible_node_ids=[r['node_id'] for r in rows if r['event']<=i]))
    for p,h in hashes.items():
        if digest(p)!=h: raise ValueError('Validated input changed during animation.')
    report=dict(passed=True,**encoded,fps=fps,events=len(frames),per_event_visibility=visibility,
                conditional_first_visible_event=min((e['available_event'] for e in support),default=None),
                physical_samples_changed=False,tracking_changed=False,conditional_support_in_statistics=False,
                same_group_close_sheets_resolved=False,physical_topology_established=False,
                bounds=[[0,1]]*3,camera=[25,-35],cutaway_z=cutaway_z,panels=['detected_surfaces','observed_group_history'],
                segment_colors=[list(c) for c in palette],input_sha256=hashes,
                source_sha256={str(Path(__file__)):digest(__file__)},
                output_sha256={str(p):digest(p) for p in output.iterdir()})
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','events','decoded_frames','playback_seconds','conditional_first_visible_event')},indent=2))
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--display-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=1.)
    parser.add_argument('--cutaway-z',type=float,default=.75)
    args=parser.parse_args()
    render(args.root,args.display_dir,args.output_dir,args.fps,args.cutaway_z)
