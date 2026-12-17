"""Review adjacent periodic matches without inventing persistent group IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_groups import load_group_frames,ranked_groups
from experiments.turbulence.match_periodic import event_key,accepted_keys


def load_records(directory):
    directory=Path(directory);report=json.loads((directory/'verification.json').read_text())
    if not report['passed']:raise ValueError('Matching verification did not pass.')
    for path,expected in {**report['input_sha256'],**report['source_sha256']}.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError('Changed matching input/source: '+path)
    records=[]
    for child in range(1,report['events']):
        path=directory/f'interval_{child:04d}.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=report['interval_sha256'][path.name]:
            raise ValueError('Changed interval record.')
        records.append(json.loads(path.read_text()))
    return records,report


def render(root,groups,matches,output):
    events,_=load_group_frames(root,groups);records,report=load_records(matches)
    if len(events)!=report['events']:raise ValueError('Geometry and match schedules differ.')
    for i,r in enumerate(records):
        if r['parent_time']!=events[i]['time'] or r['child_time']!=events[i+1]['time']:
            raise ValueError('Geometry and interval times differ.')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    palette=list(plt.get_cmap('tab10').colors)+list(plt.get_cmap('Dark2').colors)
    styles=dict(shared=('#218749','-',2.2),specific=('#d88900','--',1.8),tied=('#8a49b4','--',1.5),rejected=('.75',':',1.0))
    legend=[Line2D([],[],color=v[0],ls=v[1],lw=v[2],label=label) for key,label in
            [('shared','Accepted at both gates'),('specific','Accepted only at larger gate'),
             ('tied','Tied: not accepted'),('rejected','Qualified but not selected')] for v in [styles[key]]]

    def cloud(ax,event):
        labels=event['periodic_labels'];p=event['positions'];colors=np.tile([.65,.65,.65,1.],(len(p),1))
        for rank,(group,_) in enumerate(ranked_groups(labels)):colors[labels==group]=(*palette[rank],1.)
        ax.scatter(*p.T,c=colors,s=2.5,alpha=.7,linewidths=0,depthshade=False)
        box=event['box'];ax.set(xlim=(0,box[0]),ylim=(0,box[1]),zlim=(0,box[2]),xlabel='x',ylabel='y',zlabel='z')
        ax.view_init(elev=24,azim=35);ax.set_box_aspect(box)
        ax.set_title(f"t={event['time']:.3f}: {len(ranked_groups(labels))} spatial groups, {len(p):,} samples")

    def diagram(ax,interval,mode,a,b):
        small,large=interval['gates'];result=large[mode]
        shared=accepted_keys(small[mode])&accepted_keys(large[mode])
        accepted=set(result['selection']['accepted']);tied=set(result['selection']['ambiguous'])
        parent_ids=[row['parent_group'] for row in result['parents']]
        child_ids=[row['child_group'] for row in result['children']]
        ys=lambda ids:dict(zip(ids,np.linspace(.84,.16,len(ids)) if len(ids)>1 else [.5]))
        left,right=ys(parent_ids),ys(child_ids)
        for index,candidate in enumerate(result['candidates']):
            key=event_key(candidate)
            style='shared' if key in shared else 'specific' if index in accepted else 'tied' if index in tied else 'rejected'
            color,ls,lw=styles[style]
            for p in candidate['parents']:
                for c in candidate['children']:
                    ax.plot([.27,.73],[left[p],right[c]],color=color,ls=ls,lw=lw,zorder=1)
        for side,rows,points,x,event,field in (
                ('A',result['parents'],left,.27,a,'parent_group'),('B',result['children'],right,.73,b,'child_group')):
            for row in rows:
                group=row[field];status=row['status'];count=int((event['periodic_labels']==group).sum())
                color='#218749' if status=='assigned' else '#8a49b4' if status=='ambiguous' else '#b44b40'
                ax.scatter([x],[points[group]],color=color,s=45,zorder=3)
                ax.text(x-.025 if side=='A' else x+.025,points[group],f'{side}:g{group}\n{count:,} samples\n{status}',
                    ha='right' if side=='A' else 'left',va='center',fontsize=8,color=color)
        summary=large[mode+'_summary']
        ax.set(xlim=(0,1),ylim=(0,1),title=f"{'Ordinary' if mode=='native' else 'Periodic'} temporal distances\n{len(shared)} shared; {summary['accepted_events']-len(shared)} larger-gate-only events")
        ax.text(.5,.015,'Node layout is schematic; absent line = no admitted candidate.',ha='center',fontsize=8,color='.4')
        ax.axis('off')

    for child in report['review_child_events']:
        a,b=events[child-1:child+1];record=records[child-1]
        fig=plt.figure(figsize=(14,10));grid=fig.add_gridspec(2,2,left=.04,right=.96,bottom=.15,top=.85,hspace=.22)
        cloud(fig.add_subplot(grid[0,0],projection='3d'),a)
        cloud(fig.add_subplot(grid[0,1],projection='3d'),b)
        diagram(fig.add_subplot(grid[1,0]),record,'native',a,b)
        diagram(fig.add_subplot(grid[1,1]),record,'periodic',a,b)
        fig.suptitle(f"Adjacent geometric matching: t={a['time']:.3f} → {b['time']:.3f}",fontsize=16,y=.96)
        fig.text(.5,.905,'Both matching modes use the SAME periodic spatial groups; top colors reset by size rank and are not temporal identities.',
                 ha='center',fontsize=10,color='#455260')
        fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.075),ncol=4,fontsize=9,frameon=False)
        fig.text(.04,.025,'Fixed gates: 1.5/64 and 2.5/64 code units (0.75 and 1.25 cells on this 32³ grid). No threshold tuning.\n'
                 'Coverage ≥50% in both directions; signed-normal limit 60°. Shared means gate agreement, not proven physical ancestry. Red nodes are unmatched.',fontsize=9,color='#455260')
        fig.savefig(output/f'interval_{child:04d}.png',dpi=140);plt.close(fig)

    times=np.array([r['child_time'] for r in records])
    periodic=[r['gates'][1]['periodic_summary'] for r in records]
    native=[r['gates'][1]['native_summary'] for r in records]
    shared=np.array([len(accepted_keys(r['gates'][0]['periodic'])&accepted_keys(r['gates'][1]['periodic'])) for r in records])
    accepted=np.array([r['accepted_events'] for r in periodic])
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),sharex=True)
    axes[0].plot(times,shared,'o-',label='Accepted at both gates',color=styles['shared'][0])
    axes[0].plot(times,accepted-shared,'s--',label='Larger-gate only',color=styles['specific'][0])
    axes[0].set(title='Periodic accepted events',ylabel='Events per interval');axes[0].legend(fontsize=8)
    axes[1].plot(times,[r['unmatched_children'] for r in periodic],'o-',label='Unmatched child groups')
    axes[1].plot(times,[r['ambiguous_candidates'] for r in periodic],'s--',label='Tied candidates')
    axes[1].set(title='Remaining gaps at larger gate',ylabel='Count per interval');axes[1].legend(fontsize=8)
    axes[2].plot(times,[r['accepted_events'] for r in native],'o-',label='Ordinary distances')
    axes[2].plot(times,accepted,'s--',label='Periodic distances')
    axes[2].set(title='Same spatial groups, larger gate',ylabel='Accepted events per interval');axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2);ax.set_xlabel('Child-event simulation time')
    fig.suptitle('Periodic adjacent matching: accepted relations and explicit gaps',fontsize=15)
    fig.text(.5,.025,'Counts are geometric association events/group observations, not numbers of physical shocks or persistent objects. No delayed support or segment IDs.',ha='center',fontsize=9,color='#455260')
    fig.tight_layout(rect=(0,.08,1,.92));fig.savefig(output/'matching_overview.png',dpi=150);plt.close(fig)
    summary=dict(passed=True,events=len(events),adjacent_intervals=len(records),
        periodic_shared_events=int(shared.sum()),periodic_larger_gate_only_events=int((accepted-shared).sum()),
        periodic_larger_gate_accepted_events=int(accepted.sum()),ordinary_larger_gate_accepted_events=sum(r['accepted_events'] for r in native),
        periodic_larger_gate_tied_candidates=sum(r['ambiguous_candidates'] for r in periodic),
        periodic_larger_gate_rejected_qualified_candidates=sum(r['rejected_qualified_candidates'] for r in periodic),
        periodic_larger_gate_unmatched_child_observations=sum(r['unmatched_children'] for r in periodic),
        reviewed_child_events=report['review_child_events'],persistent_ids_assigned=False,
        input_verification_sha256=hashlib.sha256((Path(matches)/'verification.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Review of checked adjacent geometric associations. No full tracking, physical identity or ancestry claim.')
    (output/'review_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2));return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('groups_dir',type=Path);parser.add_argument('matches_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();render(args.run_dir,args.groups_dir,args.matches_dir,args.output_dir)
