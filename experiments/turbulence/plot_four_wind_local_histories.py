"""Show compact group histories selected by fixed source-neighborhood counts.

Selection is for display only: the most represented retained segment within
0.125 of each source at the final event. Curves use the full geometric group,
not a source-owned energy estimate. No new detection, grouping or gas evolution.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_tracked_run import bind_segments
from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.four_wind_integration import validate_four_wind_catalog
from experiments.turbulence.review_live_energy import check_fingerprints
from experiments.turbulence.review_periodic_power import load_catalog
from experiments.turbulence.review_periodic_energy import energy_links
from experiments.turbulence.tracking_products import load_delta
from experiments.turbulence.wind_energy_products import load_energy_event
from experiments.turbulence.wind_integration import periodic_distance


def plot(run_dir, review_dir, output):
    root=Path(run_dir);review=Path(review_dir);output=Path(output)
    checked=json.loads((review/'local_review.json').read_text())
    if not checked['review_passed']:raise ValueError('Require accepted copied-data review.')
    check_fingerprints(checked['input_sha256']);check_fingerprints(checked['source_sha256'])
    meta=json.loads((root/'metadata.json').read_text());count=len(meta['actual_times']);last=count-1
    catalog=load_catalog(root/'online'/f'surfaces_{last:04d}.npz');box,_,_=validate_four_wind_catalog(catalog)
    delta=load_delta(root/'online/tracking',last)
    with np.load(root/'online/tracking'/f'partition_{last:04d}.npz') as data:labels=data['labels'].copy()
    ids=bind_segments(dict(time=float(catalog['time']),positions=catalog['positions']),delta,labels,last)
    chosen=[]
    for i,source in enumerate(meta['source_positions']):
        local=periodic_distance(catalog['positions'],source,box)<=.125
        groups,counts=np.unique(ids[local&(ids>=0)],return_counts=True)
        if not len(groups):raise ValueError('No retained samples in a fixed source neighborhood; do not infer a local history.')
        segment=int(groups[np.argmax(counts)])
        chosen.append(dict(source=i+1,segment_id=segment,local_samples=int(counts.max()),radius=.125))
    if len({r['segment_id'] for r in chosen})!=4:
        raise ValueError('Neighborhoods share a segment; do not display them as four separate histories.')
    sequence=[load_energy_event(root/'online/tracking/energy',i) for i in range(count)]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    with plt.rc_context({'font.size':12}):
        fig,axes=plt.subplots(2,1,figsize=(8,7.5),sharex=True)
        for choice in chosen:
            segment=choice['segment_id'];color=segment_color(segment)
            rows=[r for event in sequence for r in event if r['segment_id']==segment]
            label=f'T{segment:02d} near S{choice["source"]}'
            axes[0].plot([r['time'] for r in rows],[np.nan if r['measured_power'] is None else r['measured_power'] for r in rows],
                         '-',color=color,label=label)
            for full in (True,False):
                points=[r for r in rows if r['measured_power'] is not None and r['fully_usable']==full]
                axes[0].scatter([r['time'] for r in points],[r['measured_power'] for r in points],s=13,
                    edgecolors=[color],facecolors=[color] if full else 'none')
            for strict,style in ((False,'-'),(True,'--')):
                for x,y in energy_links(rows,strict=strict):axes[1].plot(x,y,style,color=color,lw=1.5)
            available=[r for r in rows if r['usable_surface_measurement_available']]
            axes[1].plot([r['time'] for r in available],[r['cumulative_usable_surface_energy'] for r in available],'o',color=color,ms=3)
            choice.update(first_time=rows[0]['time'],last_time=rows[-1]['time'],observations=len(rows),
                accumulated_measured_energy=rows[-1]['cumulative_usable_surface_energy'],
                included_duration=rows[-1]['usable_surface_covered_duration'])
        axes[0].set(title='Instantaneous measured group power',ylabel='Power (code units)')
        axes[0].legend(ncol=2,fontsize=10)
        axes[1].set(title='Accumulated measured dissipated energy',ylabel='Energy (code units)',xlabel='Actual simulation time')
        axes[1].legend(handles=[Line2D([],[],c='0.25',label='Usable surface'),Line2D([],[],c='0.25',ls='--',label='Strict')],fontsize=10)
        for ax in axes:
            ax.set_xlim(min(meta['source_start_times']),meta['t_end']);ax.grid(alpha=.22)
        fig.suptitle(f"Compact near-source geometric histories | {meta['num_cells']}³ | {meta['backend']}",fontsize=14)
        fig.text(.10,.025,'Full-group measurements; proximity does not establish source ownership.\n'
                 'Open power points: partial measurements. Energy starts at first usable observation; gaps stay excluded.',fontsize=9)
        fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(output,dpi=160);plt.close(fig)
    record=dict(render_passed=True,selected_neighborhoods=chosen,source_ownership_established=False,
        selection='Final-event most-represented retained segment within fixed periodic radius 0.125; require four distinct segments.',
        power_and_energy_scope='Full geometric segments; no source attribution, new grouping or gas evolution.',
        review_sha256=hashlib.sha256((review/'local_review.json').read_bytes()).hexdigest(),
        source_sha256={str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir',type=Path)
    p.add_argument('--review-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(plot(args.run_dir,args.review_dir,args.output),indent=2))
