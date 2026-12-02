"""Describe source-near sample membership using the unchanged saved graph.

Fixed diagnostic radii are context windows, not inferred bubble boundaries.
A graph path demonstrates geometric connectivity, never causal wind ownership.
No gas evolution, new detection, regrouping or temporal association is added.
"""
import argparse
from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.review_wind_pilot import review
from experiments.turbulence.wind_integration import periodic_distance


def neighborhood_counts(positions, segment_ids, source, box, radii, reference_segment):
    p = np.asarray(positions); ids = np.asarray(segment_ids); radii = np.asarray(radii,dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or ids.shape != (len(p),) or ids.dtype.kind not in 'iu'
            or not np.isfinite(p).all() or radii.ndim != 1 or not len(radii)
            or not np.isfinite(radii).all() or np.any(radii<=0) or np.any(np.diff(radii)<=0)):
        raise ValueError('Require matching finite positions/IDs and increasing positive diagnostic radii.')
    distance = periodic_distance(p,source,box)
    rows = []
    for radius in radii:
        selected = distance <= radius; count = int(selected.sum())
        reference = int((selected & (ids==reference_segment)).sum())
        unretained = int((selected & (ids<0)).sum())
        rows.append(dict(radius=float(radius), samples=count, reference_segment_samples=reference,
                         other_retained_samples=count-reference-unretained, unretained_samples=unretained,
                         reference_fraction=None if not count else reference/count,
                         unretained_fraction=None if not count else unretained/count,
                         reference_segment_total=int((ids==reference_segment).sum())))
    return rows


def connecting_path(edges, segment_ids, distances, near_radius, far_radius):
    """One shortest edge-count path in a saved retained component, if present."""
    ids = np.asarray(segment_ids); distances = np.asarray(distances); edges = np.asarray(edges)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or distances.shape != ids.shape
            or not np.isfinite(distances).all() or edges.ndim != 2 or edges.shape[1] != 2
            or edges.dtype.kind not in 'iu' or np.any(edges<0) or np.any(edges>=len(ids))
            or not 0 < near_radius < far_radius):
        raise ValueError('Invalid saved graph, distances or diagnostic radii.')
    near = (distances<=near_radius) & (ids>=0)
    if not near.any(): return None
    counts = Counter(map(int,ids[near])); segment = max(counts,key=lambda s:(counts[s],-s))
    starts = np.flatnonzero(near & (ids==segment)); start = int(starts[np.argmin(distances[starts])])
    adjacency = [[] for _ in ids]
    for a,b in edges:
        if ids[a] == ids[b] == segment:
            adjacency[a].append(int(b)); adjacency[b].append(int(a))
    queue = deque([start]); previous = {start:None}; end = None
    while queue:
        current = queue.popleft()
        if distances[current] >= far_radius:
            end = current; break
        for neighbor in sorted(adjacency[current]):
            if neighbor not in previous:
                previous[neighbor] = current; queue.append(neighbor)
    if end is None: return None
    path = []
    while end is not None:
        path.append(end); end = previous[end]
    return dict(segment_id=int(segment), source_rows=path[::-1], near_radius=near_radius, far_radius=far_radius)


def certify_path(path, positions, normals, edges, box, dx, settings):
    if path is None: return None
    positions=np.asarray(positions,dtype=float);normals=np.asarray(normals,dtype=float)
    rows = np.asarray(path['source_rows'],dtype=int); pairs = np.column_stack((rows[:-1],rows[1:]))
    saved = set(map(tuple,np.sort(edges,axis=1)))
    if not all(tuple(sorted(pair)) in saved for pair in pairs):
        raise ValueError('Path contains an edge absent from the saved graph.')
    delta = positions[rows[1:]]-positions[rows[:-1]]
    delta -= box*np.floor(delta/box+.5)
    lengths = np.linalg.norm(delta,axis=1)
    unit = normals/np.linalg.norm(normals,axis=1)[:,None]
    dots = np.einsum('ij,ij->i',unit[rows[:-1]],unit[rows[1:]])
    cutoff = float(np.cos(np.deg2rad(settings['normal_angle'])))
    bound = settings['grouping_radius_cells']*dx
    # This is certificate readback precision, not a new graph acceptance rule.
    if np.any(lengths>bound+1e-12) or np.any(dots<cutoff-1e-12):
        raise ValueError('Saved path does not satisfy the recorded edge criteria.')
    return dict(**path, edges=len(pairs), maximum_edge_length=float(lengths.max()),
                maximum_edge_length_cells=float(lengths.max()/dx),
                minimum_signed_normal_dot=float(dots.min()),
                recorded_distance_bound=bound,recorded_normal_dot_bound=cutoff,
                source_positions=positions[rows].tolist(), all_edges_certified=True)


def analyze(data, root):
    root = Path(root); frames = data['frames']; source = np.asarray(data['metadata']['wind_position'])
    ids = frames[-1]['segment_ids']; retained = Counter(map(int,ids[ids>=0]))
    if not retained: raise ValueError('No final retained group exists for this reference-network review.')
    reference = max(retained,key=lambda s:(retained[s],-s)); radii = (.15,.20,.25)
    counts = []
    for i,frame in enumerate(frames):
        for row in neighborhood_counts(frame['positions'],frame['segment_ids'],source,frame['box'],radii,reference):
            counts.append(dict(event=i,time=frame['time'],**row))
    directory = root/'online/tracking'
    settings = json.loads((directory/'metadata.json').read_text())['settings']
    with np.load(directory/f'partition_{len(frames)-1:04d}.npz',allow_pickle=False) as archive:
        labels = archive['labels'].copy(); raw = archive['raw_labels'].copy(); edges = archive['edges'].copy()
    final = frames[-1]; distance = periodic_distance(final['positions'],source,final['box'])
    with np.load(final['surface_path'],allow_pickle=False) as archive: normals = archive['normals'].copy()
    path = connecting_path(edges,ids,distance,.25,.35)
    certificate = certify_path(path,final['positions'],normals,edges,final['box'],final['dx'],settings)
    small = []
    for label in np.unique(raw[(distance<=.20)&(labels<0)]):
        in_component = raw==label; local = (distance<=.20)&in_component&(labels<0)
        small.append(dict(raw_component=int(label),nearby_samples=int(local.sum()),
                          entire_component_samples=int(in_component.sum()),
                          status='below_retained_group_size' if np.all(labels[in_component]==-1) else 'invalid_geometry'))
    reference_rows = [r for r in data['rows'] if r['segment_id']==reference]
    summary = dict(review_passed=True,simulation_evolved=False,grouping_changed=False,
                   tracking_changed=False,diagnostic_radii=list(radii),
                   radius_scope='Fixed 3D minimum-image distance windows; not measured bubble radii or wind-owned samples.',
                   reference_segment_id=reference,reference_segment_label=f'T{reference:02d}',
                   reference_selection='Largest retained segment at the final saved event; descriptive postprocessing only.',
                   reference_first_time=reference_rows[0]['time'],
                   reference_preexists_wind=reference_rows[0]['time']<data['metadata']['wind_start'],
                   wind_start=data['metadata']['wind_start'],events=len(frames),
                   final_radius_counts=[r for r in counts if r['event']==len(frames)-1],
                   near_point_to_far_point_path=certificate,
                   final_near_unretained_components=small,
                   recorded_min_group_samples=settings['min_group_samples'],
                   physical_identity_established=False,source_ownership_established=False,
                   scope='Geometric membership and a certificate from the existing graph. No causal separation, new shock identification, completeness or resolution claim.')
    return counts,summary


def render(data,counts,summary,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    fig = plt.figure(figsize=(16,10))
    grid = fig.add_gridspec(2,3,left=.055,right=.965,top=.86,bottom=.18,hspace=.48,wspace=.31)
    start = data['metadata']['wind_start']; frames = data['frames']; source = np.asarray(data['metadata']['wind_position'])
    before = max(i for i,f in enumerate(frames) if f['time']<start)
    middle = int(np.argmin([abs(f['time']-(start+frames[-1]['time'])/2) for f in frames]))
    density_norm = LogNorm(min(float(f['density'].min()) for f in frames),
                          max(float(f['density'].max()) for f in frames))
    for col,index in enumerate((before,middle,len(frames)-1)):
        ax = fig.add_subplot(grid[0,col]);frame=frames[index]
        im=ax.imshow(frame['density'].T,origin='lower',extent=(0,1,0,1),norm=density_norm,
                     cmap='Greys',interpolation='nearest')
        mask=frame['slab'];p=frame['positions'][mask]
        colors=np.asarray([segment_color(int(s)) for s in frame['segment_ids'][mask]]).reshape(-1,3)
        ax.scatter(*p[:,:2].T,c=colors,s=13,edgecolors='white',linewidths=.2)
        ax.scatter(*source[:2],marker='*',s=90,c='#f5a000' if frame['active'] else 'white',edgecolors='black',zorder=6)
        dz=frame['z']-source[2]
        if abs(dz)<.20:
            ax.add_patch(Circle(source[:2],np.sqrt(.20**2-dz**2),fill=False,ls='--',color='#00a6a6',lw=1.1))
        if frame['active']:
            ax.add_patch(Circle(source[:2],np.sqrt(max(0.,data['metadata']['injection_radius']**2-dz**2)),
                                fill=False,ls=':',color='#f5a000',lw=1.5))
        ax.set(xlim=(source[0]-.30,source[0]+.30),ylim=(source[1]-.30,source[1]+.30),
               xlabel='x',ylabel='y',title=f"Density + nearby samples | t={frame['time']:.5f}")
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.17,fraction=.05,label='Gas density | same log scale')
    ax=fig.add_subplot(grid[1,0])
    for radius in summary['diagnostic_radii']:
        values=[r for r in counts if r['radius']==radius]
        ax.plot([r['time'] for r in values],[r['samples'] for r in values],label=f'r ≤ {radius:.2f}')
    ax.axvline(start,ls=':',c='#c65d00');ax.grid(alpha=.22);ax.legend(fontsize=9)
    ax.set(title='Detections within fixed distances of source',xlabel='Actual time',ylabel='3D sample count',
           xlim=(frames[0]['time'],frames[-1]['time']))
    ax=fig.add_subplot(grid[1,1]);values=[r for r in counts if r['radius']==.20]
    time=[r['time'] for r in values]
    for key,label,color in (('reference_segment_samples',summary['reference_segment_label'],segment_color(summary['reference_segment_id'])),
                            ('unretained_samples',f"Fragments below {summary['recorded_min_group_samples']} samples",'0.4'),
                            ('other_retained_samples','Other retained segments','#d18a00')):
        percentages=[100*r[key]/r['samples'] if r['samples'] else np.nan for r in values]
        ax.plot(time,percentages,label=label,color=color)
    ax.axvline(start,ls=':',c='#c65d00');ax.grid(alpha=.22);ax.legend(fontsize=8,loc='lower left')
    ax.set(title='How nearby samples are grouped | r ≤ 0.20',xlabel='Actual time',ylabel='Fraction of nearby samples (%)',
           xlim=(frames[0]['time'],frames[-1]['time']),ylim=(-3,103))
    ax=fig.add_subplot(grid[1,2],projection='3d');frame=frames[-1]
    p=frame['positions']-source;p-=frame['box']*np.floor(p/frame['box']+.5)
    local=np.linalg.norm(p,axis=1)<=.4
    ax.scatter(*p[local].T,c='0.7',s=2,alpha=.32,linewidths=0,depthshade=False)
    certificate=summary['near_point_to_far_point_path']
    if certificate:
        raw=np.asarray(certificate['source_positions']);d=raw[1:]-raw[:-1];d-=frame['box']*np.floor(d/frame['box']+.5)
        first=raw[0]-source;first-=frame['box']*np.floor(first/frame['box']+.5)
        curve=np.vstack((first,first+np.cumsum(d,axis=0)))
        ax.plot(*curve.T,'-o',color='#c32626',ms=3,lw=2)
        for endpoint,label in ((curve[0],'near'),(curve[-1],'far')):
            ax.text(*endpoint,label,fontsize=8,color='#a51e1e')
        ax.set_title(f"One saved {summary['reference_segment_label']} graph path | {certificate['edges']} edges",fontsize=11)
    else: ax.set_title('No diagnostic near-to-far path available',fontsize=11)
    ax.scatter(0,0,0,marker='*',c='#f5a000',s=90,edgecolors='black')
    ax.set(xlim=(-.42,.42),ylim=(-.42,.42),zlim=(-.42,.42),xlabel='x − source',ylabel='y − source',zlabel='z − source')
    ax.view_init(elev=24,azim=35);ax.set_box_aspect((1,1,1))
    fig.suptitle('Near the wind source: local detections can belong to a box-wide geometric network',fontsize=16,y=.97)
    fig.text(.5,.925,'Saved 32³ pilot | star: source | cyan circle: r=0.20 diagnostic window | orange circle: active injection sphere',
             ha='center',fontsize=10,color='#455260')
    fig.text(.055,.055,'Top: fixed source-centered view of a density slice and samples within ±0.5 cell in z. Curves below count complete 3D balls.\n'
             'Radii are context windows, not bubble boundaries or wind ownership. In slices, gray samples have no retained ID; bottom-right gray points provide context.\n'
             'Red chain: accepted saved proximity/normal edges, not a physical trajectory. No detection, grouping, tracking or threshold was changed.',fontsize=10)
    fig.savefig(path,dpi=160);plt.close(fig)


def run(args):
    data=review(args.run_dir);counts,summary=analyze(data,args.run_dir)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    with (args.output_dir/'neighborhood_counts.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(counts[0]));writer.writeheader();writer.writerows(counts)
    render(data,counts,summary,args.output_dir/'wind_neighborhood_review.png')
    summary['input_sha256']=data['summary']['input_sha256']
    summary['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (Path(__file__),Path('experiments/turbulence/review_wind_pilot.py'))}
    (args.output_dir/'neighborhood_review.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if not k.endswith('sha256')},indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args())
