"""Animate saved periodic shock samples beside a matching gas-density slice.

Postprocessing only: no hydro, shock detection, mesh reconstruction or tracking.
The slice overlay contains a thin periodic slab, not a projection of every 3D
sample and not an exact intersection of a reconstructed shock surface.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.review_evolution import load_evolution


def periodic_slab_mask(positions,z,box_z,half_width):
    """Select physical samples near a plane using minimum-image z distance."""
    p=np.asarray(positions)
    if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite([z,box_z,half_width]).all()
            or box_z<=0 or half_width<=0 or half_width>box_z/2):
        raise ValueError('Require 3D positions, a finite plane and a positive slab half-width at most half the box.')
    delta=(p[:,2]-z+box_z/2)%box_z-box_z/2
    return np.isfinite(p).all(axis=1)&(np.abs(delta)<=half_width)


def display_indices(count,maximum):
    """Deterministic index thinning for display only; never change statistics."""
    if count<0 or maximum<1:
        raise ValueError('Point count must be nonnegative and display limit positive.')
    return np.linspace(0,count-1,min(count,maximum),dtype=int) if count else np.empty(0,dtype=int)


def validate_catalog(catalog,time):
    """Reject nonperiodic, duplicated or noncanonical displayed geometry."""
    if (int(catalog['schema_version'])!=4
            or str(catalog['catalog_kind'])!='periodic_unlabeled_surface_samples'
            or np.asarray(catalog['source_positions']).shape!=(0,3)):
        raise ValueError('Require a source-free periodic schema-4 surface catalog.')
    box=np.asarray(catalog['periodic_box_size'],dtype=float)
    shape=np.asarray(catalog['grid_shape']);dx=float(catalog['grid_spacing'])
    p=np.asarray(catalog['positions']);indices=np.asarray(catalog['grid_indices'])
    mach=np.asarray(catalog['mach']);valid=np.asarray(catalog['mach_valid'])
    if (box.shape!=(3,) or not np.isfinite(box).all() or (box<=0).any()
            or shape.shape!=(3,) or shape.dtype.kind not in 'iu' or (shape<=0).any()
            or not np.isfinite(dx) or dx<=0 or not np.allclose(shape*dx,box,rtol=1e-6,atol=1e-8)):
        raise ValueError('Invalid periodic grid geometry.')
    if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all()
            or np.any(p<0) or np.any(p>=box)):
        raise ValueError('Surface positions must be finite canonical periodic coordinates.')
    if (indices.shape!=p.shape or indices.dtype.kind not in 'iu' or np.any(indices<0)
            or np.any(indices>=shape) or len(np.unique(indices,axis=0))!=len(indices)):
        raise ValueError('Require unique physical source-cell indices; no halo copies.')
    if (mach.shape!=(len(p),) or valid.shape!=mach.shape or valid.dtype.kind!='b'
            or not np.array_equal(valid,np.isfinite(mach)&(mach>0))):
        raise ValueError('Mach validity flags do not match the catalog values.')
    if not np.isclose(float(catalog['time']),time,rtol=0,atol=1e-6):
        raise ValueError('Surface time differs from the history.')
    return box,shape,dx


def load_events(root,*,half_width_cells=.5):
    root=Path(root)
    flow,history,summary=load_evolution(root)
    if not np.isfinite(half_width_cells) or half_width_cells<=0:
        raise ValueError('Slab half-width in cells must be positive and finite.')
    directory=root/'online';count=len(flow['time'])
    for prefix in ('surfaces','slice'):
        if sorted(directory.glob(prefix+'_*.npz'))!=[directory/f'{prefix}_{i:04d}.npz' for i in range(count)]:
            raise ValueError('Spatial event files must match the history exactly.')
    events=[];reference=None
    for i,time in enumerate(flow['time']):
        surface_path=directory/f'surfaces_{i:04d}.npz';slice_path=directory/f'slice_{i:04d}.npz'
        with np.load(surface_path,allow_pickle=False) as c:
            box,shape,dx=validate_catalog(c,time)
            p=c['positions'].copy();mach=c['mach'].copy();valid=c['mach_valid'].copy()
        if len(p)!=int(history['surface_cells_all'][i]) or int(valid.sum())!=int(history['mach_valid_count'][i]):
            raise ValueError('Surface catalog and history population differ.')
        with np.load(slice_path,allow_pickle=False) as s:
            density=s['density'].copy();z=float(s['z_coordinate'])
            if (density.shape!=tuple(shape[:2]) or not np.isfinite(density).all() or (density<=0).any()
                    or not np.isclose(float(s['time']),time,rtol=0,atol=1e-6)
                    or not np.isclose(float(s['grid_spacing']),dx,rtol=0,atol=1e-8)
                    or not np.isfinite(z) or not 0<=z<box[2]):
                raise ValueError('Invalid or mismatching density slice.')
        if reference is None:reference=(box.copy(),shape.copy(),dx,z)
        if (not np.array_equal(box,reference[0]) or not np.array_equal(shape,reference[1])
                or dx!=reference[2] or z!=reference[3]):
            raise ValueError('Grid geometry and slice plane must stay fixed between events.')
        slab=periodic_slab_mask(p,z,box[2],half_width_cells*dx)
        events.append(dict(time=float(time),positions=p,mach=mach,valid=valid,density=density,z=z,
            slab=slab,box=box,dx=dx,surface_path=surface_path,slice_path=slice_path))
    return events,flow,history,summary


def render(root,output_dir,*,fps=2,maximum=20000,mach_max=6.,half_width_cells=.5):
    if (not np.isfinite([fps,mach_max]).all() or fps<=0 or mach_max<=0 or maximum<1):
        raise ValueError('FPS, Mach display maximum and point limit must be positive.')
    events,flow,history,summary=load_events(root,half_width_cells=half_width_cells)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation,PillowWriter
    from matplotlib.colors import Normalize,LogNorm
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    metadata=json.loads((Path(root)/'metadata.json').read_text())
    box=events[0]['box'];z=events[0]['z'];dx=events[0]['dx']
    lo=min(float(e['density'].min()) for e in events)
    hi=max(float(e['density'].max()) for e in events);hi=max(hi,lo*1.01)
    density_norm=LogNorm(lo,hi);mach_norm=Normalize(0,mach_max,clip=True)
    fig=plt.figure(figsize=(13.5,7.8))
    grid=fig.add_gridspec(1,2,left=.035,right=.90,bottom=.22,top=.81,wspace=.24)
    view=fig.add_subplot(grid[0,0],projection='3d');plane=fig.add_subplot(grid[0,1])
    title=fig.suptitle('',fontsize=17,y=.96)
    fig.text(.5,.905,f"Source-free periodic hydro | {summary['num_cells']}³ | initial pressure {metadata['initial_pressure']:g} | fixed camera and color scales",
             ha='center',fontsize=10,color='#455260')
    mach_bar=fig.add_axes((.925,.28,.015,.47))
    fig.colorbar(ScalarMappable(norm=mach_norm,cmap='viridis'),cax=mach_bar,extend='max',
                 label=f'Shock Mach (colors saturate above {mach_max:g})')
    image=plane.imshow(events[0]['density'].T,origin='lower',extent=(0,box[0],0,box[1]),
                       cmap='Greys',norm=density_norm,interpolation='nearest')
    fig.colorbar(image,ax=plane,orientation='horizontal',pad=.13,fraction=.055,label='Gas density (logarithmic color scale)')
    plane.set(xlim=(0,box[0]),ylim=(0,box[1]),xlabel='x (code units)',ylabel='y (code units)',
              title=f'XY density slice at z={z:.4f}\nShock samples within ±{half_width_cells:g} cell of the plane')
    plane.set_aspect('equal')
    info=fig.text(.04,.135,'',fontsize=10)
    fig.text(.04,.055,'Right: a gas-density slice with nearby shock samples, not a projection of all 3D points or a surface intersection.\n'
             'The faint plane at left marks the slice. Magenta ×: invalid Mach. Periodic structures can split at box edges.\n'
             'Points are detected cell samples; no smoothing, object groups, temporal identities or interpolation between saved events.',fontsize=8,color='#455260')
    overlays=[]

    def update(index):
        e=events[index];view.clear()
        chosen=display_indices(len(e['positions']),maximum)
        p=e['positions'][chosen];valid=e['valid'][chosen]
        if valid.any():view.scatter(*p[valid].T,c=e['mach'][chosen][valid],cmap='viridis',norm=mach_norm,
                                   s=3,alpha=.67,linewidths=0,depthshade=False)
        if (~valid).any():view.scatter(*p[~valid].T,c='#b000b5',marker='x',s=12,depthshade=False)
        view.add_collection3d(Poly3DCollection([[(0,0,z),(box[0],0,z),(box[0],box[1],z),(0,box[1],z)]],
                                             facecolors='0.5',edgecolors='0.5',alpha=.07,linewidths=.5))
        view.set(xlim=(0,box[0]),ylim=(0,box[1]),zlim=(0,box[2]),xlabel='x',ylabel='y',zlabel='z',
                 title='3D detected shock samples')
        view.set_box_aspect(box);view.view_init(elev=24,azim=35)
        if not len(p):view.text2D(.05,.93,'No detected shock samples',transform=view.transAxes,color='0.35')
        image.set_data(e['density'].T)
        for artist in overlays:artist.remove()
        overlays.clear()
        selected=e['slab'];usable=selected&e['valid'];invalid=selected&~e['valid']
        if usable.any():
            overlays.append(plane.scatter(*e['positions'][usable,:2].T,c=e['mach'][usable],norm=mach_norm,
                cmap='viridis',s=12,linewidths=.25,edgecolors='white',alpha=.9))
        if invalid.any():overlays.append(plane.scatter(*e['positions'][invalid,:2].T,c='#b000b5',marker='x',s=22))
        title.set_text(f"Periodic turbulence: gas and detected shocks | t = {e['time']:.3f} | event {index+1}/{len(events)}")
        clipped=int((e['valid']&(e['mach']>mach_max)).sum())
        info.set_text(f"All surface samples: {len(e['positions']):,} | displayed in 3D: {len(chosen):,} | nearby slice samples: {int(selected.sum()):,}\n"
                      f"Invalid Mach samples: {int((~e['valid']).sum()):,} | above Mach color limit: {clipped:,} (retained) | gas RMS local Mach: {flow['rms_local_mach'][index]:.2f}")
        return []

    animation=FuncAnimation(fig,update,frames=len(events),interval=1000/fps,blit=False,repeat=True)
    gif_path=output_dir/'periodic_turbulence_spatial.gif'
    animation.save(gif_path,writer=PillowWriter(fps=fps),dpi=110)
    nonempty=[i for i,e in enumerate(events) if len(e['positions'])]
    keyframes=sorted({0,nonempty[0] if nonempty else 0,int(np.argmax(history['surface_cells_all'])),len(events)-1})
    for i in keyframes:update(i);fig.savefig(output_dir/f'preview_{i:04d}.png',dpi=140)
    plt.close(fig)
    from PIL import Image
    durations=[]
    with Image.open(gif_path) as gif:
        if gif.n_frames!=len(events):raise AssertionError('GIF must retain one decoded frame per saved event.')
        size=gif.size
        for i in range(gif.n_frames):gif.seek(i);gif.load();durations.append(gif.info.get('duration',0))
    inputs=[Path(root)/name for name in ('metadata.json','online/flow_history.csv','online/history.csv')]
    inputs.extend(e[key] for e in events for key in ('surface_path','slice_path'))
    inputs.extend(sorted((Path(root)/'online').glob('histograms_*.npz')))
    report=dict(passed=True,events=len(events),decoded_frames=len(events),times=[e['time'] for e in events],
        fps=fps,frame_size=list(size),frame_durations_ms=durations,total_duration_ms=sum(durations),
        fixed_box=box.tolist(),fixed_camera=dict(elevation=24,azimuth=35),
        fixed_density_color_limits=[lo,hi],density_color_scale='logarithmic',fixed_mach_color_limits=[0,mach_max],
        mach_color_clipping_is_display_only=True,slice_z=z,slab_half_width_cells=half_width_cells,
        slab_selection='minimum-image distance to the saved XY slice; not exact surface intersection',
        all_surface_samples=[len(e['positions']) for e in events],
        displayed_3d_samples=[len(display_indices(len(e['positions']),maximum)) for e in events],
        slice_slab_samples=[int(e['slab'].sum()) for e in events],
        samples_above_mach_color_limit=[int((e['valid']&(e['mach']>mach_max)).sum()) for e in events],
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('review_evolution.py'))},
        preview_events=keyframes,simulation_evolved=False,shock_finder_rerun=False,mesh_reconstructed=False,
        group_tracking_enabled=False,playback='one frame per saved event; no temporal interpolation or persistent sample identities')
    (output_dir/'render_metadata.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:report[key] for key in ('passed','events','decoded_frames','frame_size','total_duration_ms','slice_z','slice_slab_samples')},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=2)
    parser.add_argument('--max-points',type=int,default=20000)
    parser.add_argument('--mach-max',type=float,default=6.)
    parser.add_argument('--slab-half-width-cells',type=float,default=.5)
    args=parser.parse_args()
    render(args.run_dir,args.output_dir,fps=args.fps,maximum=args.max_points,
           mach_max=args.mach_max,half_width_cells=args.slab_half_width_cells)
