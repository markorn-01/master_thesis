"""Analyze one saved gas state; validate periodic catalogs without new hydro."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import get_helper_data
from experiments.shock.analyze_state import analyze_shock_state_device
from experiments.turbulence.run_hydro_pilot import argument_parser as pilot_parser,build_problem
from experiments.turbulence.audit_pilot_comparison import array_difference
from experiments.wind_bubble.run_two_bubbles import CollisionWriter


def interpolate_periodic(field,points,dx):
    """Independent float64 trilinear readback of a cell-centered periodic grid."""
    q=np.asarray(points)/dx-.5
    lower=np.floor(q).astype(int);frac=q-lower
    values=np.zeros(len(q));shape=np.asarray(field.shape)
    for corner in np.ndindex(2,2,2):
        corner=np.asarray(corner)
        indices=(lower+corner)%shape
        weight=np.prod(np.where(corner,frac,1-frac),axis=1)
        values+=weight*field[tuple(indices.T)]
    return values


def run(args):
    with np.load(args.state_path) as archive:
        gas=archive['state'];time=float(archive['time'])
    if gas.ndim!=4 or gas.shape[0]!=5 or len(set(gas.shape[1:]))!=1 or gas.shape[1]<16:
        raise ValueError('Supply a saved unpadded five-field cubic hydro state of at least 16 cubed.')
    if not np.isfinite(gas).all() or (gas[[0,4]]<=0).any():
        raise ValueError('Saved gas must be finite with positive density and pressure.')
    n=gas.shape[1]
    setup=pilot_parser().parse_args(['--num-cells',str(n)])
    _,config,_,registry=build_problem(setup)
    helper=get_helper_data(config);centers=np.asarray(helper.geometric_centers)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    state=jnp.asarray(gas)
    summaries={};periodic_catalog=None;periodic_samples=None
    for name,periodic in (('native',False),('periodic',True)):
        evaluate=jax.jit(lambda s:analyze_shock_state_device(s,config,registry,helper,periodic=periodic))
        result,mach,flux,samples=evaluate(state)
        values=[np.asarray(x) for x in (result.shock_surface_cells,result.shock_surface_offsets,
            result.shock_direction,mach,flux,samples[2],samples[3],samples[4],samples[5],samples[6])]
        if periodic:
            values.extend(np.asarray(x) for x in samples[7:10])
        writer=CollisionWriter(args.output_dir/name,centers,config.grid_spacing,sources=(),
                               periodic_box=tuple(config.box_size) if periodic else None)
        try:
            writer.receive(time,*values,gas[0,:,:,n//2],gas[4,:,:,n//2])
        finally:
            writer.close()
        with np.load(args.output_dir/name/'surfaces_0000.npz') as archive:
            catalog={key:archive[key] for key in archive.files}
        summaries[name]=dict(surface_samples=len(catalog['positions']),
            outer_layer_surface_samples=int(np.any((catalog['grid_indices']==0)|(catalog['grid_indices']==n-1),axis=1).sum()),
            sampling_valid=int(catalog['sampling_valid'].sum()),
            mach_median=float(np.median(catalog['mach'][catalog['mach_valid']])) if catalog['mach_valid'].any() else None)
        if periodic:
            periodic_catalog=catalog
            mask=values[0]
            periodic_samples=[np.asarray(v)[mask] for v in samples[:7]]
    c=periodic_catalog
    coordinate_checks={}
    for name in ('positions','upstream_positions','downstream_positions'):
        known=np.isfinite(c[name]).all(axis=1)
        coordinate_checks[name]=bool(np.all((c[name][known]>=0)&(c[name][known]<1))
            and np.array_equal(c[name],np.mod(c[name+'_unwrapped'],1.),equal_nan=True))
    valid=c['sampling_valid'] & c['sample_positions_valid']
    geometry={}
    for side,pressure_index,density_key in (('upstream',1,'rho_upstream'),('downstream',0,'rho_downstream')):
        points=c[side+'_positions'][valid]
        geometry[side+'_density']=array_difference(interpolate_periodic(gas[0],points,config.grid_spacing),c[density_key][valid])
        geometry[side+'_pressure']=array_difference(interpolate_periodic(gas[4],points,config.grid_spacing),periodic_samples[pressure_index][valid])
    checks=dict(geometry_reconstruction_passes_original_tolerance=bool(valid.any() and all(r['passed'] for r in geometry.values())),
        canonical_coordinates=all(coordinate_checks.values()),
        all_selected_surface_samples_exported=(summaries['periodic']['surface_samples']==int(np.asarray(result.shock_surface_cells).sum())))
    sources=[Path(__file__),Path('experiments/shock/analyze_state.py'),Path('experiments/shock/periodic.py'),
             Path('experiments/wind_bubble/run_two_bubbles.py'),Path('experiments/wind_bubble/sparse_surfaces.py'),
             *Path('astronomix/_physics_modules/_shock_finder').glob('*.py')]
    report=dict(input_state_path=str(args.state_path),input_file_sha256=hashlib.sha256(args.state_path.read_bytes()).hexdigest(),
        input_gas_sha256=hashlib.sha256(gas.tobytes()).hexdigest(),state_time=time,num_cells=n,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        backend=jax.default_backend(),jax=jax.__version__,simulation_evolved=False,
        comparisons=summaries,coordinate_checks=coordinate_checks,geometry=geometry,checks=checks,
        scope='Same fixed saved gas state analyzed two ways; no new simulation, physical convergence or periodic tracking validation.')
    (args.output_dir/'periodic_readback.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not all(checks.values()):
        raise AssertionError('Periodic geometry readback failed; inspect periodic_readback.json.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args())
