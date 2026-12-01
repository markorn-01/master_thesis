"""Opt-in periodic geometry for the existing local Cartesian shock analysis."""
import jax.numpy as jnp
import numpy as np

from astronomix import finalize_config,get_helper_data
from astronomix.option_classes.simulation_config import CARTESIAN,BoundarySettings,PERIODIC_BOUNDARY
from astronomix._physics_modules._shock_finder._data_structures import ShockFinderResult


DEFAULT_HALO=16


def prepare_periodic_state(state,config,registry,halo=DEFAULT_HALO):
    """Supply neighbors for the bounded primary and diagnostic samplers.

    Sixteen cells cover the current eight-cell searches, exterior candidate
    offsets, interpolation neighbors and relative-change probes. If those
    stencil bounds change, this bound must be reviewed. No hydro is advanced.
    """
    if (config.mhd or config.dimensionality!=3 or config.geometry!=CARTESIAN
            or config.wind_config.stellar_wind):
        raise ValueError('Periodic shock analysis currently requires source-free Cartesian 3D hydrodynamics.')
    settings=config.boundary_settings
    if not isinstance(settings,BoundarySettings) or not all(
            side.left_boundary==PERIODIC_BOUNDARY and side.right_boundary==PERIODIC_BOUNDARY
            for side in settings):
        raise ValueError('Periodic shock analysis requires periodic gas boundaries on all axes.')
    if not isinstance(halo,int) or isinstance(halo,bool) or halo<DEFAULT_HALO:
        raise ValueError('Periodic analysis requires a static halo of at least sixteen cells.')
    if state.ndim!=4 or state.shape[0]!=5 or min(state.shape[1:])<16:
        raise ValueError('Periodic analysis requires five gas fields on an unpadded grid of at least 16 cells per axis.')
    shape=tuple(state.shape[1:])
    if not isinstance(config.num_cells,tuple) or shape!=tuple(config.num_cells):
        raise ValueError('Periodic analysis requires an unpadded state matching the finalized grid.')
    lengths=np.asarray(tuple(config.box_size),dtype=float)
    extended_lengths=lengths+2*halo*float(config.grid_spacing)
    extended_shape=(state.shape[0],*(size+2*halo for size in shape))
    extended=finalize_config(config._replace(box_size=type(config.box_size)(*extended_lengths)),extended_shape)
    padded=jnp.pad(jnp.asarray(state),((0,0),(halo,halo),(halo,halo),(halo,halo)),mode='wrap')
    return padded,extended,get_helper_data(extended)


def crop_grid(field,shape,halo):
    crop=tuple(slice(halo,halo+n) for n in shape)
    return field[(slice(None),*crop)] if field.ndim==4 else field[crop]


def crop_result(result,shape,halo):
    surface=crop_grid(result.shock_surface_cells,shape,halo)
    return ShockFinderResult(shock_surface_cells=surface,
        shock_surface_offsets=crop_grid(result.shock_surface_offsets,shape,halo),
        shock_direction=crop_grid(result.shock_direction,shape,halo),
        mach_numbers=crop_grid(result.mach_numbers,shape,halo),
        thermal_energy_flux=crop_grid(result.thermal_energy_flux,shape,halo),
        shock_zones=crop_grid(result.shock_zones,shape,halo),
        num_shocks=jnp.sum(surface,dtype=jnp.int32),
        shock_ids=crop_grid(result.shock_ids,shape,halo),
        shock_zone_ids=crop_grid(result.shock_zone_ids,shape,halo))
