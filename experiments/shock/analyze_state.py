"""Single-state hydrodynamic shock analysis shared by experiment runners.

Accepts an unpadded 3D state and returns the established offline diagnostic
fields as NumPy arrays. The device helper can run during integration; the host
adapter retains the established offline NumPy outputs.
Alternative estimators are retained here for exact offline compatibility.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from astronomix.option_classes.simulation_config import CARTESIAN

from astronomix._physics_modules._shock_finder.pfrommer_shock_finder import find_shocks_pfrommer
from astronomix._physics_modules._shock_finder._shock_mach import (
    _calculate_mach_at_surface, _calculate_plateau_mach_at_surface,
    _calculate_extrapolated_mach_at_surface,
)
from astronomix._physics_modules._shock_finder._shock_zones import (
    get_profile_aware_post_pre_shock_values,
    get_post_pre_sample_relative_changes,
    get_plateau_aware_post_pre_shock_values,
)
from astronomix._physics_modules._shock_finder._energy_dissipation import calculate_thermal_energy_flux


def analyze_shock_state_device(state, config, registered_variables, helper_data, *, periodic=False, periodic_halo=16,
                               _return_sample_coordinates=False):
    """JAX-only shared computations; safe to call inside a solver callback.

    Returns the baseline finder result, profile-aware Mach and flux, and the
    full profile samples (P2, P1, rho2, rho1, valid, distances). No host transfer
    or data-dependent array packing occurs here. Diagnostic alternatives remain
    in the host adapter below for backwards compatibility.
    Periodic mode appends actual center/downstream/upstream query coordinates
    in padded array-index units to the sample tuple (halo origin not removed).
    """
    if periodic:
        from experiments.shock.periodic import prepare_periodic_state,crop_result,crop_grid
        padded,extended,helper=prepare_periodic_state(state,config,registered_variables,periodic_halo)
        result,mach,flux,samples=analyze_shock_state_device(padded,extended,registered_variables,helper,
                                                        _return_sample_coordinates=True)
        shape=state.shape[1:]
        return (crop_result(result,shape,periodic_halo),crop_grid(mach,shape,periodic_halo),
                crop_grid(flux,shape,periodic_halo),tuple(crop_grid(x,shape,periodic_halo) for x in samples))
    result = find_shocks_pfrommer(
        jnp.asarray(state),
        config,
        registered_variables,
        helper_data,
    )
    profile_mach_numbers = _calculate_mach_at_surface(
        jnp.asarray(state),
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
        profile_aware=True,
    )
    profile_thermal_energy_flux = calculate_thermal_energy_flux(
        primitive_state=jnp.asarray(state),
        shock_surface=result.shock_surface_cells,
        shock_zones=result.shock_zones,
        shock_direction=result.shock_direction,
        surface_offsets=result.shock_surface_offsets,
        mach_numbers=profile_mach_numbers,
        config=config,
        registered_variables=registered_variables,
        profile_aware_sampling=True,
    )
    pressure = jnp.asarray(state)[registered_variables.pressure_index]
    density = jnp.asarray(state)[registered_variables.density_index]
    profile_samples = get_profile_aware_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        density,
        max_steps=8,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
        return_coordinates=_return_sample_coordinates,
    )
    return result, profile_mach_numbers, profile_thermal_energy_flux, profile_samples


def analyze_shock_state(state, config, registered_variables, helper_data, *, center=None,
                        periodic=False, periodic_halo=16):
    """Analyze one unpadded Cartesian hydrodynamic state.

    ``center`` defines only the radial diagnostic origin; it does not affect
    shock detection. By default it is the center of the configured box.
    ``mach_numbers`` preserves the original estimator; the primary improved
    estimate is explicitly named ``profile_aware_mach_numbers``.
    """
    if config.mhd or config.dimensionality != 3 or config.geometry != CARTESIAN:
        raise ValueError("Single-state analysis requires Cartesian 3D hydrodynamics.")
    expected_shape = tuple(helper_data.geometric_centers.shape[:-1])
    if tuple(state.shape[1:]) != expected_shape:
        raise ValueError("State must be unpadded and match the helper-data grid.")
    if periodic:
        from experiments.shock.periodic import prepare_periodic_state
        padded,extended,helper=prepare_periodic_state(state,config,registered_variables,periodic_halo)
        lengths=np.asarray(tuple(config.box_size),dtype=float)
        origin=lengths/2 if center is None else np.asarray(center,dtype=float)
        if origin.shape!=(3,) or not np.isfinite(origin).all():
            raise ValueError('center must contain three finite coordinates.')
        padding=periodic_halo*float(config.grid_spacing)
        full,offsets=_analyze_shock_state_with_offsets(padded,extended,registered_variables,helper,center=origin+padding)
        crop=tuple(slice(periodic_halo,periodic_halo+n) for n in state.shape[1:])
        result={key:value[crop] for key,value in full.items()}
        # Reconstruct on the original grid: subtracting the halo origin from
        # linspace-generated padded centers can lose precision at a seam.
        result['refined_centers']=np.mod(np.asarray(helper_data.geometric_centers)+
            float(config.grid_spacing)*offsets[crop][...,None]*result['shock_direction'],lengths)
        delta=(result['refined_centers']-origin+lengths/2)%lengths-lengths/2
        result['refined_radii']=np.linalg.norm(delta,axis=-1)
        return result
    return _analyze_shock_state_with_offsets(state,config,registered_variables,helper_data,center=center)[0]


def _analyze_shock_state_with_offsets(state,config,registered_variables,helper_data,*,center=None):
    """Keep offsets internally for precise remapping without changing host keys."""
    result, profile_mach_numbers, profile_thermal_energy_flux, profile_samples = (
        analyze_shock_state_device(state, config, registered_variables, helper_data)
    )
    plateau_mach_numbers = _calculate_plateau_mach_at_surface(
        jnp.asarray(state),
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
    )
    extrapolated_mach_numbers = _calculate_extrapolated_mach_at_surface(
        jnp.asarray(state),
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
    )
    pressure = jnp.asarray(state)[registered_variables.pressure_index]
    density = jnp.asarray(state)[registered_variables.density_index]
    (
        _,
        _,
        _,
        _,
        profile_sampling_valid,
        profile_post_distance,
        profile_pre_distance,
    ) = profile_samples
    (
        profile_post_pressure_change,
        profile_pre_pressure_change,
        profile_post_density_change,
        profile_pre_density_change,
        profile_flatness_valid,
    ) = get_post_pre_sample_relative_changes(
        result.shock_direction,
        pressure,
        density,
        profile_post_distance,
        profile_pre_distance,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    profile_flatness_valid = profile_sampling_valid & profile_flatness_valid
    (
        _,
        _,
        _,
        _,
        plateau_sampling_valid,
        plateau_post_distance,
        plateau_pre_distance,
        plateau_post_pressure_change,
        plateau_pre_pressure_change,
        plateau_post_density_change,
        plateau_pre_density_change,
    ) = get_plateau_aware_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        density,
        max_steps=8,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    surface_mask = np.asarray(result.shock_surface_cells, dtype=bool)
    surface_offsets = np.asarray(result.shock_surface_offsets)
    shock_direction = np.moveaxis(np.asarray(result.shock_direction), 0, -1)
    centers = np.asarray(helper_data.geometric_centers)
    refined_centers = centers + (
        float(config.grid_spacing)
        * surface_offsets[..., np.newaxis]
        * shock_direction
    )
    star_position = (
        np.broadcast_to(np.asarray(config.box_size, dtype=float), (3,)) / 2.0
        if center is None else np.asarray(center, dtype=float)
    )
    if star_position.shape != (3,) or not np.isfinite(star_position).all():
        raise ValueError("center must contain three finite coordinates.")
    refined_radii = np.linalg.norm(
        refined_centers - star_position,
        axis=-1,
    )
    fields = {
        "surface_mask": surface_mask,
        "refined_centers": refined_centers,
        "refined_radii": refined_radii,
        "shock_direction": shock_direction,
        "mach_numbers": np.asarray(result.mach_numbers),
        "thermal_energy_flux": np.asarray(result.thermal_energy_flux),
        "profile_aware_mach_numbers": np.asarray(
            profile_mach_numbers
        ),
        "plateau_aware_mach_numbers": np.asarray(
            plateau_mach_numbers
        ),
        "extrapolated_mach_numbers": np.asarray(
            extrapolated_mach_numbers
        ),
        "profile_sampling_valid": np.asarray(
            profile_flatness_valid, dtype=bool
        ),
        "profile_post_distance": np.asarray(profile_post_distance),
        "profile_pre_distance": np.asarray(profile_pre_distance),
        "profile_post_pressure_change": np.asarray(
            profile_post_pressure_change
        ),
        "profile_pre_pressure_change": np.asarray(
            profile_pre_pressure_change
        ),
        "profile_post_density_change": np.asarray(
            profile_post_density_change
        ),
        "profile_pre_density_change": np.asarray(
            profile_pre_density_change
        ),
        "plateau_sampling_valid": np.asarray(
            plateau_sampling_valid, dtype=bool
        ),
        "plateau_post_distance": np.asarray(plateau_post_distance),
        "plateau_pre_distance": np.asarray(plateau_pre_distance),
        "plateau_post_pressure_change": np.asarray(
            plateau_post_pressure_change
        ),
        "plateau_pre_pressure_change": np.asarray(
            plateau_pre_pressure_change
        ),
        "plateau_post_density_change": np.asarray(
            plateau_post_density_change
        ),
        "plateau_pre_density_change": np.asarray(
            plateau_pre_density_change
        ),
        "profile_aware_thermal_energy_flux": np.asarray(
            profile_thermal_energy_flux
        ),
    }
    return fields,surface_offsets
