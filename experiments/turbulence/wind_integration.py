"""Opt-in single-source adapters; source-free periodic paths remain strict.

Reuse the existing EI source, hydro loop, periodic gas analyzer and geometric
tracker. Schema 5 records the wind geometry and activation separately from
unlabeled shock geometry. No source ownership or radial shock identity is added.
"""
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import get_helper_data
from astronomix.option_classes.simulation_config import FORWARDS, ON_DEVICE, PERIODIC_ROLL, FINITE_VOLUME
from astronomix._modules._stellar_wind.stellar_wind_options import EI
from astronomix.time_stepping.time_integration import (
    _prepare_padded_state, _build_initial_loop_state, _integrate_core)
from experiments.turbulence.separate_evolution import HydroAdvance
from experiments.turbulence.animate_spatial import validate_catalog
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from experiments.turbulence.tracking_products import PeriodicTrackingProducts
from experiments.turbulence.run_hydro_pilot import PilotWriter
from experiments.wind_bubble.run_two_bubbles import CollisionWriter, make_catalog


def periodic_distance(positions, source, box):
    delta = np.asarray(positions)-np.asarray(source)
    delta -= np.asarray(box)*np.floor(delta/np.asarray(box)+.5)
    return np.linalg.norm(delta, axis=-1)


def wind_catalog(time, fields, centers, dx, box, position, radius, start):
    # Construct every periodic sample from the actual device query coordinates
    # before selecting rows. Source flags must use these same coordinates.
    catalog, total = make_catalog(time, fields[:10], centers, dx, sources=(),
                                 periodic_box=box, sample_coordinates=fields[10:13])
    active = float(time) >= float(start)
    distances = periodic_distance(catalog['positions'], position, box)
    keep = distances > radius if active else np.ones(len(distances), dtype=bool)
    sample_keys = ('grid_indices', 'positions', 'normals', 'mach', 'thermalization_flux',
                   'rho_upstream', 'rho_downstream', 'density_jump', 'sampling_valid',
                   'density_jump_valid', 'upstream_positions', 'downstream_positions',
                   'sample_positions_valid', 'source_distances', 'upstream_inside_sources',
                   'downstream_inside_sources', 'upstream_inside_any_source',
                   'downstream_inside_any_source', 'mach_valid', 'thermalization_flux_valid',
                   'positions_unwrapped', 'upstream_positions_unwrapped', 'downstream_positions_unwrapped')
    for key in sample_keys:
        catalog[key] = catalog[key][keep]
    catalog['source_distances'] = distances[keep, None]
    for side in ('upstream', 'downstream'):
        flags = (active & catalog['sample_positions_valid'] &
                 (periodic_distance(catalog[side+'_positions'], position, box) <= radius))
        catalog[side+'_inside_sources'] = flags[:, None]
        catalog[side+'_inside_any_source'] = flags
    catalog.update(schema_version=np.asarray(5, dtype=np.int32),
                   catalog_kind=np.asarray('periodic_wind_surface_samples'),
                   source_positions=np.asarray(position, dtype=float)[None, :],
                   source_start_times=np.asarray([start], dtype=float),
                   source_active=np.asarray([active], dtype=bool),
                   injection_radius=np.asarray(radius),
                   selection=np.asarray('all detections before activation; refined positions outside active injection sphere afterward'))
    return catalog, total


def validate_wind_catalog(catalog):
    if int(catalog['schema_version']) != 5 or str(catalog['catalog_kind']) != 'periodic_wind_surface_samples':
        raise ValueError('Require a periodic single-wind schema-5 catalog.')
    # The source-free validator still checks geometry and uniqueness. Only its
    # explicit source/schema restriction is adapted, never its numerical checks.
    geometry = dict(catalog, schema_version=np.asarray(4),
                    catalog_kind=np.asarray('periodic_unlabeled_surface_samples'),
                    source_positions=np.empty((0, 3)))
    box, shape, dx = validate_catalog(geometry, float(catalog['time']))
    sources = np.asarray(catalog['source_positions']); starts = np.asarray(catalog['source_start_times'])
    active = np.asarray(catalog['source_active']); radius = float(catalog['injection_radius'])
    if (sources.shape != (1, 3) or not np.isfinite(sources).all() or np.any(sources < 0)
            or np.any(sources >= box) or starts.shape != (1,) or not np.isfinite(starts).all()
            or starts[0] < 0 or active.shape != (1,) or active.dtype.kind != 'b'
            or bool(active[0]) != (float(catalog['time']) >= starts[0])
            or not np.isfinite(radius) or not 0 < radius < min(box)/2):
        raise ValueError('Invalid single-source geometry or activation.')
    p = np.asarray(catalog['positions']); n = np.asarray(catalog['normals'])
    known = np.asarray(catalog['sample_positions_valid'])
    if (known.shape != (len(p),) or known.dtype.kind != 'b' or n.shape != p.shape
            or not np.isfinite(n).all() or np.any(np.linalg.norm(n, axis=1) <= 0)):
        raise ValueError('Invalid endpoint validity or normals.')
    distance = periodic_distance(p, sources[0], box)
    if (np.asarray(catalog['source_distances']).shape != (len(p), 1)
            or not np.array_equal(catalog['source_distances'], distance[:, None])
            or (active[0] and np.any(distance <= radius))):
        raise ValueError('Source selection or distances differ from periodic geometry.')
    for side in ('upstream', 'downstream'):
        endpoints = np.asarray(catalog[side+'_positions'])
        if (endpoints.shape != p.shape or np.any(known & ~np.isfinite(endpoints).all(axis=1))
                or np.any(np.isfinite(endpoints) & ((endpoints < 0) | (endpoints >= box)))):
            raise ValueError('Known endpoints must be finite and finite coordinates must be canonical.')
        expected = active[0] & known & (periodic_distance(endpoints, sources[0], box) <= radius)
        flags = np.asarray(catalog[side+'_inside_any_source'])
        by_source = np.asarray(catalog[side+'_inside_sources'])
        if (flags.dtype.kind != 'b' or flags.shape != expected.shape
                or not np.array_equal(flags, expected) or by_source.shape != (len(p), 1)
                or by_source.dtype.kind != 'b' or not np.array_equal(by_source[:, 0], expected)):
            raise ValueError('Source-overlap flags differ from actual endpoint geometry.')
    return box, shape, dx


class WindStreamingShockHistory(PeriodicStreamingShockHistory):
    """Same geometric model, preserving actual source-overlap statistics."""
    def _prepare_catalog(self, source):
        box, shape, dx = validate_wind_catalog(source)
        keys = ('positions', 'normals', 'mach', 'mach_valid',
                'upstream_inside_any_source', 'downstream_inside_any_source')
        result = {key:np.array(source[key], copy=True, order='C') for key in keys}
        result.update(time=float(source['time']), grid_spacing=dx,
                      periodic_box_size=box.copy(), grid_shape=shape.copy())
        return result

    def push(self, catalog):
        context = tuple(np.asarray(catalog[k]).tobytes() for k in
                        ('source_positions', 'source_start_times', 'injection_radius'))
        if hasattr(self, '_source_context') and context != self._source_context:
            raise ValueError('Source geometry and activation must remain fixed.')
        result = super().push(catalog)
        self._source_context = context
        return result


class WindTrackingProducts(PeriodicTrackingProducts):
    _tracker_type = WindStreamingShockHistory

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = Path(__file__)
        self.metadata.update(catalog_scope='periodic_single_wind_schema5',
                             source_ownership_established=False)
        self.metadata['source_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        self._write_metadata()


class WindCollisionWriter(CollisionWriter):
    def __init__(self, path, centers, dx, box, position, radius, start):
        super().__init__(path, centers, dx, sources=(), periodic_box=box)
        self.wind_geometry = (box, position, radius, start)

    def _make_catalog(self, time, fields):
        return wind_catalog(time, fields, self.centers, self.dx, *self.wind_geometry)


class WindPilotWriter(PilotWriter):
    def __init__(self, path, centers, dx, box, position, radius, start, *, track=False, support_backend='batched'):
        self.primary = WindCollisionWriter(path, centers, dx, box, position, radius, start)
        self.path = Path(path); self.flow = []; self.states = []; self.input_hashes = []
        self.state_directory = None
        if track:
            self.primary.tracking = WindTrackingProducts(self.path/'tracking', support_backend=support_backend)


class WindHydroAdvance(HydroAdvance):
    """Same compiled-core boundary, with the existing scheduled FV EI source.

    A single initial loop carry is used throughout spin-up and activation.
    There is no solver restart, driver reseed or gas-only carry reconstruction.
    """
    def __init__(self, state, config, params, registry):
        if (not config.turbulence_driving_config.turbulence_driving or not config.wind_config.stellar_wind
                or config.mhd or config.solver_mode != FINITE_VOLUME
                or config.wind_config.wind_injection_scheme != EI
                or len(config.wind_config.source_positions) != 1
                or len(config.wind_config.source_start_times) != 1
                or config.fixed_timestep or config.snapshot_storage_mode != ON_DEVICE
                or config.differentiation_mode != FORWARDS or config.runtime_debugging
                or config.turbulence_driving_barrier or float(params.t_start) != 0.):
            raise ValueError('Require fresh adaptive hydro driving with one explicit scheduled FV EI source.')
        self.config = config._replace(return_snapshots=False, activate_snapshot_callback=False,
                                     use_specific_snapshot_timepoints=False, exact_end_time=True,
                                     progress_bar=False, print_elapsed_time=False, donate_state=False)
        self.dtype = state.dtype; self.end = float(params.t_end)
        padded = _prepare_padded_state(state, self.config, params, registry)
        self.initial = _build_initial_loop_state(padded, self.config, params)
        helper = get_helper_data(self.config, padded=self.config.boundary_handling != PERIODIC_ROLL)

        def advance(carry, time, target):
            interval = params._replace(t_start=time, t_end=target)
            final_time, final_carry, _, iterations = _integrate_core(
                self.config, interval, registry, helper, None, carry, state.shape)
            return final_time, final_carry, iterations

        zero = jnp.asarray(0., dtype=self.dtype)
        self.compiled = jax.jit(advance).lower(self.initial, zero,
                                             jnp.asarray(params.t_end, dtype=self.dtype)).compile()
        self.call_count = 0
