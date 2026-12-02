"""Fixed four-source periodic adapters; frozen single-wind paths unchanged."""
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import get_helper_data
from astronomix.option_classes.simulation_config import FORWARDS, ON_DEVICE, PERIODIC_ROLL, FINITE_VOLUME
from astronomix._modules._stellar_wind.stellar_wind_options import EI
from astronomix.time_stepping.time_integration import _prepare_padded_state, _build_initial_loop_state, _integrate_core
from experiments.turbulence.separate_evolution import HydroAdvance
from experiments.turbulence.animate_spatial import validate_catalog
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from experiments.turbulence.run_hydro_pilot import PilotWriter
from experiments.turbulence.wind_integration import periodic_distance
from experiments.turbulence.wind_energy_products import WindEnergyTrackingProducts
from experiments.wind_bubble.run_two_bubbles import CollisionWriter, make_catalog


SAMPLE_KEYS = ('grid_indices', 'positions', 'normals', 'mach', 'thermalization_flux',
    'rho_upstream', 'rho_downstream', 'density_jump', 'sampling_valid', 'density_jump_valid',
    'upstream_positions', 'downstream_positions', 'sample_positions_valid', 'source_distances',
    'upstream_inside_sources', 'downstream_inside_sources', 'upstream_inside_any_source',
    'downstream_inside_any_source', 'mach_valid', 'thermalization_flux_valid',
    'positions_unwrapped', 'upstream_positions_unwrapped', 'downstream_positions_unwrapped')


def four_wind_catalog(time, fields, centers, dx, box, positions, radius, starts, strengths):
    catalog, total = make_catalog(time, fields[:10], centers, dx, sources=(), periodic_box=box,
                                 sample_coordinates=fields[10:13])
    positions = np.asarray(positions, dtype=float); starts = np.asarray(starts, dtype=float)
    active = float(time) >= starts
    distances = np.stack([periodic_distance(catalog['positions'], p, box) for p in positions], axis=1)
    keep = ~np.any((distances <= radius) & active, axis=1)
    for key in SAMPLE_KEYS:
        catalog[key] = catalog[key][keep]
    catalog['source_distances'] = distances[keep]
    for side in ('upstream', 'downstream'):
        d = np.stack([periodic_distance(catalog[side+'_positions'], p, box) for p in positions], axis=1)
        flags = catalog['sample_positions_valid'][:, None] & active & (d <= radius)
        catalog[side+'_inside_sources'] = flags
        catalog[side+'_inside_any_source'] = flags.any(axis=1)
    catalog.update(schema_version=np.asarray(6, dtype=np.int32),
        catalog_kind=np.asarray('periodic_four_wind_surface_samples'), source_positions=positions,
        source_start_times=starts, source_strengths=np.asarray(strengths, dtype=float), source_active=active,
        injection_radius=np.asarray(radius),
        selection=np.asarray('refined positions outside every active injection sphere; inactive sources do not exclude samples'))
    return catalog, total


def validate_four_wind_catalog(catalog):
    if int(catalog['schema_version']) != 6 or str(catalog['catalog_kind']) != 'periodic_four_wind_surface_samples':
        raise ValueError('Require a periodic four-wind schema-6 catalog.')
    geometry = dict(catalog, schema_version=np.asarray(4), catalog_kind=np.asarray('periodic_unlabeled_surface_samples'),
                    source_positions=np.empty((0, 3)))
    box, shape, dx = validate_catalog(geometry, float(catalog['time']))
    positions = np.asarray(catalog['source_positions']); starts = np.asarray(catalog['source_start_times'])
    strengths = np.asarray(catalog['source_strengths']); active = np.asarray(catalog['source_active'])
    radius = float(catalog['injection_radius'])
    if (positions.shape != (4,3) or starts.shape != (4,) or strengths.shape != (4,)
            or active.shape != (4,) or active.dtype.kind != 'b' or not np.isfinite(positions).all()
            or np.any(positions < 0) or np.any(positions >= box) or not np.isfinite(starts).all()
            or np.any(starts < 0) or not np.isfinite(strengths).all() or np.any(strengths <= 0)
            or not np.isfinite(radius) or not 0 < radius < min(box)/2
            or not np.array_equal(active, float(catalog['time']) >= starts)):
        raise ValueError('Invalid four-source geometry, strength or activation.')
    p = np.asarray(catalog['positions']); normals = np.asarray(catalog['normals'])
    known = np.asarray(catalog['sample_positions_valid'])
    if (known.shape != (len(p),) or known.dtype.kind != 'b' or normals.shape != p.shape
            or not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) <= 0)):
        raise ValueError('Invalid normals or endpoint validity.')
    distances = np.stack([periodic_distance(p, s, box) for s in positions], axis=1)
    if not np.array_equal(catalog['source_distances'], distances) or np.any((distances <= radius) & active):
        raise ValueError('Source selection/distances differ from periodic geometry.')
    for side in ('upstream', 'downstream'):
        endpoints = np.asarray(catalog[side+'_positions'])
        if (endpoints.shape != p.shape or np.any(known & ~np.isfinite(endpoints).all(axis=1))
                or np.any(np.isfinite(endpoints) & ((endpoints < 0) | (endpoints >= box)))):
            raise ValueError('Known endpoints must be finite and canonical.')
        d = np.stack([periodic_distance(endpoints, s, box) for s in positions], axis=1)
        expected = known[:, None] & active & (d <= radius)
        flags = np.asarray(catalog[side+'_inside_sources']); union = np.asarray(catalog[side+'_inside_any_source'])
        if (flags.shape != expected.shape or flags.dtype.kind != 'b' or union.shape != (len(p),)
                or union.dtype.kind != 'b' or not np.array_equal(flags, expected)
                or not np.array_equal(union, expected.any(axis=1))):
            raise ValueError('Source endpoint flags differ from actual periodic queries.')
    return box, shape, dx


class FourWindHistory(PeriodicStreamingShockHistory):
    def _prepare_catalog(self, source):
        box, shape, dx = validate_four_wind_catalog(source)
        keys = ('positions', 'normals', 'mach', 'mach_valid', 'upstream_inside_any_source', 'downstream_inside_any_source')
        result = {key:np.array(source[key], copy=True, order='C') for key in keys}
        result.update(time=float(source['time']), grid_spacing=dx, periodic_box_size=box.copy(), grid_shape=shape.copy())
        return result

    def push(self, catalog):
        context = tuple(np.asarray(catalog[k]).tobytes() for k in
                        ('source_positions', 'source_start_times', 'source_strengths', 'injection_radius'))
        if hasattr(self, '_source_context') and context != self._source_context:
            raise ValueError('Source configuration must stay fixed.')
        delta = super().push(catalog); self._source_context = context
        hook = getattr(self, 'energy_hook', None)
        if hook is not None:
            hook(catalog, delta['partition']['labels'], delta)
        return delta


class FourWindEnergyProducts(WindEnergyTrackingProducts):
    _tracker_type = FourWindHistory

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = Path(__file__)
        self.metadata.update(catalog_scope='periodic_four_wind_schema6')
        self.metadata['source_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        self._write_metadata()


class FourWindCollisionWriter(CollisionWriter):
    def __init__(self, path, centers, dx, box, positions, radius, starts, strengths):
        super().__init__(path, centers, dx, sources=(), periodic_box=box)
        self.source_geometry = (box, positions, radius, starts, strengths)

    def _make_catalog(self, time, fields):
        return four_wind_catalog(time, fields, self.centers, self.dx, *self.source_geometry)


class FourWindPilotWriter(PilotWriter):
    def __init__(self, path, centers, dx, box, positions, radius, starts, strengths, *, track=False, support_backend='batched'):
        self.primary = FourWindCollisionWriter(path, centers, dx, box, positions, radius, starts, strengths)
        self.path = Path(path); self.flow = []; self.states = []; self.input_hashes = []; self.state_directory = None
        if track:
            self.primary.tracking = FourWindEnergyProducts(self.path/'tracking', support_backend=support_backend)

    def receive(self, time, metrics, *fields):
        planes = np.asarray(fields[-1]); n = self.primary.centers.shape[0]
        if planes.shape != (4,5,n,n) or not np.isfinite(planes).all() or np.any(planes[:,:2] <= 0):
            raise ValueError('Require four finite source-level density/pressure/velocity planes.')
        super().receive(time, metrics, *fields[:-1])
        np.savez_compressed(self.path/f'source_planes_{len(self.flow)-1:04d}.npz', time=float(time), fields=planes,
            field_names=np.asarray(['density','pressure','velocity_x','velocity_y','velocity_z']),
            plane_axes=np.asarray(['xy','xy','xz','xz']), requested_coordinates=np.asarray([.375,.625,.375,.625]),
            actual_coordinates=(np.asarray([int(.375*n),int(.625*n)]*2)+.5)/n)


class FourWindHydroAdvance(HydroAdvance):
    """Existing compiled-core boundary with four existing scheduled FV EI sources."""
    def __init__(self, state, config, params, registry):
        wind = config.wind_config
        if (not config.turbulence_driving_config.turbulence_driving or not wind.stellar_wind
                or config.mhd or config.solver_mode != FINITE_VOLUME or wind.wind_injection_scheme != EI
                or len(wind.source_positions) != 4 or len(wind.source_start_times) != 4 or len(wind.source_strengths) != 4
                or config.fixed_timestep or config.snapshot_storage_mode != ON_DEVICE
                or config.differentiation_mode != FORWARDS or config.runtime_debugging
                or config.turbulence_driving_barrier or float(params.t_start) != 0.):
            raise ValueError('Require fresh adaptive hydro driving with four explicit scheduled FV EI sources.')
        self.config = config._replace(return_snapshots=False, activate_snapshot_callback=False,
            use_specific_snapshot_timepoints=False, exact_end_time=True, progress_bar=False,
            print_elapsed_time=False, donate_state=False)
        self.dtype = state.dtype; self.end = float(params.t_end)
        padded = _prepare_padded_state(state, self.config, params, registry)
        self.initial = _build_initial_loop_state(padded, self.config, params)
        helper = get_helper_data(self.config, padded=self.config.boundary_handling != PERIODIC_ROLL)

        def advance(carry, time, target):
            interval = params._replace(t_start=time, t_end=target)
            final_time, final_carry, _, iterations = _integrate_core(self.config, interval, registry, helper, None, carry, state.shape)
            return final_time, final_carry, iterations

        zero = jnp.asarray(0., dtype=self.dtype)
        self.compiled = jax.jit(advance).lower(self.initial, zero, jnp.asarray(params.t_end,dtype=self.dtype)).compile()
        self.call_count = 0
