"""Instantaneous measured power on saved periodic geometric groups.

Port of the Phase-5 signed dominant-axis projected-patch prescription. Cyclic
axial runs join across the coordinate cut. A fully occupied cyclic column has
no unique thin-transition start and is explicitly unresolved. No integration,
missing-area extrapolation, display-mesh area or wind-owned power is added.
"""
import numpy as np


POLICY = dict(
    schema_version=1,
    area_method='dx^2/max(abs(unit normal)); one representative per signed dominant-axis projected column and cyclic contiguous axial run, separately per group',
    representative_method='The occupied coordinate after a cyclic gap. Fully occupied cyclic columns are unresolved, not assigned an arbitrary representative.',
    power_method='sum sampled thermalization flux * estimated patch area over valid, known endpoints outside every active injection sphere',
    coverage_method='usable estimated patch area / all estimated patch area; unestimated cyclic/invalid geometry is flagged separately',
    ungrouped_method='Separate disjoint sample-accounting row; not a persistent object or energy segment',
    integration_enabled=False,
    scope='Instantaneous measured selected geometric groups, not full physical shocks, source-owned heating, shock completeness or a gas-energy budget.')


def periodic_patches(indices, normals, dx, grid_shape):
    """Choose the first occupied cell after a cyclic gap in each oriented column.

    A column is identified by dominant normal axis, normal sign and the two
    transverse grid coordinates. Array searches replace Python dictionaries;
    representatives and weights retain original catalog row order.
    """
    indices = np.asarray(indices); normals = np.asarray(normals,dtype=float)
    shape = np.asarray(grid_shape)
    if (normals.ndim!=2 or normals.shape[1:]!=(3,) or indices.shape!=normals.shape
            or indices.dtype.kind not in 'iu' or shape.shape!=(3,) or shape.dtype.kind not in 'iu'
            or np.any(shape<2) or not np.isfinite(dx) or dx<=0
            or np.any(indices<0) or np.any(indices>=shape)):
        raise ValueError('Require unique physical Nx3 grid cells, matching normals, positive spacing and integer periodic shape.')
    if len(np.unique(indices,axis=0))!=len(indices):
        raise ValueError('Duplicate physical source grid cells.')
    norm = np.linalg.norm(normals,axis=1)
    valid = np.isfinite(normals).all(axis=1)&np.isfinite(norm)&(norm>0)
    unit = np.zeros_like(normals);unit[valid]=normals[valid]/norm[valid,None]
    dominant = np.argmax(np.abs(unit),axis=1)
    weights = np.full(len(indices),np.nan);unresolved = np.zeros(len(indices),bool)
    cyclic_columns = 0
    for axis in range(3):
        rows = np.flatnonzero(valid & (dominant == axis))
        if not len(rows):
            continue
        transverse = [a for a in range(3) if a != axis]
        columns = np.column_stack((unit[rows,axis] >= 0, indices[rows][:,transverse]))
        _, column_ids, counts = np.unique(columns, axis=0, return_inverse=True, return_counts=True)
        length = int(shape[axis])
        coordinates = indices[rows,axis]
        predecessor = (coordinates.astype(np.int64)-1) % length
        # Integer keys are compact for real simulation grids. The structured
        # fallback avoids multiplying a huge declared shape into int64 overflow.
        if len(counts)*length <= np.iinfo(np.int64).max:
            keys = column_ids*length + coordinates
            previous_keys = column_ids*length + predecessor
        else:
            keys = np.rec.fromarrays((column_ids,coordinates), names='column,coordinate')
            previous_keys = np.rec.fromarrays((column_ids,predecessor), names='column,coordinate')
        occupied = np.sort(keys)
        locations = np.searchsorted(occupied,previous_keys)
        has_previous = locations < len(occupied)
        has_previous[has_previous] = occupied[locations[has_previous]] == previous_keys[has_previous]
        representatives = rows[~has_previous]
        weights[representatives] = dx**2 / np.max(np.abs(unit[representatives]),axis=1)
        unresolved[rows] = counts[column_ids] == length
        cyclic_columns += int(np.count_nonzero(counts == length))
    representatives = np.isfinite(weights)&(weights>0)
    return dict(weights=weights,representatives=representatives,geometry_valid=valid,
                unresolved_cyclic_samples=unresolved,unresolved_cyclic_columns=cyclic_columns)


def group_measurements(catalog, labels, nodes):
    """Disjoint sample rows; patch deduplication remains separate per group.

    Selection and quality conditions match Phase 5. Area coverage describes
    estimated representative patches only, never unestimated physical area.
    """
    labels = np.asarray(labels);count = len(catalog['positions'])
    indices = np.asarray(catalog['grid_indices']);normals = np.asarray(catalog['normals'])
    shape = np.asarray(catalog['grid_shape']);dx = float(catalog['grid_spacing'])
    if (labels.shape!=(count,) or labels.dtype.kind not in 'iu' or np.any(labels < -1)
            or indices.shape!=(count,3) or normals.shape!=indices.shape
            or len(np.unique(indices,axis=0))!=count):
        raise ValueError('Require one label >= -1 per unique physical sample.')
    if 'periodic_box_size' not in catalog or not np.allclose(
            np.asarray(catalog['periodic_box_size']),shape*dx,rtol=1e-6,atol=1e-8):
        raise ValueError('Require a periodic box matching the physical grid.')
    lookup = {int(n['group']):n for n in nodes}
    if len(lookup)!=len(nodes) or set(lookup)!=set(map(int,np.unique(labels[labels>=0]))):
        raise ValueError('Nodes must match all retained groups exactly.')
    for key in ('thermalization_flux','thermalization_flux_valid','sampling_valid','sample_positions_valid',
                'upstream_inside_any_source','downstream_inside_any_source'):
        value = np.asarray(catalog[key])
        if value.shape!=(count,) or (key!='thermalization_flux' and value.dtype.kind!='b'):
            raise ValueError('Invalid sample field: '+key)
    result = []
    for group in sorted(lookup)+([-1] if (labels==-1).any() else []):
        ids = np.flatnonzero(labels==group)
        patches = periodic_patches(indices[ids],normals[ids],dx,shape)
        area = patches['weights'];rep = patches['representatives'];geometry = patches['geometry_valid']
        unresolved = patches['unresolved_cyclic_samples']
        flux = np.asarray(catalog['thermalization_flux'])[ids]
        known = np.asarray(catalog['sample_positions_valid'])[ids]
        overlap = (np.asarray(catalog['upstream_inside_any_source'])[ids]
                   |np.asarray(catalog['downstream_inside_any_source'])[ids])
        flux_ok = (np.asarray(catalog['sampling_valid'])[ids]
                   &np.asarray(catalog['thermalization_flux_valid'])[ids]&np.isfinite(flux)&(flux>=0))
        good = rep&known&~overlap&flux_ok
        total = float(area[rep].sum());covered = float(area[good].sum());node = lookup.get(group)
        result.append(dict(group=group,node_id=node['node_id'] if node else None,
            segment_id=node['segment_id'] if node else None,surface_samples=len(ids),
            unique_patches=int(rep.sum()),duplicate_projected_samples=int((geometry&~rep&~unresolved).sum()),
            invalid_geometry_samples=int((~geometry).sum()),
            unresolved_cyclic_columns=int(patches['unresolved_cyclic_columns']),
            unresolved_cyclic_samples=int(unresolved.sum()),
            area_geometry_complete=bool(geometry.all() and not unresolved.any()),
            unknown_endpoints=int((~known).sum()),source_overlap_samples=int(overlap.sum()),
            unknown_endpoint_patches=int((rep&~known).sum()),source_overlap_patches=int((rep&overlap).sum()),
            invalid_flux_patches=int((rep&~flux_ok).sum()),
            area=total if rep.any() else None,flux_covered_area=covered,valid_power_patches=int(good.sum()),
            measured_power=float(np.sum(flux[good]*area[good])) if good.any() else None,
            power_coverage_fraction=covered/total if total>0 else None,
            fully_usable=bool(good.any() and np.array_equal(good,rep) and geometry.all()
                              and known.all() and not overlap.any() and not unresolved.any())))
    if sum(r['surface_samples'] for r in result)!=count:
        raise AssertionError('Disjoint group/ungrouped accounting lost samples.')
    return result


def translate_catalog(catalog,shift):
    """Rigid whole-cell periodic translation for reduction controls, not hydro."""
    shape = np.asarray(catalog['grid_shape']);shift = np.asarray(shift)
    if shift.shape!=(3,) or shift.dtype.kind not in 'iu':
        raise ValueError('Require a three-vector integer cell shift.')
    result = {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in catalog.items()}
    physical = shift*float(catalog['grid_spacing']);box = np.asarray(catalog['periodic_box_size'])
    result['grid_indices']=(np.asarray(catalog['grid_indices'])+shift)%shape
    for key in ('positions','upstream_positions','downstream_positions','source_positions'):
        if key in result: result[key]=np.mod(result[key]+physical,box)
    for key in ('positions_unwrapped','upstream_positions_unwrapped','downstream_positions_unwrapped'):
        if key in result: result[key]=result[key]+physical
    return result
