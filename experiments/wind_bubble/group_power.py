"""Measured group power and conservative energy along accepted segments.

Area comes from local Cartesian projected patches, never display triangles.
Parallel patches in distinct axial runs are retained. Unresolved adjacent
same-oriented sheets can still be merged by this estimator; coverage is not
physical completeness. Combinations close parents and start a new integral.
"""
import csv
import json
from pathlib import Path

import numpy as np


POLICY = dict(area_method='dx^2/max(abs(unit normal)); one representative per signed dominant-axis projected column and contiguous axial run, separately per group',
              power_method='sum flux * area over known, valid endpoints outside every configured injection sphere',
              integration_method='trapezoid only on shared one-to-one adjacent continuations with fully usable endpoint measurements',
              combination_rule='New segment starts at zero measured energy; parent totals are recorded separately and not transferred or interpolated.',
              separation_rule='Children start new measured integrals; parent energy is not duplicated.',
              conditional_rule='Conditional and distance-specific links do not carry energy.',
              scope='Measured detected geometric groups, not complete physical shocks, source-owned energy or a conserved gas-energy budget.')


def patch_weights(indices, normals, dx):
    indices, normals = np.asarray(indices), np.asarray(normals, float)
    if (normals.ndim != 2 or normals.shape[1:] != (3,) or indices.shape != normals.shape
            or not np.issubdtype(indices.dtype, np.integer)
            or not np.isfinite(dx) or dx <= 0):
        raise ValueError('Require Nx3 integer indices, matching normals and positive spacing.')
    if len(np.unique(indices, axis=0)) != len(indices):
        raise ValueError('Duplicate source grid cells in a group.')
    norm = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(normals).all(axis=1) & np.isfinite(norm) & (norm > 0)
    unit = np.zeros_like(normals)
    unit[valid] = normals[valid]/norm[valid, None]
    dominant = np.argmax(np.abs(unit), axis=1)
    columns = {}
    for row in np.flatnonzero(valid):
        axis = dominant[row]
        key = (int(axis), bool(unit[row, axis] >= 0),
               *map(int, indices[row, np.arange(3) != axis]))
        columns.setdefault(key, []).append((int(indices[row, axis]), int(row)))
    weights = np.full(len(normals), np.nan)
    for column in columns.values():
        previous = None
        for coordinate, row in sorted(column):
            if previous is None or coordinate > previous+1:
                weights[row] = dx**2/np.max(np.abs(unit[row]))
            previous = coordinate
    return weights


def group_measurements(catalog, labels, nodes):
    """Partition every selected sample once, including a separate ungrouped row."""
    labels = np.asarray(labels)
    count = len(catalog['positions'])
    if labels.shape != (count,) or not np.issubdtype(labels.dtype, np.integer) or (labels < -1).any():
        raise ValueError('Require one label >= -1 per sample.')
    lookup = {int(n['group']): n for n in nodes}
    if len(lookup) != len(nodes) or set(lookup) != set(map(int, np.unique(labels[labels >= 0]))):
        raise ValueError('Nodes must match all retained groups exactly.')
    for key in ('thermalization_flux', 'thermalization_flux_valid', 'sampling_valid',
                'sample_positions_valid', 'upstream_inside_any_source', 'downstream_inside_any_source'):
        if np.asarray(catalog[key]).shape != (count,):
            raise ValueError('Catalog property length mismatch: '+key)
    result = []
    groups = sorted(lookup)+([-1] if (labels == -1).any() else [])
    for group in groups:
        ids = np.flatnonzero(labels == group)
        area = patch_weights(catalog['grid_indices'][ids], catalog['normals'][ids], float(catalog['grid_spacing']))
        representatives = np.isfinite(area) & (area > 0)
        flux = np.asarray(catalog['thermalization_flux'])[ids]
        known = np.asarray(catalog['sample_positions_valid'])[ids]
        overlap = (np.asarray(catalog['upstream_inside_any_source'])[ids]
                   | np.asarray(catalog['downstream_inside_any_source'])[ids])
        good = (representatives & known & ~overlap & np.asarray(catalog['sampling_valid'])[ids]
                & np.asarray(catalog['thermalization_flux_valid'])[ids]
                & np.isfinite(flux) & (flux >= 0))
        node = lookup.get(group)
        geometry_valid = np.isfinite(np.asarray(catalog['normals'])[ids]).all(axis=1) & (np.linalg.norm(np.asarray(catalog['normals'])[ids], axis=1) > 0)
        total = float(area[representatives].sum())
        covered = float(area[good].sum())
        result.append(dict(node_id=node['node_id'] if node else None, group=group,
            segment_id=node['segment_id'] if node else None,
            surface_samples=len(ids), unique_patches=int(representatives.sum()),
            duplicate_projected_samples=int(geometry_valid.sum()-representatives.sum()),
            invalid_geometry_samples=int((~geometry_valid).sum()),
            unknown_endpoints=int((~known).sum()), source_overlap_samples=int(overlap.sum()),
            area=total if representatives.any() else None, flux_covered_area=covered,
            valid_power_patches=int(good.sum()),
            measured_power=float(np.sum(flux[good]*area[good])) if good.any() else None,
            power_coverage_fraction=covered/total if total > 0 else None,
            integration_eligible=bool(good.any() and np.array_equal(good, representatives)
                                      and geometry_valid.all() and known.all() and not overlap.any())))
    if sum(r['surface_samples'] for r in result) != count:
        raise AssertionError('Per-group accounting lost samples.')
    return result


class GroupEnergyAccumulator:
    """Retain only the previous event's scalar records, never old geometry."""
    def __init__(self):
        self.previous = {}
        self.last_event = -1
        self.last_time = None

    def push(self, catalog, labels, delta):
        event, time = int(delta['event']), float(catalog['time'])
        if event != self.last_event+1 or not np.isfinite(time) or (self.last_time is not None and time <= self.last_time):
            raise ValueError('Require adjacent events in strictly increasing actual time.')
        if time != float(delta['time']):
            raise ValueError('Catalog and tracking time differ.')
        nodes = delta['nodes']
        measurements = group_measurements(catalog, labels, nodes)
        edges = [e for e in delta['tracking_events'] if e['status'] == 'shared']
        current = {}
        for row in measurements:
            row.update(event=event, time=time, interval_valid=False, interval_energy=None,
                       cumulative_measured_energy=0. if row['integration_eligible'] else None, covered_duration=0.,
                       accepted_parent_segments=[], accepted_parent_energies=[], transition='untracked' if row['group'] < 0 else 'new_segment')
            if row['node_id'] is None:
                row['cumulative_measured_energy'] = None
                continue
            node = next(n for n in nodes if n['node_id'] == row['node_id'])
            incoming = [e for e in edges if row['node_id'] in e['children']]
            if len(incoming) > 1:
                raise ValueError('Conflicting accepted incoming events.')
            if incoming:
                edge = incoming[0]
                parents = [self.previous[p] for p in edge['parents']]
                row['transition'] = edge['kind']
                row['accepted_parent_segments'] = [p['segment_id'] for p in parents]
                row['accepted_parent_energies'] = [p['cumulative_measured_energy'] for p in parents]
                if edge['kind'] == 'continuation':
                    if len(parents) != 1 or len(edge['children']) != 1 or parents[0]['segment_id'] != row['segment_id'] or not node['inherited']:
                        raise ValueError('Accepted continuation must inherit exactly one segment.')
                    parent = parents[0]
                    if parent['cumulative_measured_energy'] is not None:
                        row['cumulative_measured_energy'] = parent['cumulative_measured_energy']
                    row['covered_duration'] = parent['covered_duration']
                    if parent['integration_eligible'] and row['integration_eligible']:
                        dt = time-parent['time']
                        energy = .5*(parent['measured_power']+row['measured_power'])*dt
                        row.update(interval_valid=True, interval_energy=energy,
                            cumulative_measured_energy=parent['cumulative_measured_energy']+energy,
                            covered_duration=parent['covered_duration']+dt)
                elif edge['kind'] not in ('combination', 'separation'):
                    raise ValueError('Unknown accepted event kind.')
                elif node['inherited'] or any(p['segment_id'] == row['segment_id'] for p in parents):
                    raise ValueError('Branch events must start fresh continuation segments.')
            elif node['inherited']:
                raise ValueError('Inherited segment lacks an accepted continuation.')
            current[row['node_id']] = row
        self.previous = current
        self.last_event, self.last_time = event, time
        return measurements


class GroupEnergyWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.accumulator = GroupEnergyAccumulator()
        self.stream = (self.directory/'history.csv').open('x', newline='')
        self.csv = None
        self.events = 0
        self.closed = False
        self._metadata('running')

    def _metadata(self, status):
        (self.directory/'metadata.json').write_text(json.dumps(dict(status=status, events=self.events, **POLICY), indent=2)+'\n')

    def receive(self, catalog, labels, delta):
        if self.closed:
            raise ValueError('Energy writer is closed.')
        rows = self.accumulator.push(catalog, labels, delta)
        (self.directory/f'event_{self.events:04d}.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        for row in rows:
            if self.csv is None:
                self.csv = csv.DictWriter(self.stream, fieldnames=list(row))
                self.csv.writeheader()
            self.csv.writerow(row)
        self.stream.flush()
        self.events += 1

    def close(self, *, success=True):
        if not self.closed:
            self.stream.close()
            self.closed = True
            self._metadata('complete' if success else 'failed')
