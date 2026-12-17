"""Scalar energy ledgers for already measured periodic geometric groups.

No geometry, hydro or new associations. Only shared adjacent continuations
carry an integral. Branch children start fresh; parent ledgers remain separate.
"""
from copy import deepcopy

import numpy as np

from experiments.wind_bubble.streaming_products import check_group_energy_sequence


POLICY = dict(
    schema_version=1,
    display_quantity='Accumulated measured dissipated energy',
    main_integral='Actual-time trapezoid of usable measured power on shared adjacent one-to-one continuations; no missing-area correction or coverage cutoff.',
    strict_integral='Same trapezoid only when both endpoint measurements are fully_usable.',
    gap_rule='Exclude either-endpoint missing intervals; retain earlier accumulated values, but do not bridge or zero-fill gaps.',
    branch_rule='Combinations and separations start fresh segment integrals at zero if a measurement exists; record parent ledgers without transfer or duplication.',
    conditional_rule='Distance-specific or other unaccepted links carry no energy.',
    area_coverage='Time-integrated usable estimated area / time-integrated estimated group area over included intervals only.',
    time_coverage='Included interval duration / observed continuation-segment duration; undefined at first observation.',
    ungrouped_rule='Instantaneous power retained separately; no segment integral.',
    scope='Eulerian measured subsets may change between events. Not material-patch tracking, full physical shock energy, wind-only heating, a guaranteed lower bound, or a gas-energy budget.')


def accepted_incoming(delta, previous_ids, current_ids):
    """Check shared graph arities/exclusivity before allowing scalar carry."""
    incoming = {}; used_parents = set()
    for edge in delta['tracking_events']:
        if edge['status'] != 'shared':
            continue
        parents, children = edge['parents'], edge['children']
        kind = edge['kind']
        arity_ok = ((kind == 'continuation' and len(parents) == len(children) == 1)
                    or (kind == 'combination' and len(parents) >= 2 and len(children) == 1)
                    or (kind == 'separation' and len(parents) == 1 and len(children) >= 2))
        if (not arity_ok or len(set(parents)) != len(parents) or len(set(children)) != len(children)
                or not set(parents) <= previous_ids or not set(children) <= current_ids
                or used_parents.intersection(parents) or set(incoming).intersection(children)
                or edge.get('parent_event', delta['event']-1) != delta['event']-1
                or edge.get('child_event', delta['event']) != delta['event']):
            raise ValueError('Invalid or conflicting shared adjacent relationship.')
        used_parents.update(parents)
        incoming.update((child, edge) for child in children)
    return incoming


class PeriodicEnergyAccumulator:
    """Keep the previous event's scalar rows and seen IDs, never surface grids."""
    def __init__(self):
        self.previous = {}
        self.seen_segments = set()
        self.last_event = -1
        self.last_time = None

    def push(self, measurements, delta):
        event, time = delta['event'], float(delta['time'])
        if (event != self.last_event+1 or not np.isfinite(time)
                or (self.last_time is not None and time <= self.last_time)):
            raise ValueError('Require adjacent events and strictly increasing actual times.')
        nodes = {node['node_id']: node for node in delta['nodes']}
        retained = {row['node_id']: row for row in measurements if row['node_id'] is not None}
        if (len(nodes) != len(delta['nodes']) or set(nodes) != set(retained)
                or len(retained) != sum(r['node_id'] is not None for r in measurements)
                or len({n['segment_id'] for n in nodes.values()}) != len(nodes)):
            raise ValueError('Require unique matching nodes, measurements and current segment IDs.')
        incoming = accepted_incoming(delta, set(self.previous), set(nodes))
        rows = deepcopy(measurements); current = {}; new_segments = set()
        for row in rows:
            if row['event'] != event or row['time'] != time:
                raise ValueError('Power and tracking event/time differ.')
            power, area, covered = row['measured_power'], row['area'], row['flux_covered_area']
            available = power is not None and covered > 0
            if (not np.isfinite(covered) or covered < 0
                    or (area is not None and (not np.isfinite(area) or area <= 0 or covered > area*(1+1e-12)))
                    or (power is not None and (not np.isfinite(power) or power < 0 or not available or area is None))
                    or (row['fully_usable'] and not available)):
                raise ValueError('Invalid scalar power/area measurement.')
            row.update(integration_eligible=row['fully_usable'], interval_valid=False, interval_energy=None,
                cumulative_measured_energy=0. if row['fully_usable'] else None, covered_duration=0.,
                usable_surface_measurement_available=bool(available),
                usable_surface_interval_valid=False, usable_surface_interval_energy=None,
                cumulative_usable_surface_energy=0. if available else None,
                usable_surface_covered_duration=0., usable_surface_area_time=0., estimated_group_area_time=0.,
                usable_surface_area_time_fraction=None, usable_surface_time_fraction=None,
                segment_observed_duration=0., strict_time_fraction=None,
                accepted_parent_segments=[], accepted_parent_energies=[], accepted_parent_usable_surface_energies=[],
                transition='untracked' if row['node_id'] is None else 'new_segment',
                interval_exclusion_reason='untracked' if row['node_id'] is None else 'new_segment')
            if row['node_id'] is None:
                if row['group'] != -1 or row['segment_id'] is not None:
                    raise ValueError('Ungrouped rows cannot have a segment identity.')
                row['cumulative_measured_energy'] = row['cumulative_usable_surface_energy'] = None
                continue
            node = nodes[row['node_id']]
            if (row['group'] != node['group'] or row['segment_id'] != node['segment_id']
                    or node['event'] != event or node.get('time', time) != time):
                raise ValueError('Power row does not match tracking node.')
            edge = incoming.get(row['node_id'])
            if edge:
                parents = [self.previous[name] for name in edge['parents']]
                row.update(transition=edge['kind'], interval_exclusion_reason=edge['kind'],
                    accepted_parent_segments=[p['segment_id'] for p in parents],
                    accepted_parent_energies=[p['cumulative_measured_energy'] for p in parents],
                    accepted_parent_usable_surface_energies=[p['cumulative_usable_surface_energy'] for p in parents])
            if edge and edge['kind'] == 'continuation':
                parent = parents[0]
                if not node['inherited'] or parent['segment_id'] != row['segment_id']:
                    raise ValueError('A continuation must inherit its single parent segment.')
                dt = time-parent['time']
                row['segment_observed_duration'] = parent['segment_observed_duration']+dt
                for key in ('covered_duration', 'usable_surface_covered_duration',
                            'usable_surface_area_time', 'estimated_group_area_time'):
                    row[key] = parent[key]
                for key in ('cumulative_measured_energy', 'cumulative_usable_surface_energy'):
                    if parent[key] is not None:
                        row[key] = parent[key]
                row['interval_exclusion_reason'] = 'missing_endpoint_power'
                if parent['usable_surface_measurement_available'] and available:
                    increment = .5*(parent['measured_power']+power)*dt
                    row.update(usable_surface_interval_valid=True, usable_surface_interval_energy=increment,
                        cumulative_usable_surface_energy=parent['cumulative_usable_surface_energy']+increment,
                        usable_surface_covered_duration=parent['usable_surface_covered_duration']+dt,
                        usable_surface_area_time=parent['usable_surface_area_time']+.5*(parent['flux_covered_area']+covered)*dt,
                        estimated_group_area_time=parent['estimated_group_area_time']+.5*(parent['area']+area)*dt,
                        interval_exclusion_reason=None)
                if parent['integration_eligible'] and row['integration_eligible']:
                    increment = .5*(parent['measured_power']+power)*dt
                    row.update(interval_valid=True, interval_energy=increment,
                        cumulative_measured_energy=parent['cumulative_measured_energy']+increment,
                        covered_duration=parent['covered_duration']+dt)
            else:
                if node['inherited'] or row['segment_id'] in self.seen_segments:
                    raise ValueError('A new or branch segment must be fresh and not inherited.')
                new_segments.add(row['segment_id'])
            if row['estimated_group_area_time'] > 0:
                row['usable_surface_area_time_fraction'] = row['usable_surface_area_time']/row['estimated_group_area_time']
            if row['segment_observed_duration'] > 0:
                row['usable_surface_time_fraction'] = row['usable_surface_covered_duration']/row['segment_observed_duration']
                row['strict_time_fraction'] = row['covered_duration']/row['segment_observed_duration']
            current[row['node_id']] = row
        self.previous = current
        self.seen_segments.update(new_segments)
        self.last_event, self.last_time = event, time
        return rows


def check_energy_sequence(sequence, deltas):
    """Independent batch sums from saved powers/IDs, plus graph/parent checks.

    The existing Phase-5 checker never calls this accumulator. Its expected
    increments use adjacent rows sharing an ID. Here those ID carries must
    additionally agree with the accepted graph, and branch ledgers are checked.
    """
    if len(sequence) != len(deltas):
        raise ValueError('Energy/tracking event counts differ.')
    result = check_group_energy_sequence(sequence)
    previous = {}; all_segments = set(); strict = 0; branches = 0; conditional = 0
    for event, (rows, delta) in enumerate(zip(sequence, deltas)):
        current = {r['node_id']: r for r in rows if r['node_id'] is not None}
        nodes = {n['node_id']: n for n in delta['nodes']}
        assert set(current) == set(nodes)
        for edge in delta['tracking_events']:
            if edge['status'] != 'shared':
                conditional += 1
                continue
            assert set(edge['parents']) <= set(previous) and set(edge['children']) <= set(current)
        for row in current.values():
            assert row['event'] == event == delta['event'] and row['time'] == delta['time']
            incoming = [e for e in delta['tracking_events'] if e['status'] == 'shared' and row['node_id'] in e['children']]
            assert len(incoming) <= 1
            edge = incoming[0] if incoming else None
            parents = [previous[p] for p in edge['parents']] if edge else []
            continuing = edge is not None and edge['kind'] == 'continuation'
            if continuing:
                assert len(parents) == len(edge['children']) == 1 and nodes[row['node_id']]['inherited']
                assert parents[0]['segment_id'] == row['segment_id']
            else:
                assert row['segment_id'] not in all_segments and not nodes[row['node_id']]['inherited']
                assert not row['usable_surface_interval_valid'] and not row['interval_valid']
                branches += bool(edge)
            assert row['accepted_parent_segments'] == [p['segment_id'] for p in parents]
            assert row['accepted_parent_energies'] == [p['cumulative_measured_energy'] for p in parents]
            assert row['accepted_parent_usable_surface_energies'] == [p['cumulative_usable_surface_energy'] for p in parents]
            assert row['transition'] == (edge['kind'] if edge else 'new_segment')
            expected_reason = (None if row['usable_surface_interval_valid'] else
                               'missing_endpoint_power' if continuing else row['transition'])
            assert row['interval_exclusion_reason'] == expected_reason
            span = row['segment_observed_duration']
            np.testing.assert_equal(row['strict_time_fraction'], row['covered_duration']/span if span else None)
            strict += row['interval_valid']
        all_segments.update(r['segment_id'] for r in current.values())
        previous = current
    return dict(passed=True, **result, checked_strict_intervals=int(strict),
                checked_branch_children=branches, ignored_conditional_relationships=conditional,
                accepted_graph_and_parent_ledgers_match=True,
                scope='Independent saved-row arithmetic and graph bookkeeping, not physical identity or time-cadence convergence.')
