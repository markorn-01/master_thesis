"""Incremental source-free periodic grouping and conservative adjacent history.

One owned geometry catalog survives between pushes; two are used during a
push. No full history, previous Mach arrays, future support or hydro states
are retained. The caller must write/discard emitted deltas to bound its memory.
"""
import numpy as np

from experiments.astrolink.continuation_segments import assign_segments
from experiments.astrolink.expanded_event_tracking import expanded_tracking
from experiments.astrolink.shock_connectivity import connectivity_partition
from experiments.astrolink.streaming_history import interval_events
from experiments.astrolink.surface_history import HistorySettings
from experiments.turbulence.animate_spatial import validate_catalog
from experiments.turbulence.build_segment_history import event_rows


def owned_periodic_catalog(source):
    """Validate physical schema-4 samples and detach required arrays from views."""
    time=float(source['time'])
    if not np.isfinite(time):raise ValueError('Require a finite actual event time.')
    box,shape,spacing=validate_catalog(source,time)
    keys=('positions','normals','mach','mach_valid',
          'upstream_inside_any_source','downstream_inside_any_source')
    data={key:np.array(source[key],copy=True,order='C') for key in keys}
    p,n=data['positions'],data['normals']
    if n.shape!=p.shape or not np.isfinite(n).all() or np.any(np.linalg.norm(n,axis=1)<=0):
        raise ValueError('Require finite nonzero normals matching the periodic positions.')
    for key in ('upstream_inside_any_source','downstream_inside_any_source'):
        if data[key].shape!=(len(p),) or data[key].dtype.kind!='b' or data[key].any():
            raise ValueError('Source-free periodic catalogs require Boolean, false source-overlap flags.')
    data.update(time=time,grid_spacing=spacing,periodic_box_size=box.copy(),grid_shape=shape.copy())
    return data


class PeriodicStreamingShockHistory:
    """Emit one current delta with the unchanged two-gate adjacent policy.

    Only shared one-to-one continuations inherit IDs. Shared branches start
    new child IDs; gate-specific/ambiguous/unmatched cases remain separate.
    push is transactional with respect to validation/algorithm failures.
    No periodic delayed-support model is introduced.
    """
    def __init__(self,settings=None,*,support_backend='reference'):
        if support_backend not in ('reference','batched'):
            raise ValueError('support_backend must be reference or batched.')
        self.support_backend=support_backend
        self.settings=HistorySettings(max_partners=5) if settings is None else settings
        if self.settings.max_partners!=5:
            raise ValueError('Require the checked maximum-five adjacent model.')
        self._previous=None
        self._mapping={}
        self._next_segment=0
        self._next_relationship=0
        self._count=0
        self._observations=0
        self._spacing=None
        self._box=None
        self._shape=None
        self._closed=False
        self._max_processing_catalogs=0
        self._max_processing_geometry_bytes=0

    def footprint(self):
        geometry={} if self._previous is None else self._previous['geometry']
        return dict(events_received=self._count,closed=self._closed,
            retained_geometry_catalogs=int(self._previous is not None),
            retained_geometry_bytes=sum(a.nbytes for a in geometry.values()),
            retained_group_mapping_entries=len(self._mapping),retained_adjacent_intervals=0,
            max_processing_geometry_catalogs=self._max_processing_catalogs,
            max_processing_geometry_bytes=self._max_processing_geometry_bytes)

    def _prepare_catalog(self,catalog):
        return owned_periodic_catalog(catalog)

    def push(self,catalog):
        if self._closed:raise ValueError('Tracker is closed.')
        data=self._prepare_catalog(catalog)
        time,spacing,box,shape=(data[k] for k in ('time','grid_spacing','periodic_box_size','grid_shape'))
        if self._previous is not None and time<=self._previous['time']:
            raise ValueError('Events must arrive in strictly increasing actual time order.')
        if self._spacing is not None and (spacing!=self._spacing or not np.array_equal(box,self._box)
                                         or not np.array_equal(shape,self._shape)):
            raise ValueError('Require the same physical periodic grid throughout the stream.')
        partition=connectivity_partition(data['positions'],data['normals'],spacing,
            radius_cells=self.settings.grouping_radius_cells,max_angle_degrees=self.settings.normal_angle,
            min_display_size=self.settings.min_group_samples,periodic_box=box)
        geometry=dict(positions=data['positions'],normals=data['normals'],labels=partition['labels'].copy())
        index=self._count;records=[];events=[];pairs=[]
        if self._previous is not None:
            a=self._previous['geometry']
            for number,gate in enumerate(self.settings.association_gates):
                matcher=expanded_tracking
                if self.support_backend=='batched':
                    from experiments.turbulence.batched_support import batched_expanded_tracking
                    matcher=batched_expanded_tracking
                result=matcher(a['positions'],a['normals'],a['labels'],
                    geometry['positions'],geometry['normals'],geometry['labels'],gate,
                    max_partners=5,periodic_box=box)
                records.append(dict(parent_event=index-1,child_event=index,gate_index=number,
                    gate_reference_cells=gate*64,result=result))
            pairs,events=interval_events(index-1,records,self._next_relationship)
        groups=sorted(map(int,np.unique(geometry['labels'][geometry['labels']>=0])))
        mapping,bare_nodes,next_segment=assign_segments(self._mapping,groups,pairs,self._next_segment)
        nodes=[dict(node_id=f"e{index:04d}:g{row['group']}",event=index,time=time,**row) for row in bare_nodes]
        rows,accounting=event_rows(data,partition['labels'],nodes,index)
        relationships=[dict(event,available_event=index,available_time=time,
            parent_segments=[self._mapping[int(n.split(':g')[1])] for n in event['parents']],
            child_segments=[mapping[int(n.split(':g')[1])] for n in event['children']]) for event in events]
        for row in rows:
            row['segment_label']=f"T{row['segment_id']:02d}"
            incoming=[e for e in events if row['node_id'] in e['children']]
            row['start_reason']=('shared_continuation' if row['inherited'] else
                'shared_branch_new_segment' if any(e['status']=='shared' and e['kind']!='continuation' for e in incoming) else
                'gate_specific_no_inheritance' if any(e['status']=='distance_specific' for e in incoming) else 'no_shared_continuation')
        # All algorithms/statistics have succeeded. Neither emitted labels nor
        # caller input may alias the geometry retained for the next event.
        emitted_partition={key:value.copy() for key,value in partition.items()}
        processing=[geometry]+([] if self._previous is None else [self._previous['geometry']])
        self._max_processing_catalogs=max(self._max_processing_catalogs,len(processing))
        self._max_processing_geometry_bytes=max(self._max_processing_geometry_bytes,
            sum(a.nbytes for frame in processing for a in frame.values()))
        self._previous=dict(time=time,geometry=geometry)
        self._mapping=mapping
        self._next_segment=next_segment
        self._next_relationship+=len(events)
        self._observations+=len(nodes)
        self._count+=1
        self._spacing=spacing;self._box=box.copy();self._shape=shape.copy()
        return dict(event=index,time=time,partition=emitted_partition,nodes=nodes,
            tracking_events=events,relationships=relationships,adjacent_records=records,
            group_statistics=rows,accounting=accounting,support_records=[],footprint=self.footprint())

    def finish(self):
        if self._closed:raise ValueError('Tracker is closed.')
        self._previous=None;self._mapping={};self._box=None;self._shape=None;self._spacing=None
        self._closed=True
        return dict(events_received=self._count,group_observations=self._observations,
            segment_count=self._next_segment,tracking_event_count=self._next_relationship,
            footprint=self.footprint(),delayed_support_enabled=False,physical_identity_established=False)
