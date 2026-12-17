"""Opt-in periodic support acceleration; candidate/selection rules are reused.

Batch tree queries and minimum-image arithmetic while retaining ascending
parent/child row traversal and first-insertion order in the support dictionaries.
Inputs to the private builder have already been validated and normals normalized
by _event_candidates. The default matcher still uses its reference builder.
"""
from functools import partial

import numpy as np
from scipy.spatial import cKDTree

from experiments.astrolink.expanded_event_tracking import expanded_tracking


def _first_seen_minima(parent_groups, child_groups, rows, distances):
    """Reduce repeated (parent group, child group, sample row) contributions.

    A dense surface can give a sample hundreds of compatible neighbors, but
    support stores only its nearest distance to each other group. Sort and
    reduce those repeated contributions in NumPy. Restore first-encounter
    order so downstream dictionary traversal and score sums stay unchanged.
    """
    order = np.lexsort((rows, child_groups, parent_groups))
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = ((parent_groups[order[1:]] != parent_groups[order[:-1]])
                  | (child_groups[order[1:]] != child_groups[order[:-1]])
                  | (rows[order[1:]] != rows[order[:-1]]))
    offsets = np.flatnonzero(starts)
    nearest = np.minimum.reduceat(distances[order], offsets)
    first = np.minimum.reduceat(order, offsets)
    encounter_order = np.argsort(first, kind='stable')
    return order[offsets][encounter_order], nearest[encounter_order]


def _extend_support(hits, parent_groups, child_groups, rows, distances, side):
    """Update each sample/group minimum once per chunk, in reference order."""
    indices, nearest = _first_seen_minima(parent_groups, child_groups, rows, distances)
    for parent, child, row, distance in zip(parent_groups[indices].tolist(),
            child_groups[indices].tolist(), rows[indices].tolist(), nearest.tolist()):
        pair = hits.setdefault((parent, child), ({}, {}))
        support = pair[side]
        previous = support.get(row)
        if previous is None or distance < previous:
            support[row] = distance


def batched_periodic_support(pa,na,la,pb,nb,lb,gate,normal_angle,box,*,chunk_rows=256):
    """Find compatible neighbors in bounded row chunks and reduce their support.

    The tree, distance/normal tests, row order and support definition match the
    reference. The optimization removes Python work per neighbor pair; it does
    not subsample surfaces or alter which temporal candidates are possible.
    """
    if box is None:
        raise ValueError('The batched support experiment requires periodic geometry.')
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError('chunk_rows must be a positive integer.')
    hits = {}; rows = np.flatnonzero(la >= 0)
    tree = cKDTree(np.mod(pb,box), boxsize=box)
    positions = np.mod(pa[rows],box)
    cosine = np.cos(np.deg2rad(normal_angle))
    for start in range(0,len(rows),chunk_rows):
        group = rows[start:start+chunk_rows]
        neighbors = tree.query_ball_point(positions[start:start+chunk_rows],gate,eps=0,
            workers=1,return_sorted=True)
        sizes = np.fromiter((len(n) for n in neighbors),dtype=np.int64,count=len(group))
        if not sizes.sum():
            continue
        i = np.repeat(group,sizes)
        j = np.concatenate([np.asarray(n,dtype=np.intp) for n in neighbors])
        dots = np.einsum('ij,ij->i',nb[j],na[i])
        # A vectorized dot can round differently from the reference matrix-vector
        # product. Re-evaluate the entire original neighbor row near the cutoff,
        # including negative-label neighbors, to preserve that reference decision.
        close = np.unique(i[np.abs(dots-cosine) <= 64*np.finfo(float).eps])
        for row in close:
            left,right = np.searchsorted(i,[row,row+1])
            dots[left:right] = nb[j[left:right]]@na[row]
        selected = (lb[j] >= 0)&(dots >= cosine)
        i,j = i[selected],j[selected]
        if not len(i):
            continue
        displacement = pa[i]-pb[j]
        if not np.isfinite(displacement).all():
            raise ValueError('Require finite displacements with three components.')
        delta = displacement-box*np.floor(displacement/box+.5)
        distances = np.linalg.norm(delta,axis=1)
        parent_groups, child_groups = la[i], lb[j]
        _extend_support(hits, parent_groups, child_groups, i, distances, 0)
        _extend_support(hits, parent_groups, child_groups, j, distances, 1)
    return hits


def batched_expanded_tracking(pa,na,la,pb,nb,lb,gate,*,max_partners=5,periodic_box=None,chunk_rows=256):
    if periodic_box is None:
        return expanded_tracking(pa,na,la,pb,nb,lb,gate,max_partners=max_partners)
    return expanded_tracking(pa,na,la,pb,nb,lb,gate,max_partners=max_partners,periodic_box=periodic_box,
        _support_builder=partial(batched_periodic_support,chunk_rows=chunk_rows))
