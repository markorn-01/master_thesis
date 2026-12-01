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


def batched_periodic_support(pa,na,la,pb,nb,lb,gate,normal_angle,box,*,chunk_rows=256):
    if box is None:
        raise ValueError('The batched support experiment requires periodic geometry.')
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError('chunk_rows must be a positive integer.')
    hits = {}; rows = np.flatnonzero(la >= 0)
    tree = cKDTree(np.mod(pb,box), boxsize=box)
    positions = np.mod(pa[rows],box)
    cosine = np.cos(np.deg2rad(normal_angle))
    parent_labels, child_labels = list(map(int,la)), list(map(int,lb))
    infinity = float('inf')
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
        displacement = pa[i]-pb[j]
        if not np.isfinite(displacement).all():
            raise ValueError('Require finite displacements with three components.')
        delta = displacement-box*np.floor(displacement/box+.5)
        distances = np.linalg.norm(delta,axis=1)
        for parent,child,distance in zip(i.tolist(),j.tolist(),distances.tolist()):
            key = (parent_labels[parent],child_labels[child])
            pair = hits.get(key)
            if pair is None:
                pair = ({},{}); hits[key] = pair
            a,b = pair
            a[parent] = min(a.get(parent,infinity),distance)
            b[child] = min(b.get(child,infinity),distance)
    return hits


def batched_expanded_tracking(pa,na,la,pb,nb,lb,gate,*,max_partners=5,periodic_box=None,chunk_rows=256):
    if periodic_box is None:
        return expanded_tracking(pa,na,la,pb,nb,lb,gate,max_partners=max_partners)
    return expanded_tracking(pa,na,la,pb,nb,lb,gate,max_partners=max_partners,periodic_box=periodic_box,
        _support_builder=partial(batched_periodic_support,chunk_rows=chunk_rows))
