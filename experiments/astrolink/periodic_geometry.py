"""Explicit periodic geometry helpers for opt-in association paths."""
import numpy as np


def periodic_lengths(box):
    lengths=np.asarray(box,dtype=float)
    if lengths.shape!=(3,) or not np.isfinite(lengths).all() or (lengths<=0).any():
        raise ValueError('Require three positive finite periodic box lengths.')
    return lengths


def minimum_image_displacement(displacement,box):
    """Return the signed displacement in [-L/2,L/2) on each axis."""
    lengths=periodic_lengths(box)
    delta=np.asarray(displacement,dtype=float)
    if delta.shape[-1:]!=(3,) or not np.isfinite(delta).all():
        raise ValueError('Require finite displacements with three components.')
    return delta-lengths*np.floor(delta/lengths+.5)
