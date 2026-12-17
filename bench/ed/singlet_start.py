"""A physical singlet common to two Gamma X0 representations on selected kagome tori.

Each sublattice carries maximal spin n/2. Coupling three such spins to
zero fixes the state up to phase. Only use geometries where it is invariant
under the little group. Check symmetry, normalization and moments explicitly.
"""
import math

import numpy as np


def amplitudes(n):
    from su2ed_proto import coupled
    if n % 2:
        raise ValueError('an even number of unit cells is required')
    weights = np.array([math.comb(n, i)**-0.5 for i in range(n+1)])
    return np.einsum('ijk,i,j,k->ijk', coupled(n, n, n, n, 0), weights, weights, weights)


def orbit_start(engine, n):
    """Normalized orbit coordinates for a full stored real SubEngine."""
    xp = engine.xp
    masks = [sum(1 << j for j, k in enumerate(engine._order) if k//n == a) for a in range(3)]
    states = (engine.arrs if xp is np else engine.dev)['ST']
    if len(states) != engine.dim or engine._st['rows'] != engine.dim:
        raise ValueError('requires all representatives and stabilizers')
    if xp is np:
        def count(mask):
            bits = np.ascontiguousarray(states & np.uint64(mask)).view('u1').reshape(len(states), -1)
            return np.unpackbits(bits, axis=1).sum(axis=1)
    else:
        pop = xp.ElementwiseKernel('T s, uint64 mask', 'int32 cnt',
                                   'cnt = __popcll(s & mask)', 'part_population')
        def count(mask):
            return pop(states, np.uint64(mask))
    amp = xp.asarray(amplitudes(n))[tuple(count(m) for m in masks)]
    size = engine.group_order / engine._st['STR'].astype(xp.float64)
    return amp * xp.sqrt(size)


def coupled_start(engine, n):
    """Unit coordinate of the three maximal-spin, zero-momentum multiplets."""
    h, b, xp = engine.eng.host, engine.B, engine.xp
    if h.tS or h.Nc != n:
        raise ValueError('requires singlet and matching cell count')
    key = ((n, h.part.zero),)*3 + (n,)
    _, shape, off = h.blocks[h.index[key]]
    if tuple(shape) != (1, 1, 1):
        raise ValueError('ambiguous maximal spin block')
    i = np.flatnonzero(b.oblk.reshape(-1, b.n12max)[:, 0] == off).item()
    v = xp.zeros(engine.n)
    v[int(b.ovoff[i])] = 1.
    if float(xp.linalg.norm(engine.symmetric(v) - v)) > 1e-10:
        raise ValueError('singlet is not invariant in this spatial block')
    return v


def moments(engine, v):
    xp = engine.xp
    y = xp.empty_like(v)
    engine.matvec(v, y)
    return [float(xp.linalg.norm(v)), float(xp.dot(v, y)), float(xp.dot(y, y))]


def exact_moments(n, j2=0):
    """Exact first two raw moments for the maximal-spin-per-part singlet.

    J1=1, spin 1/2. Each included shell must give two distinct neighbors
    on each other part per site, with no overlap between shells.
    """
    from fractions import Fraction
    if n < 2 or n % 2:
        raise ValueError('requires a positive even cell count')
    j = Fraction(str(j2))
    e = -Fraction(3*(n+2), 4)*(1+j)
    squared_weights = 2*n*(1+j*j)-4*(1+j)**2
    if squared_weights < 0 or (n < 4 and j):
        raise ValueError('incompatible shell counts')
    variance = Fraction(9*(3*n+2)*(n-2), 64*(n-1)**2)*squared_weights
    return e, e*e+variance
