#!/usr/bin/env python3
"""Measure a lattice-position spin rule against the global lowest triplet.

H = sum_<ij> S_i.S_j, J=1. Sites use torus_geom(order='rows'); engine
codes have bit i = chain site i. In a local dense operator the first listed
position is the high bit, 0=down, 1=up; sigma^z=diag(-1,+1).
T_a moves the spin at x to x+a: image[translate_a(x)] = original[x].
T_a psi = exp(-i k.a) psi; P_k = sum_R exp(i k.R) T_R / N_cells.
Only fixed dSz=0,+1 operators are accepted. dSz=0 is measured using S+ b0.
All numerical execution, including the CPU checks, belongs on a compute node.
"""
import contextlib
import hashlib
import itertools
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import shlex
import sys
import tempfile
import time

import numpy as np
from gapcert.local import (EngineH, STATE_INFO, Z1, SP1, SM1, popcount,
                           casimir_sector, torus_level, lanczos_vector)
from explore.kagome_gap.torus.torus_geom import torus

ZERO_TOL = 1e-10
SPIN_TOL = 1e-8
ARCHIVED = {(2, 0, 0, 2): (-5.444875216971855, .3826683661246122),
            (2, -2, -2, -1): (-8.048270773540562, .28456717764174844),
            (1, 2, -3, 2): (-10.589965547014813, .20782874208029334),
            (2, 1, -2, 4): (-13.154318948470646, .15285553642307192)}


@dataclass(frozen=True)
class Rule:
    """Canonical rule. Use with_momentum() to change k and recompute its hash."""
    name: str
    positions: tuple
    dense: np.ndarray
    dSz: int
    placements: str
    momentum: tuple
    sha256: str
    spectral_norm: float


def _rule(name, positions, dense, placements, momentum):
    positions = tuple(tuple(p) for p in positions)
    if not 1 <= len(positions) <= 12:
        raise ValueError('rules require 1 <= k <= 12')
    if any(len(p) != 3 or any(type(v) is not int for v in p) or p[2] not in (0, 1, 2) for p in positions):
        raise ValueError('positions must be integer [n1,n2,sub], sub=0,1,2')
    if placements not in ('one', 'all') or len(momentum) != 2:
        raise ValueError('placements must be one/all; momentum must have two entries')
    momentum = tuple(Fraction(str(x)) % 1 for x in momentum)
    O = np.asarray(dense, dtype=np.complex128)
    if O.shape != (1 << len(positions),)*2 or not np.isfinite(O).all():
        raise ValueError('dense operator has wrong shape or nonfinite entries')
    pc = popcount(len(positions)); a, b = np.nonzero(O)
    changes = set((pc[a] - pc[b]).tolist())
    if len(changes) != 1 or not changes <= {0, 1}:
        raise ValueError('every nonzero matrix element must have one fixed dSz=0 or +1')
    if not np.any(O.imag):
        O = O.real.copy()
    O = np.ascontiguousarray(O); O.flags.writeable = False
    header = dict(name=name, positions=positions, placements=placements,
                  momentum=[str(x) for x in momentum], dSz=next(iter(changes)))
    h = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(',', ':')).encode())
    # Hash the canonical matrix, not the filename or a ZIP timestamp. Both
    # syntaxes hash identically when they describe bitwise identical matrices.
    h.update(np.ascontiguousarray(O, dtype='<c16').tobytes())
    return Rule(str(name), positions, O, header['dSz'], placements, momentum,
                h.hexdigest(), float(np.linalg.norm(O, 2)))


def load_rule(path):
    """Read JSON and optional adjacent NPZ; validate fixed dSz and hash content."""
    path = Path(path)
    with path.open() as f:
        data = json.load(f)
    k = len(data['positions']); spec = data['operator']
    if not 1 <= k <= 12:
        raise ValueError('rules require 1 <= k <= 12')
    if ('terms' in spec) == ('dense' in spec):
        raise ValueError('provide exactly one of terms or dense')
    if 'dense' in spec:
        with np.load(path.parent / spec['dense'], allow_pickle=False) as z:
            O = z[spec.get('key', 'O')].copy()
    else:
        O = np.zeros((1 << k,)*2, complex)
        for coef, factors in spec['terms']:
            local = [np.eye(2) for _ in range(k)]
            for i, kind in factors:
                if type(i) is not int or not 0 <= i < k or kind not in ('+', '-', 'z'):
                    raise ValueError('invalid term factor')
                local[i] = local[i] @ {'+': SP1, '-': SM1, 'z': Z1}[kind]
            term = np.ones((1, 1))
            for m in local:
                term = np.kron(term, m)
            O += complex(coef)*term
    return _rule(data['name'], data['positions'], O, data['placements'], data.get('momentum', [0, 0]))


def with_momentum(rule, momentum):
    """Return a rehashed rule at an explicitly supplied momentum (fractions)."""
    return _rule(rule.name, rule.positions, rule.dense, rule.placements, momentum)


def _key(t, x, y):
    p, q = t['T1']; r, s = t['T2']; d = p*s-q*r
    return ((x*s-y*r) % abs(d), (p*y-q*x) % abs(d))


def _permutation(t, shift):
    perm = np.arange(t['N'])
    for key, n in zip(('translate_a1', 'translate_a2'), shift):
        base = np.asarray(t[key])
        if n < 0:
            base = np.argsort(base)
        # Binary exponentiation also handles large lattice coordinates.
        n = abs(int(n))
        while n:
            if n & 1:
                perm = base[perm]
            base = base[base]; n >>= 1
    return perm


def place(t, positions, shift=(0, 0)):
    """Map lattice positions to distinct rows-order sites, with signed shifts."""
    origins = {sub: next(i for i, (c, a) in enumerate(zip(t['cell'], t['sublattice']))
                         if a == sub and _key(t, *c) == _key(t, 0, 0)) for sub in range(3)}
    sites = [int(_permutation(t, (p[0]+shift[0], p[1]+shift[1]))[origins[p[2]]]) for p in positions]
    if len(set(sites)) != len(sites):
        raise ValueError('rule does not fit on this torus')
    return sites


def region_bonds(t, positions):
    """JSON-ready inner/boundary bonds and periodic self-contact diagnostics.

    Bond pairs index positions, not placed torus sites. Infinite-lattice
    bonds are enumerated on unreduced cells, independently of the torus.
    """
    positions = [tuple(p) for p in positions]
    sites = place(t, positions)
    index = {p: i for i, p in enumerate(positions)}
    lattice = set()
    if positions:
        xs, ys, _ = zip(*positions)
        for x in range(min(xs)-1, max(xs)+2):
            for y in range(min(ys)-1, max(ys)+2):
                for a, b in (((x, y, 0), (x, y, 1)),
                             ((x, y, 0), (x, y, 2)),
                             ((x, y, 1), (x, y, 2)),
                             ((x, y, 0), (x-1, y, 1)),
                             ((x, y, 0), (x, y-1, 2)),
                             ((x-1, y, 1), (x, y-1, 2))):
                    if a in index and b in index:
                        lattice.add(tuple(sorted((index[a], index[b]))))
    placed_index = {site: i for i, site in enumerate(sites)}
    inner = set(); boundary = 0
    for a, b, *_ in t['bonds']:
        if a in placed_index and b in placed_index:
            inner.add(tuple(sorted((placed_index[a], placed_index[b]))))
        elif (a in placed_index) != (b in placed_index):
            boundary += 1
    return dict(lattice_bonds=[list(p) for p in sorted(lattice)],
                torus_bonds=[list(p) for p in sorted(inner)],
                wrap_bonds=[list(p) for p in sorted(inner-lattice)],
                missing_bonds=[list(p) for p in sorted(lattice-inner)],
                boundary_bonds=boundary, wraps=bool(inner-lattice))


def region_positions(t, sites):
    """Unwrap a connected region by BFS and minimal-image length-1/2 bonds.

    The first site's cell is the origin. Sublattices are never relabelled.
    Each newly visited neighbour uses its unique shortest image; winding
    cycles need not close in the lift. The resulting sites are checked by place.
    """
    sites = list(map(int, sites))
    if not sites or len(set(sites)) != len(sites):
        raise ValueError('region must contain distinct sites')
    adjacency = {i: [] for i in sites}
    for i, j, *_ in t['bonds']:
        if i in adjacency and j in adjacency:
            adjacency[i].append(j); adjacency[j].append(i)
    off = np.array([[0., 0.], [.5, 0.], [0., .5]])
    metric = np.array([[1., .5], [.5, 1.]])
    lift = {sites[0]: np.array([0, 0], int)}; queue = [sites[0]]
    for i in queue:
        for j in sorted(adjacency[i]):
            if j in lift:
                continue
            # A nearest-neighbour cell displacement is in {-1,0,1}^2;
            # filter by torus equivalence, then by the lattice metric.
            candidates = []
            for dx, dy in itertools.product(range(-1, 2), repeat=2):
                ci = t['cell'][i]; cj = t['cell'][j]
                if _key(t, ci[0]+dx, ci[1]+dy) != _key(t, *cj):
                    continue
                delta = np.array([dx, dy])+off[t['sublattice'][j]]-off[t['sublattice'][i]]
                if abs(delta @ metric @ delta - .25) < 1e-12:
                    candidates.append((dx, dy))
            if len(candidates) != 1:
                raise ValueError('ambiguous minimal-image bond displacement')
            lift[j] = lift[i]+candidates[0]; queue.append(j)
    if len(lift) != len(sites):
        raise ValueError('region is not connected through its own bonds')
    positions = [[int(lift[i][0]), int(lift[i][1]), int(t['sublattice'][i])] for i in sites]
    origin = t['cell'][sites[0]]
    if place(t, positions, origin) != sites:
        raise AssertionError('unwrapped positions did not reproduce archived sites')
    return positions


def allowed_momenta(t):
    """Every dual character of the torus, as exact Fraction pairs in [0,1)."""
    p, q = t['T1']; r, s = t['T2']; d = p*s-q*r
    return sorted({(Fraction(s*i-q*j, d) % 1, Fraction(-r*i+p*j, d) % 1)
                   for i in range(abs(d)) for j in range(abs(d))})


def _allowed(t, k):
    return all(sum(a*b for a, b in zip(k, v)).denominator == 1 for v in (t['T1'], t['T2']))


def _cells(t):
    return [tuple(c) for c, sub in zip(t['cell'], t['sublattice']) if sub == 0]


def _phase(k, R):
    angle = 2*math.pi*float(sum(a*b for a, b in zip(k, R)))
    z = complex(math.cos(angle), math.sin(angle))
    return z.real if abs(z.imag) < 1e-14 else z


def _codes(n, p):
    if not 0 <= p <= n:
        return np.empty(0, np.int64)
    return np.sort(np.fromiter((sum(1 << i for i in c) for c in itertools.combinations(range(n), p)),
                              dtype=np.int64, count=math.comb(n, p)))


def _expand(codes, sites, xp, high=False):
    out = xp.zeros(len(codes), dtype=xp.int64)
    for j, site in enumerate(sites):
        out |= ((codes >> (len(sites)-1-j if high else j)) & 1) << site
    return out


def apply_rule(eh, nup, v, rule, t):
    """Gather Psi_p[a,r], GEMM O[p+dSz,p] Psi_p, scatter via Lin tables.

    Spectator configurations are enumerated once per up-count; column chunks
    cap index temporaries. There are no full-sector permutation/index caches.
    Every target belongs to just one block per placement (plain += is valid).
    """
    if rule.placements == 'all' and not _allowed(t, rule.momentum):
        raise ValueError('momentum not allowed on this torus')
    xp = eh.op(nup).xp; eh.sector(nup+rule.dSz)
    shifts = _cells(t) if rule.placements == 'all' else [(0, 0)]
    phases = [_phase(rule.momentum, R) if rule.placements == 'all' else 1. for R in shifts]
    dtype = xp.result_type(v.dtype, rule.dense.dtype, np.asarray(phases).dtype)
    out = xp.zeros(len(eh.st[nup+rule.dSz]), dtype=dtype)
    pc = popcount(len(rule.positions)); k = len(rule.positions)
    for R, phase in zip(shifts, phases):
        A = place(t, rule.positions, R); rest = [i for i in range(eh.n) if i not in A]
        for p in range(k+1-rule.dSz):
            aa = np.flatnonzero(pc == p); bb = np.flatnonzero(pc == p+rule.dSz)
            block = rule.dense[np.ix_(bb, aa)]
            if not np.any(block):
                continue
            spectators = _codes(len(rest), nup-p)
            ai = _expand(xp.asarray(aa), A, xp, high=True)
            bi = _expand(xp.asarray(bb), A, xp, high=True)
            step = max(1, (1 << 22)//max(len(aa), len(bb)))
            Ox = xp.asarray(block)
            for start in range(0, len(spectators), step):
                rb = _expand(xp.asarray(spectators[start:start+step]), rest, xp)
                ix = eh.index(nup, ai[:, None] | rb[None, :], xp)
                psi = v[ix]; del ix
                result = Ox @ psi; del psi
                ix = eh.index(nup+rule.dSz, bi[:, None] | rb[None, :], xp)
                out[ix] += phase*result
    return out


def _translate(eh, nup, v, perm):
    xp = eh.op(nup).xp; out = xp.empty_like(v)
    for start in range(0, len(v), 1 << 20):
        s = xp.asarray(eh.st[nup][start:start+(1 << 20)])
        image = xp.zeros(len(s), dtype=xp.int64)
        for i, j in enumerate(perm):
            image |= ((s >> i) & 1) << int(j)
        out[eh.index(nup, image, xp)] = v[start:start+len(s)]
    return out


def momentum_label(k):
    """Label Gamma/M/K by Cartesian reciprocal vectors (b1,b2 at 120 deg)."""
    a = np.array([[1., .5], [0., math.sqrt(3)/2]])
    reciprocal = 2*math.pi*np.linalg.inv(a).T
    targets = [('Gamma', (0, 0)), ('M', (.5, 0)), ('M', (0, .5)),
               ('M', (.5, .5)), ('K', (2/3, 1/3)), ('K', (1/3, 2/3))]
    for label, target in targets:
        delta = np.array([float(x) for x in k])-target
        delta -= np.rint(delta)
        if np.linalg.norm(reciprocal @ delta) < 1e-10:
            return label
    return None


def momentum_weights(eh, nup, vectors, t):
    """Uniform-source mixture weights of all momenta; assert sum=1 to 1e-12."""
    xp = eh.op(nup).xp
    vectors = vectors if isinstance(vectors, (list, tuple)) else [vectors[:, c] for c in range(vectors.shape[1])] if vectors.ndim == 2 else [vectors]
    norm = sum(float(xp.vdot(v, v).real) for v in vectors)
    if norm == 0:
        return []
    corr = []
    for R in _cells(t):
        perm = _permutation(t, R)
        corr.append(sum(complex(xp.vdot(v, _translate(eh, nup, v, perm))) for v in vectors)/norm)
    result = []
    for k in allowed_momenta(t):
        weight = sum(complex(_phase(k, R))*c for R, c in zip(_cells(t), corr))/len(corr)
        assert abs(weight.imag) <= 1e-12, ('imaginary momentum weight', weight)
        assert weight.real >= -1e-12, ('negative momentum weight', weight)
        result.append(dict(k=[str(x) for x in k], label=momentum_label(k),
                           weight=max(0., weight.real), imaginary_residual=abs(weight.imag)))
    assert abs(sum(x['weight'] for x in result)-1.) <= 1e-12, result
    return result


def _host(x):
    return x.get() if hasattr(x, 'get') else np.asarray(x)


def _mv(eh, nup, v):
    """Real engines applied separately to real and imaginary parts."""
    op = eh.op(nup); xp = op.xp
    if xp.iscomplexobj(v):
        yr = xp.empty(v.shape, dtype=xp.float64); yi = xp.empty_like(yr)
        op.matvec(xp.ascontiguousarray(v.real), yr)
        op.matvec(xp.ascontiguousarray(v.imag), yi)
        return yr+1j*yi
    out = xp.empty_like(v)
    op.matvec(xp.ascontiguousarray(v), out)
    return out


def _s2(eh, nup, v):
    xp = eh.op(nup).xp; norm = float(xp.vdot(v, v).real)
    if norm == 0:
        return None
    value = 0.
    for part in (v.real, v.imag) if xp.iscomplexobj(v) else (v,):
        q = float(xp.dot(part, part))
        if q:
            value += q*casimir_sector(eh, nup, xp.ascontiguousarray(part/math.sqrt(q)), xp)
    return value/norm


def _raise(eh, nup, v):
    xp = eh.op(nup).xp; eh.sector(nup+1)
    out = xp.zeros(len(eh.st[nup+1]), dtype=v.dtype)
    for start in range(0, len(v), 1 << 20):
        s = xp.asarray(eh.st[nup][start:start+(1 << 20)])
        for i in range(eh.n):
            mask = ((s >> i) & 1) == 0
            out[eh.index(nup+1, s[mask] | (1 << i), xp)] += v[start:start+len(s)][mask]
    return out


def triplet_level(eh, nup1, seeds=(42, 7, 3, 11, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59), max_dim=12):
    """Lowest Sz=1 level, spin checks and one deflated next-level run.

    Completeness uses EngineH.level's independent-start rank test, not a
    mathematical multiplicity proof. The source Krylov weight audits coverage.
    Returns (metadata, device basis); unavailable if any member has S != 1.
    """
    E, V, record = eh.level(nup1, seeds=seeds, max_dim=max_dim)
    xp = eh.op(nup1).xp
    spins = [_s2(eh, nup1, V[:, c]) for c in range(V.shape[1])]
    available = all(abs(x-2) <= SPIN_TOL for x in spins)
    used = len(record['starts'])
    meta = dict(E_t=E, degeneracy=int(V.shape[1]), S2=spins, residuals=record['residuals'],
                gram_eigenvalues=np.linalg.eigvalsh(_host(V.conj().T @ V)).tolist(),
                start_gram_eigenvalues=record['gram_eigenvalues'], starts=record['starts'],
                complete=available, available=available, next_level=None, separation=None,
                coverage=f'whole lowest Sz=1 level; independent-start rank closure ({used} starts used, at most {len(seeds)}, max_dim={max_dim})' if available else
                'unavailable: global lowest S=1 need not be the lowest Sz=1 level')
    op = eh.op(nup1)
    try:
        op.defl = [(V[:, c], 100.) for c in range(V.shape[1])]
        nxt, En, res, steps = lanczos_vector(op, seed=61)
        meta.update(next_level=En, separation=En-E, next_residual=res, next_steps=steps)
        del nxt
    finally:
        op.defl = []
    return meta, V if available else None


def _krylov_real(eh, nup, v, Et, maxit=2000, check_every=10):
    """Three-term spectral quadrature; only three sector vectors are retained.

    edc.hubbard.sym records A/B with v0, but its energy-only convergence may
    precede weight convergence. Check the window weight as well as the Ritz
    energy. At maxit absence of a Ritz hit is reported, never called proven zero.
    """
    from scipy.linalg import eigh_tridiagonal
    xp = eh.op(nup).xp; op = eh.op(nup)
    norm = float(xp.dot(v, v)); q = xp.ascontiguousarray(v/math.sqrt(norm))
    previous = xp.zeros_like(q); z = xp.empty_like(q); beta = 0.
    alpha, off = [], []; old = None; stable = 0; weight = 0.; low = None
    for step in range(1, maxit+1):
        op.matvec(q, z); z -= beta*previous
        a = float(xp.dot(q, z)); z -= a*q
        b = float(xp.linalg.norm(z)); alpha.append(a)
        if step % check_every == 0 or b < 1e-13 or step == maxit:
            e, U = eigh_tridiagonal(np.array(alpha), np.array(off)) if step > 1 else (np.array(alpha), np.ones((1, 1)))
            low = float(e[0]); weight = float(np.sum(U[0, np.abs(e-Et) <= 1e-8]**2))
            hit = abs(low-Et) <= 1e-10
            stable = stable+1 if old is not None and abs(weight-old) < 1e-10 and hit else 0
            if stable >= 2 or b < 1e-13:
                return dict(weight=weight, lowest_ritz=low, steps=step, converged=bool(hit and (stable >= 2 or b < 1e-13)),
                            status='converged' if hit else 'invariant Krylov space has no target-level weight')
            old = weight
        if step == maxit:
            break
        off.append(b); previous, q, z = q, z, previous
        q /= b; beta = b
    return dict(weight=weight, lowest_ritz=low, steps=maxit, converged=False,
                status='maximum reached; target weight absent or convergence unresolved')


def _krylov(eh, nup, v, Et):
    xp = eh.op(nup).xp; total = float(xp.vdot(v, v).real); records = []
    for part in (v.real, v.imag) if xp.iscomplexobj(v) else (v,):
        norm = float(xp.dot(part, part))
        if norm > 0:
            records.append(dict(norm_fraction=norm/total, **_krylov_real(eh, nup, part, Et)))
    return dict(value=sum(r['norm_fraction']*r['weight'] for r in records), parts=records)


class _Phases:
    def __init__(self, device):
        names = ('singlet', 'triplet', 'source', 'energy', 'krylov', 'momentum')
        self.timing = {name: 0. for name in names}
        self.memory = {name: dict(in_use_peak=0, reserved_peak=0) for name in names} if device == 'gpu' else {}
        self.device = device

    @contextlib.contextmanager
    def phase(self, name):
        t0 = time.perf_counter()
        if self.device != 'gpu':
            try:
                yield
            finally:
                self.timing[name] = self.timing.get(name, 0.)+time.perf_counter()-t0
            return
        import cupy as cp
        pool = cp.get_default_memory_pool(); peaks = dict(in_use_peak=pool.used_bytes(), reserved_peak=pool.total_bytes())
        def sample():
            peaks['in_use_peak'] = max(peaks['in_use_peak'], pool.used_bytes())
            peaks['reserved_peak'] = max(peaks['reserved_peak'], pool.total_bytes())
        def alloc(size):
            sample(); mem = pool.malloc(size); sample(); return mem
        try:
            with cp.cuda.using_allocator(alloc):
                yield
            cp.cuda.get_current_stream().synchronize()
        finally:
            sample(); self.memory[name] = {k: max(v, self.memory.get(name, {}).get(k, 0)) for k, v in peaks.items()}
            self.timing[name] = self.timing.get(name, 0.)+time.perf_counter()-t0


def _load_vectors(path, eh, nup, t):
    """Validate and reorder complete sector-code files; never assume row order."""
    xp = eh.op(nup).xp
    with np.load(path, allow_pickle=False) as z:
        if 'torus' in z and not np.array_equal(z['torus'], np.array(tuple(t['T1'])+tuple(t['T2']))):
            raise ValueError('state file torus does not match the measured torus')
        codes = np.asarray(z['codes'], np.int64); V = np.asarray(z['V'])
        V = np.asarray(V, dtype=np.complex128 if np.iscomplexobj(V) else np.float64)
        if V.ndim == 1:
            V = V[:, None]
        if V.ndim != 2 or V.shape[1] == 0 or not np.isfinite(V).all():
            raise ValueError('V must have finite, nonempty vector columns')
        if codes.ndim != 1 or len(codes) != len(eh.st[nup]) or V.shape[0] != len(codes):
            raise ValueError('reference must list every code of its sector exactly once')
        if np.array_equal(codes, np.asarray(eh.st[nup], np.int64)):
            W = V                                   # saved in the engine's own row order (save=DIR): no sort, no scatter
        else:
            order = np.argsort(codes)
            if not np.array_equal(codes[order], np.sort(eh.st[nup])):
                raise ValueError('reference codes do not match this sector')
            # Host scatter avoids another full device copy of the file.
            W = np.empty_like(V); ix = eh.index(nup, codes, np); W[ix] = V
        meta = {k: z[k].item() for k in ('E', 'complete', 'coverage', 'next_level',
                                      'separation', 'next_residual', 'kind') if k in z}
        if 'residuals_saved' in z:
            meta['residuals_saved'] = z['residuals_saved'].tolist()
        elif 'residuals' in z:
            meta['residuals_saved'] = z['residuals'].tolist()
    W = xp.asarray(W); gram = _host(W.conj().T @ W)
    if np.max(np.abs(gram-np.eye(W.shape[1]))) > 1e-10:
        raise ValueError('state columns must be orthonormal to 1e-10')
    energies, residuals = [], []
    for c in range(W.shape[1]):
        h = _mv(eh, nup, W[:, c]); E = float(xp.vdot(W[:, c], h).real)
        energies.append(E)
        residuals.append(float(xp.linalg.norm(h-E*W[:, c])))
    E = float(meta.get('E', np.mean(energies)))
    if not math.isfinite(E) or max(abs(e-E) for e in energies) > 1e-9 or max(residuals) > 1e-8:
        raise ValueError('supplied states are not one eigenlevel (energy tol 1e-9, residual tol 1e-8)')
    return E, W, dict(meta, residuals=residuals, gram_eigenvalues=np.linalg.eigvalsh(gram).tolist())


def _save_vectors(directory, eh, nup, V, t, kind, **meta):
    """Atomically archive host columns, with at most one extra device column."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    periods = tuple(t['T1'])+tuple(t['T2'])
    path = directory / (('S0_' if kind == 'singlet' else 'S1_')+
                        ','.join(map(str, periods))+'.npz')
    dtype = np.complex128 if np.issubdtype(V.dtype, np.complexfloating) else np.float64
    host = np.empty(V.shape, dtype=dtype, order='F')
    xp = eh.op(nup).xp
    for c in range(V.shape[1]):
        column = xp.ascontiguousarray(V[:, c], dtype=dtype)
        if hasattr(column, 'get'):
            column.get(out=host[:, c])
        else:
            host[:, c] = column
        del column
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=path.name+'.', suffix='.tmp', delete=False) as f:
            temporary = f.name
            np.savez(f, codes=np.asarray(eh.st[nup], dtype=np.int64), V=host,
                     torus=np.array(periods), N=t['N'], kind=kind, **meta)
        os.replace(temporary, path)
    finally:
        del host
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return dict(path=str(path), bytes=path.stat().st_size, columns=int(V.shape[1]))


def _range(A, G):
    g, U = np.linalg.eigh((G+G.conj().T)/2)
    keep = g > 1e-12*max(g.max(), 1e-300)
    W = U[:, keep]/np.sqrt(g[keep])
    ev = np.linalg.eigvalsh(W.conj().T @ ((A+A.conj().T)/2) @ W)
    return [float(ev[0]), float(ev[-1])]


def _sector_label(weights):
    one = next((x for x in weights if x['weight'] >= 1-1e-10), None)
    def label(x):
        return ','.join(x['k']) + ((' '+x['label']) if x['label'] else '')
    return label(one) if one else '; '.join(label(x) for x in weights if x['weight'] > 1e-10)


def measure(T1, T2, rule, device='gpu', singlet=None, reference='ed', krylov=True, save=None):
    """Return JSON-ready diagnostics, mixture traces, and ranges on range(G).

    singlet/reference NPZ: codes (bit i=chain site i), orthonormal V columns,
    E (optional for singlet), and reference complete/coverage. All columns must
    be eigenstates of one level. A user file's global-lowest/completeness claim
    is recorded as supplied, not independently certified. save archives only
    checked ED levels; with reference='ed' it solves even for an unusable source.
    """
    if device not in ('gpu', 'cpu'):
        raise ValueError('device must be gpu or cpu')
    if not isinstance(rule, Rule):
        rule = load_rule(rule)
    t = torus(T1, T2, order='rows'); nup = t['N']//2; phases = _Phases(device)
    timestamp = datetime.now(timezone.utc).isoformat() if save is not None else None
    shifts = _cells(t) if rule.placements == 'all' else [(0, 0)]
    allowed = _allowed(t, rule.momentum) if rule.placements == 'all' else True
    result = dict(torus={k: t[k] for k in ('name', 'N', 'T1', 'T2')},
                  rule=dict(name=rule.name, sha256=rule.sha256, positions=rule.positions,
                            placements=rule.placements, number_of_placements=len(shifts), dSz=rule.dSz,
                            momentum=[str(x) for x in rule.momentum], momentum_allowed=allowed,
                            B=len(shifts)*rule.spectral_norm), checks=[], timing=phases.timing, gpu_memory=phases.memory)
    if save is not None:
        result['saved'] = {}
        phases.timing['save'] = 0.
        if device == 'gpu':
            phases.memory['save'] = dict(in_use_peak=0, reserved_peak=0)
    def check(name, value, tolerance, passed=None, required=None):
        passed = abs(value) <= tolerance if passed is None else passed
        result['checks'].append(dict(name=name, value=float(value), tolerance=tolerance, passed=bool(passed)))
        if required is not None:
            result['checks'][-1]['required'] = required
        if not passed:
            raise AssertionError(f'{name}: {value} (tolerance {tolerance})')
    def record_momentum(name, weights):
        if weights:
            check(name+' momentum sum', sum(x['weight'] for x in weights)-1., 1e-12)
            check(name+' momentum imaginary part', max(x['imaginary_residual'] for x in weights), 1e-12)
    if not allowed:
        result['status'] = 'momentum not allowed on this torus'; return result
    try:
        result['rule']['placed_sites'] = place(t, rule.positions)
    except ValueError as e:
        result['status'] = str(e); return result
    region = result['rule']['region'] = region_bonds(t, rule.positions)
    check('region lattice bonds present on torus', len(region['missing_bonds']), 0, required=True)
    if region['wraps']:
        warning = (f"Region wrap pairs {region['wrap_bonds']} connect through the torus periods; "
                   'the operator acts on a different local graph than on the infinite lattice.')
        result.setdefault('warnings', []).append(warning)
        print(warning, file=sys.stderr, flush=True)
    with phases.phase('singlet'):
        if singlet is None:
            TL = torus_level((T1, T2), device); eh = TL['eh']; V = TL['V']; Es = TL['E0']
            info = STATE_INFO[t['name']]
            residuals = info['level']['residuals']; origin = 'ED: torus_level'
            del TL
        else:
            eh = EngineH(t['N'], t['bonds'], device)
            Es, V, info = _load_vectors(singlet, eh, nup, t)
            residuals = info['residuals']; origin = str(singlet)
        xp = eh.op(nup).xp; d = V.shape[1]
        spins = [_s2(eh, nup, V[:, c]) for c in range(d)]
        for c, s2 in enumerate(spins):
            check(f'singlet S2[{c}]', s2, 1e-8)
        result['singlet'] = dict(E_s=Es, degeneracy=d, residuals=residuals, S2=spins, source=origin)
        archived = ARCHIVED.get(tuple(T1)+tuple(T2))
        if archived:
            check('archived E_s', Es-archived[0], 1e-9)
    if save is not None and singlet is None:
        with phases.phase('save'):
            result['saved']['singlet'] = _save_vectors(save, eh, nup, V, t, 'singlet',
                E=Es, residuals=residuals, S2=spins, complete=True,
                coverage=f'complete lowest singlet level from torus_level ({timestamp})')
    with phases.phase('momentum'):
        result['singlet']['momentum_weights'] = momentum_weights(eh, nup, V, t)
        record_momentum('singlet', result['singlet']['momentum_weights'])
    # Release the singlet device columns as soon as each source is formed.
    nested_momentum_before = phases.timing['momentum']
    with phases.phase('source'):
        sources, items, original_norms = [], [], []
        B = result['rule']['B']
        for c in range(d):
            b0 = apply_rule(eh, nup, V[:, c], rule, t)
            norm = float(xp.vdot(b0, b0).real); ratio = math.sqrt(norm)/B
            check(f'source[{c}] norm bound excess', max(0., ratio-1.), 1e-10)
            zero = ratio <= ZERO_TOL; original_norms.append(norm)
            item = dict(norm2=norm, norm_over_B=ratio, zero=zero, S_z=rule.dSz,
                        partner_used=rule.dSz == 0, measured_S_z=1, S2=None, spin1=False,
                        momentum_weights=[], momentum_sector=None)
            if zero:
                sources.append(None)
            else:
                # A dSz=0 source can contain an annihilated singlet component.
                # Check b0 too, so raising cannot hide non-triplet content.
                s20 = _s2(eh, nup, b0) if rule.dSz == 0 else None
                b = _raise(eh, nup, b0) if rule.dSz == 0 else b0
                partner_s2 = _s2(eh, nup+1, b)
                item['S2'] = partner_s2 if partner_s2 is not None else s20
                item['partner_S2'] = partner_s2
                item['original_S2'] = s20 if s20 is not None else item['S2']
                item['spin1'] = (partner_s2 is not None and abs(partner_s2-2) <= SPIN_TOL and
                                 abs(item['original_S2']-2) <= SPIN_TOL)
                if rule.dSz == 0:
                    with phases.phase('momentum'):
                        item['momentum_weights'] = momentum_weights(eh, nup, b0, t)
                sources.append(b)
            items.append(item)
            del b0
        del V
    # dSz=0 momentum is measured before discarding b0. Avoid double-counting
    # that nested phase in the source timing.
    phases.timing['source'] -= phases.timing['momentum']-nested_momentum_before
    with phases.phase('momentum'):
        for c, (b, item) in enumerate(zip(sources, items)):
            if b is not None and not item['momentum_weights'] and float(xp.vdot(b, b).real) > 0:
                item['momentum_weights'] = momentum_weights(eh, nup+1, b, t)
            if item['momentum_weights']:
                item['momentum_sector'] = _sector_label(item['momentum_weights'])
                record_momentum(f'source[{c}]', item['momentum_weights'])
        norm_mix = sum(original_norms)/d; mixzero = math.sqrt(norm_mix)/B <= ZERO_TOL
        mixweights = []
        nonzero_items = [i for i in items if not i['zero']]
        if nonzero_items and not mixzero:
            denom = sum(i['norm2'] for i in nonzero_items)
            for j, entry in enumerate(nonzero_items[0]['momentum_weights']):
                weight = sum(i['norm2']*i['momentum_weights'][j]['weight'] for i in nonzero_items)/denom
                mixweights.append(dict(entry, weight=weight))
            record_momentum('source mixture', mixweights)
        spin1 = all(i['zero'] or i['spin1'] for i in items) and not mixzero
        mixs2 = sum(i['norm2']*i['original_S2'] for i in nonzero_items)/sum(i['norm2'] for i in nonzero_items) if nonzero_items and not mixzero else None
        result['source'] = dict(per_state=items, mixture=dict(norm2=norm_mix, norm_over_B=math.sqrt(norm_mix)/B,
            zero=mixzero, S_z=rule.dSz, measured_S_z=1, S2=mixs2, spin1=spin1,
            momentum_weights=mixweights, momentum_sector=_sector_label(mixweights), partner_used=rule.dSz == 0))
    result.update(R=None, w=None, triplet_reference=None)
    # No source energy or overlap is evaluated for a zero/non-triplet source.
    if not mixzero and spin1:
        active = [i for i, b in enumerate(sources) if b is not None]
        G = np.zeros((d, d), complex); F = np.zeros_like(G)
        with phases.phase('energy'):
            for j in active:
                hb = _mv(eh, nup+1, sources[j])
                for i in active:
                    G[i, j] = complex(xp.vdot(sources[i], sources[j]))
                    F[i, j] = complex(xp.vdot(sources[i], hb))-Es*G[i, j]
                del hb
            check('G relative Hermitian error', np.max(np.abs(G-G.conj().T))/max(np.max(np.abs(G)), 1e-300), 1e-10)
            check('F relative Hermitian error', np.max(np.abs(F-F.conj().T))/max(np.max(np.abs(F)), 1e-300), 1e-10)
            result['R'] = dict(mixture=float(np.trace(F).real/np.trace(G).real), range=_range(F, G),
                               per_state=[float(F[i, i].real/G[i, i].real) if i in active else None for i in range(d)])
    # Saving an ED reference is independent of whether this probe is usable.
    refV = None
    if (not mixzero and spin1) or (save is not None and reference == 'ed'):
        with phases.phase('triplet'):
            if reference == 'ed':
                ref, refV = triplet_level(eh, nup+1)
            elif reference == 'none':
                ref = dict(available=False, complete=False, coverage='none')
            else:
                Et, refV, info = _load_vectors(reference, eh, nup+1, t)
                if 'complete' not in info or 'coverage' not in info or 'E' not in info:
                    raise ValueError('reference file requires E, complete, coverage')
                if not isinstance(info['complete'], bool) or not isinstance(info['coverage'], str):
                    raise ValueError('reference complete must be bool and coverage must be text')
                s2 = [_s2(eh, nup+1, refV[:, c]) for c in range(refV.shape[1])]
                available = all(abs(s-2) <= SPIN_TOL for s in s2)
                complete = bool(info['complete'])
                ref = dict(info)
                ref.update(E_t=Et, degeneracy=int(refV.shape[1]), S2=s2,
                    available=available, complete=complete and available,
                    next_level=info.get('next_level'), separation=info.get('separation'))
                if 'next_level' in info or 'separation' in info:
                    ref['next_level_source'] = 'file'
                ref['coverage'] = ('user supplied complete: ' if complete else 'incomplete: ')+str(info['coverage'])
                if not available:
                    ref['coverage'] = 'unavailable: supplied level contains non-triplets'; refV = None
            if 'E_t' in ref:
                ref['gap'] = ref['E_t']-Es
                if archived and ref.get('available') and ref.get('complete'):
                    check('archived gap', ref['gap']-archived[1], 1e-9)
            result['triplet_reference'] = ref
        if save is not None and reference == 'ed' and ref['available']:
            with phases.phase('save'):
                result['saved']['triplet'] = _save_vectors(save, eh, nup+1, refV, t, 'triplet',
                    E=ref['E_t'], complete=bool(ref['complete']), coverage=ref['coverage'],
                    residuals=ref['residuals'], S2=ref['S2'], next_level=ref['next_level'],
                    separation=ref['separation'], next_residual=ref['next_residual'])
        if refV is not None and not mixzero and spin1:
            with phases.phase('energy'):
                Q = np.zeros((refV.shape[1], d), complex)
                for j in active:
                    Q[:, j] = _host(refV.conj().T @ sources[j])
                Pt = Q.conj().T @ Q
                per = [float(Pt[i, i].real/G[i, i].real) if i in active else None for i in range(d)]
                result['w'] = dict(mixture=float(np.trace(Pt).real/np.trace(G).real), range=_range(Pt, G),
                                   per_state=per, coverage=ref['coverage'], krylov=None)
                check('w in [0,1]', max(0., -result['w']['range'][0], result['w']['range'][1]-1.), 1e-10)
            del refV
            if krylov:
                with phases.phase('krylov'):
                    records = [_krylov(eh, nup+1, sources[i], ref['E_t']) if i in active else None for i in range(d)]
                    differences = [abs(per[i]-r['value']) if r else None for i, r in enumerate(records)]
                    mix = sum(G[i, i].real*r['value'] for i, r in enumerate(records) if r)/np.trace(G).real
                    result['w']['krylov'] = dict(per_state=records, mixture=float(mix), differences=differences,
                        mixture_difference=abs(result['w']['mixture']-mix),
                        note='Krylov covers the energy window; an incomplete projector may differ')
                    for i, diff in enumerate(differences):
                        if diff is not None:
                            result['checks'].append(dict(name=f'projector versus Krylov[{i}]', value=diff,
                                tolerance=1e-10, passed=diff <= 1e-10, required=ref['complete']))
        else:
            del refV
    result['status'] = 'zero source' if mixzero else 'ok' if spin1 else 'source is not S=1'
    mix = result['source']['mixture']; ref = result['triplet_reference'] or {}
    result['row'] = dict(torus=t['name'], N=t['N'], E_s=Es, singlet_degeneracy=d,
        gap=ref.get('gap'), triplet_degeneracy=ref.get('degeneracy'), norm2=mix['norm2'],
        momentum=mix['momentum_sector'], R_L=result['R']['mixture'] if result['R'] else None,
        w_min=result['w']['mixture'] if result['w'] else None,
        w_krylov_difference=result['w']['krylov']['mixture_difference'] if result['w'] and result['w']['krylov'] else None,
        coverage=ref.get('coverage'), status=result['status'])
    result['row']['region'] = (
        f"wraps: {len(region['torus_bonds'])} torus / {len(region['lattice_bonds'])} lattice inner bonds, extra {region['wrap_bonds']}"
        if region['wraps'] else f"open, {len(region['lattice_bonds'])} inner bonds")
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        raise SystemExit('usage: edc/ed/triplet_source.py p,q,r,s RULE.json out=res.json [device=gpu|cpu] [singlet=FILE] [reference=ed|none|FILE] [save=DIR] [krylov=1|0] [momentum=k1,k2]')
    p, q, r, s = map(int, argv[0].split(',')); options = dict(a.split('=', 1) for a in argv[2:])
    rule = load_rule(argv[1])
    if 'momentum' in options:
        rule = with_momentum(rule, options.pop('momentum').split(','))
    out = options.pop('out', 'res.json'); options['krylov'] = options.get('krylov', '1') == '1'
    result = measure((p, q), (r, s), rule, **options)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for i, item in enumerate(result.get('source', {}).get('per_state', [])):
        R = result['R']['per_state'][i] if result['R'] else None
        w = result['w']['per_state'][i] if result['w'] else None
        print(f'source {i}: norm2={item["norm2"]:.12g} |b|/B={item["norm_over_B"]:.5g} S2={item["S2"]} zero={item["zero"]} spin1={item["spin1"]} k={item["momentum_sector"]} R={R} w={w}', flush=True)
    print(json.dumps(result.get('row', {'status': result['status']})), flush=True)
    if result.get('saved'):
        reuse = []
        for kind, option, original in (('singlet', 'singlet', options.get('singlet')),
                                        ('triplet', 'reference', options.get('reference', 'ed'))):
            path = result['saved'].get(kind, {}).get('path', original)
            if path is not None:
                reuse.append(shlex.quote(f'{option}={path}'))
        print('reuse: '+' '.join(reuse), flush=True)


if __name__ == '__main__':
    main()
