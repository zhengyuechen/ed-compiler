#!/usr/bin/env python3
"""Scalar symmetries of saved SU(2) layer MPS, without magnetic-state MPS.

Only small HOST spin tensors carry magnetic indices. Every state/environment
index on the selected array backend counts multiplets. See su2sym/README.md.
No imports from gapcert or su2_to_u1 occur on this production path.
"""
import contextlib
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[3]                             # the checkout (explore/ next to src/)
for _p in (ROOT / 'explore/dmrg', ROOT / 'explore/kagome_gap/torus'):
    sys.path.insert(0, str(_p))
import su2_far as sf
from su2_layer import cg, unit
from torus_layers import kagome_torus


def triangle(a, b, c):
    return abs(a-b) <= c <= a+b and (a+b+c) % 2 == 0


def coordinates(lat, c, L):
    """Fold-chain layer coordinates, using exact rational layer positions."""
    order = [v for k in range(L) for v in (k, 2*L-1-k)]
    out = []
    for r, row in enumerate(lat.layers):
        z = order[r]; y = z//2; points = []
        for p in row:
            u = (Fraction(p)-Fraction(y, 2)) % c
            if z % 2:
                u = (u-Fraction(1, 4)) % c
                assert u.denominator == 1
                points.append((int(u), y, 2))
            elif u.denominator == 1:
                points.append((int(u), y, 0))
            else:
                points.append((int(u-Fraction(1, 2)) % c, y, 1))
        out.append(points)
    return out


def site_maps(lat, c, L, t):
    assert L % 2 == 0, 'half-period translation needs even L'
    cd = coordinates(lat, c, L)
    pos = {xyz: (r, a) for r, row in enumerate(cd) for a, xyz in enumerate(row)}
    targets, perms = [], []
    for r, row in enumerate(cd):
        image = []
        for x, y, sub in row:
            wraps, yp = divmod(y+L//2, L)
            image.append(pos[((x-wraps*t) % c, yp, sub)])
        dst = {rr for rr, _ in image}
        assert dst == {len(cd)-1-r}, ('T is not chain reversal', r, dst)
        targets.append(dst.pop()); perms.append([a for _, a in image])
    return targets, perms, [list(map(int, p)) for p in lat.P]


def global_permutation(lat, targets, perms):
    offsets = np.cumsum([0]+[len(row) for row in lat.layers])
    return np.array([int(offsets[targets[r]])+a for r, p in enumerate(perms) for a in p], dtype=np.int64)


def lattice_bonds(lat):
    """Aggregate undirected bonds, preserving all listed J, including repeats."""
    off = np.cumsum([0]+[len(row) for row in lat.layers]); out = defaultdict(float)
    for r, bonds in enumerate(lat.intra):
        for a, b, J in bonds:
            out[tuple(sorted((int(off[r])+a, int(off[r])+b)))] += float(J)
    for gap, lists in ((1, lat.inter), (2, lat.far)):
        for r, bonds in enumerate(lists):
            for a, b, J in bonds:
                out[tuple(sorted((int(off[r])+a, int(off[r+gap])+b)))] += float(J)
    return dict(out)


def _check(checks, name, value, tolerance=0.0):
    ok = bool(np.isfinite(value) and value <= tolerance)
    checks[name] = dict(pass_=ok, value=float(value), tolerance=float(tolerance))
    # JSON uses the conventional key, despite Python's keyword.
    checks[name]['pass'] = checks[name].pop('pass_')
    return ok


def _require(checks, name, value, tolerance=0.0):
    assert _check(checks, name, value, tolerance), (name, checks[name])


def validate_sites(lat, T, P, checks, K, need_P=True):
    """T and P must be involutions that keep H; P must keep the momentum sector (2K = 0 mod c); and on the sector PT = TP.
    As site maps PT = T1^m TP with T1 the translation by one cell along a1 (T moves layer positions by +-1, P reflects them),
    so they commute on the sector iff exp(2 pi i m K / c) = 1."""
    ids = np.arange(lat.N); c = lat.c
    for name, perm in (('T', T), ('P', P)):
        _require(checks, name+'_is_permutation', float(np.max(np.abs(np.sort(perm)-ids))))
        _require(checks, name+'_squared_identity', float(np.max(np.abs(perm[perm]-ids))))
        bonds = lattice_bonds(lat); mapped = defaultdict(float)
        for (a, b), J in bonds.items():
            mapped[tuple(sorted((int(perm[a]), int(perm[b]))))] += J
        err = max((abs(bonds.get(k, 0.0)-mapped.get(k, 0.0)) for k in bonds.keys() | mapped.keys()), default=0.0)
        _require(checks, 'H_commutes_'+name, err, 1e-12)
    G = global_permutation(lat, list(range(len(lat.layers))), lat.T); Gm = ids.copy(); m = None
    for mm in range(c):
        if np.array_equal(P[T], Gm[T[P]]):
            m = mm; break
        Gm = G[Gm]
    checks['PT_vs_TP'] = {'pass': m is not None, 'translation_cells_a1': m, 'value': float(m) if m is not None else float('nan'), 'tolerance': 0.0}
    assert m is not None, ('PT differs from TP by more than a translation along a1', checks['PT_vs_TP'])
    if need_P:                                                      # only P and PT need the sector kept (P maps K to -K)
        _require(checks, 'PT_equals_TP_on_sector', float((m*K) % c))
        _require(checks, 'P_keeps_sector', float((2*K) % c))
    else:
        checks['P_sector_checks'] = {'pass': True, 'value': 'skipped: P not measured', 'tolerance': None}


def multiplet_maps(model, targets, perms, name, checks):
    """Project a physical site permutation at two m values, never an MPS."""
    maps = []; residual = orth = m_error = 0.0
    for r, perm in enumerate(perms):
        src, dst = model.lay[r], model.lay[targets[r]]
        assert src.kd.n == dst.kd.n
        d = 1 << src.kd.n; codes = np.arange(d, dtype=np.int64); image = np.zeros(d, dtype=np.int64)
        for a, b in enumerate(perm):
            image |= ((codes >> a) & 1) << b
        Pi = sp.csr_matrix((np.ones(d), (image, codes)), shape=(d, d))
        # Ur is the real layer basis in spin-bit coordinates, not a bond expansion.
        U = dst.kd.Ur.conj().T @ (Pi @ src.kd.Ur)
        U = np.asarray(U)                                              # complex for c > 2: a shift inside a layer is a phase on momentum k
        if np.max(np.abs(np.imag(U)), initial=0.0) < 1e-14:
            U = np.real(U)
        rowmaps = {}; used = set()
        for q, ix in src.by.items():
            mats = []
            for m in sorted({q[0], -q[0]}):
                V = np.stack([src.vec[(i, m)] for i in ix], axis=1)
                W = U @ V; hits = []
                for qp, jx in dst.by.items():
                    if qp[0] != q[0]:
                        continue
                    Vp = np.stack([dst.vec[(i, m)] for i in jx], axis=1)
                    F = Vp.T @ W; err = float(np.max(np.abs(W-Vp @ F), initial=0.0))
                    if err < 1e-10:
                        hits.append((qp, F, err))
                assert len(hits) == 1, (name, r, q, m, 'label images', [h[0] for h in hits])
                mats.append(hits[0])
            qp, F, err = mats[0]
            assert all(x[0] == qp for x in mats)
            m_error = max(m_error, *(float(np.max(np.abs(x[1]-F), initial=0.0)) for x in mats))
            residual = max(residual, *(x[2] for x in mats))
            assert qp not in used and F.shape[0] == F.shape[1], (name, r, q, qp, F.shape)
            used.add(qp)
            orth = max(orth, float(np.max(np.abs(F.conj().T @ F-np.eye(F.shape[1])), initial=0.0)),
                       float(np.max(np.abs(F @ F.conj().T-np.eye(F.shape[0])), initial=0.0)))
            rowmaps[q] = (qp, F)
        assert used == set(dst.by)
        maps.append(rowmaps)
    for suffix, val in (('projection', residual), ('m_independent', m_error), ('orthogonal', orth)):
        _require(checks, name+'_maps_'+suffix, val, 1e-10)
    _require(checks, name+'_maps_unique_label', 0.0)
    _require(checks, name+'_maps_preserve_spin', 0.0)
    return maps


@lru_cache(None)
def vertex(a, s, b):
    """R[a_m,s_m,b_m] = <s m_s; b m_b | a m_a>, also at centre 0."""
    v = np.zeros((a+1, s+1, b+1))
    for im, m in enumerate(range(-s, s+1, 2)):
        for ib, mb in enumerate(range(-b, b+1, 2)):
            ma = m+mb
            if abs(ma) <= a:
                v[(ma+a)//2, im, ib] = cg(s, m, b, mb, a, ma)
    return v


@lru_cache(None)
def canonical(reverse, b, c, S, rank):
    """Orthonormal spin tensors [channel,b_m,c_m,g_m,h_m].

    Reversal: C_x = sum_mx <b mb;c mc|x mx><x mx;rank h|S mg>
                    /sqrt(2S+1). For rank=0, x=S.
    Identity: C = <b mb;rank h|c mc>/sqrt(2c+1), no open ghost.
    All arguments denoting spins are doubled; rank is 0 or 1.
    """
    R = 2*rank
    if reverse:
        xs = tuple(x for x in range(abs(b-c), b+c+1, 2) if triangle(x, R, S))
        V = np.zeros((len(xs), b+1, c+1, S+1, R+1))
        for z, x in enumerate(xs):
            for ib, mb in enumerate(range(-b, b+1, 2)):
                for ic, mc in enumerate(range(-c, c+1, 2)):
                    mx = mb+mc
                    for ih, h in enumerate(range(-R, R+1, 2)):
                        mg = mx+h
                        if abs(mg) <= S:
                            V[z, ib, ic, (mg+S)//2, ih] = cg(b, mb, c, mc, x, mx)*cg(x, mx, R, h, S, mg)/math.sqrt(S+1)
    else:
        xs = (0,) if triangle(b, R, c) else ()
        V = np.zeros((len(xs), b+1, c+1, 1, R+1))
        if xs:
            for ib, mb in enumerate(range(-b, b+1, 2)):
                for ic, mc in enumerate(range(-c, c+1, 2)):
                    for ih, h in enumerate(range(-R, R+1, 2)):
                        V[0, ib, ic, 0, ih] = cg(b, mb, R, h, c, mc)/math.sqrt(c+1)
    return xs, V


COEFFICIENT_STATS = dict(seconds=0.0, calls=0, max_residual=0.0)


@lru_cache(None)
def boundary(reverse, S, start):
    """Project explicit boundary Kronecker deltas onto CG canonical tensors.

    Includes the closing ghost trace. No analytical spin dimension factor is
    inserted into the zipper without this CG/Gram/residual verification.
    """
    ts = time.perf_counter()
    b, c = (0, S) if reverse and start else (S, 0) if reverse else (0, 0) if start else (S, S)
    xs, V = canonical(reverse, b, c, S, 0)
    raw = np.zeros(V.shape[1:])
    if reverse:
        for m in range(S+1):
            if start:
                raw[0, m, m, 0] = 1.0
            else:
                raw[m, 0, m, 0] = 1.0
    elif start:
        raw[0, 0, 0, 0] = 1.0
    else:
        for m in range(S+1):
            raw[m, m, 0, 0] = 1.0
    mat = V.reshape(len(xs), -1)
    coeff = np.linalg.solve(mat @ mat.T, mat @ raw.ravel())
    residual = float(np.max(np.abs(raw.ravel()-coeff @ mat), initial=0.0))
    COEFFICIENT_STATS['max_residual'] = max(COEFFICIENT_STATS['max_residual'], residual)
    COEFFICIENT_STATS['seconds'] += time.perf_counter()-ts
    COEFFICIENT_STATS['calls'] += 1
    assert residual < 1e-10, ('boundary CG projection residual', reverse, S, start, residual)
    return tuple(zip(xs, map(float, coeff)))


@lru_cache(None)
def coefficients(reverse, a, d, b, c, sb, sk, S, kind):
    """Explicit CG contraction + Gram projection. No 6j and no state m legs.

    kind scalar/open/pass/close has ranks 00/01/11/10. 'close' includes
    sum_h (-1)^h U_{-h}; hence backward transfer is its exact adjoint.
    """
    start = time.perf_counter()
    ri, ro = {'scalar': (0, 0), 'open': (0, 1), 'pass': (1, 1), 'close': (1, 0)}[kind]
    xi, A = canonical(reverse, a, d, S, ri)
    xo, B = canonical(reverse, b, c, S, ro)
    out = np.zeros((len(xo), len(xi)))
    if not xi:
        return xi, xo, out
    bra = vertex(a, sb, b)
    ket = vertex(c, sk, d) if reverse else vertex(d, sk, c)
    # Reorder ket to (old, physical, new), same as the multiplicity tensor.
    if reverse:
        ket = ket.transpose(2, 1, 0)
    V = B.reshape(len(xo), -1) if xo else np.empty((0, (b+1)*(c+1)*(S+1 if reverse else 1)*(2*ro+1)))
    gram = V @ V.T
    U = unit(sb, sk) if kind in ('open', 'close') else None
    for i in range(len(xi)):
        if kind in ('scalar', 'pass'):
            assert sb == sk
            raw = np.einsum('adgh,asb,dsc->bcgh', A[i], bra, ket, optimize=True)
        elif kind == 'open':
            raw = np.stack([np.einsum('adg,asb,dtc,st->bcg', A[i, ..., 0], bra, ket, u, optimize=True) for u in U], axis=-1)
        else:
            raw = sum((-1.0)**h*np.einsum('adg,asb,dtc,st->bcg', A[i, ..., h+1], bra, ket, U[1-h], optimize=True) for h in (-1, 0, 1))[..., None]
        rhs = V @ raw.ravel()
        sol = np.linalg.solve(gram, rhs) if xo else np.empty(0)
        residual = float(np.max(np.abs(raw.ravel()-sol @ V), initial=0.0))
        COEFFICIENT_STATS['max_residual'] = max(COEFFICIENT_STATS['max_residual'], residual)
        assert residual < 1e-10, ('CG projection residual', reverse, a, d, b, c, sb, sk, S, kind, residual)
        out[:, i] = sol
    COEFFICIENT_STATS['seconds'] += time.perf_counter()-start
    COEFFICIENT_STATS['calls'] += 1
    return xi, xo, out


class Backend:
    def __init__(self, device):
        if device == 'gpu':
            import cupy as cp
            self.xp = cp; self.pool = cp.get_default_memory_pool()
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            self.name = props['name'].decode() if isinstance(props['name'], bytes) else props['name']
        elif device == 'cpu':
            self.xp = np; self.pool = None; self.name = 'numpy CPU'
        else:
            raise ValueError('device must be cpu or gpu')
        self.peak_used = self.peak_reserved = 0; self.phase_peaks = {}; self.phase = 'upload'

    def sample(self):
        if self.pool:
            used, reserved = self.pool.used_bytes(), self.pool.total_bytes()
            self.peak_used = max(self.peak_used, used); self.peak_reserved = max(self.peak_reserved, reserved)
            rec = self.phase_peaks.setdefault(self.phase, dict(used_bytes=0, reserved_bytes=0))
            rec['used_bytes'] = max(rec['used_bytes'], used); rec['reserved_bytes'] = max(rec['reserved_bytes'], reserved)

    def allocator(self, size):
        mem = self.pool.malloc(size); self.sample(); return mem

    def context(self):
        return self.xp.cuda.using_allocator(self.allocator) if self.pool else contextlib.nullcontext()

    def sync(self):
        if self.pool:
            self.xp.cuda.get_current_stream().synchronize()
        self.sample()

    def begin(self, phase):
        self.sync()
        if self.pool:
            self.pool.free_all_blocks()
        self.phase = phase; self.sample()

    def array(self, a):
        v = self.xp.asarray(a, dtype=self.xp.complex128 if np.iscomplexobj(a) else self.xp.float64); self.sample(); return v

    def number(self, a):
        return complex(a.item())


def _by_boundary(blocks, reverse, backward):
    out = defaultdict(list)
    for (la, q, lb), X in blocks.items():
        old, new = (lb, la) if reverse else (la, lb)
        A = X.transpose(2, 1, 0) if reverse else X
        edge = new if backward else old
        out[edge].append((old, q, new, A.transpose(2, 1, 0) if backward else A))
    return out


class Pair:
    """Reduced zipper. G is the adjoint sweep in the SAME orthonormal basis."""
    def __init__(self, S, tensors, maps, reverse, backend, profile=False, profile_sync=False, cache=False, deferred_reads=True):
        self.S = S['S2']; self.state_K = S['K']; self.T = tensors; self.maps = maps
        self.reverse = reverse; self.be = backend; self.xp = backend.xp; self.n = len(tensors)
        self.indices = {}; self.bra_physical = {}
        for r in range(self.n):
            s = self.n-1-r if reverse else r
            for back in (False, True):
                self.indices[r, back] = (_by_boundary(tensors[r], False, back), _by_boundary(tensors[s], reverse, back))
                indexed = defaultdict(list)
                for edge, entries in self.indices[r, back][0].items():
                    for entry in entries:
                        indexed[edge, entry[1]].append(entry)
                self.bra_physical[r, back] = indexed
        self.device_maps = [{q: (qp, backend.array(F)) for q, (qp, F) in m.items()} for m in maps]
        self.steps = defaultdict(int)
        self.profile_enabled = profile; self.profile_sync = profile_sync
        self.cache = cache; self.deferred_reads = deferred_reads
        self.profile = {}; self.cache_profile = []

    def read_scalars(self, scalars):
        if not self.deferred_reads:
            return scalars
        if not scalars:
            return []
        packed = self.xp.stack(scalars)
        if self.be.pool:
            packed = self.xp.asnumpy(packed)
        return [complex(x) for x in packed]

    def dot(self, E, G):
        total = self.xp.zeros((), dtype=self.xp.complex128)
        for key, X in E.items():
            if key in G:
                total += self.xp.sum(X*G[key])
        return total if self.deferred_reads else self.be.number(total)

    def step(self, env, r, kind='scalar', op=None, backward=False):
        """Two block GEMMs per multiplicity pairing; scale shared across channels.

        op is a reduced scalar/vector operator on the BRA layer, before F.
        Backward uses the transpose of this same local linear map, including
        the spherical metric of 'close'; it is not a second CG convention.
        """
        label = kind+('_backward' if backward else '_forward')
        if self.profile_enabled:
            if self.profile_sync:
                self.be.sync()
            started = time.perf_counter()
            stats = self.profile.setdefault(label, dict(calls=0, gemms=0, flops=0,
                out_accumulations=0, wall_seconds=0.0, mnk_decades={}, shapes={}, repeated_shapes_per_step={}))
            scoped_shapes = {}; scope = None
            stats['calls'] += 1
            def mm(a, b):
                m, k = a.shape; n = b.shape[1]
                size = m*n*k
                stats['gemms'] += 1
                stats['flops'] += 2*size*(4 if a.dtype.kind == 'c' or b.dtype.kind == 'c' else 1)
                decade = str(len(str(size))-1) if size else 'zero'
                hist = stats['mnk_decades']; hist[decade] = hist.get(decade, 0)+1
                shape = f'{m}x{n}x{k}'
                shapes = stats['shapes']; shapes[shape] = shapes.get(shape, 0)+1
                scoped_key = (scope, shape)
                scoped_shapes[scoped_key] = scoped_shapes.get(scoped_key, 0)+1
                return a @ b
        else:
            def mm(a, b):
                return a @ b
        out = {}; _, ke = self.indices[r, backward]
        br = self.bra_physical[r, backward]
        s = self.n-1-r if self.reverse else r; maps = self.device_maps[s]
        red = None
        if op is not None:
            red = defaultdict(list)
            for (qb, qt), M in op.items():
                red[qt].append((qb, self.be.array(M)))
        by_pair = defaultdict(dict)
        for (left, right, channel), E in env.items():
            by_pair[left, right][channel] = E
        # Transform each ket block only once per local insertion, not per E block.
        transformed = {}
        for (edge_b, edge_k), channels in by_pair.items():
            for ak, qk, ck, B in ke.get(edge_k, ()):
                if self.profile_enabled:
                    scope = (edge_b, edge_k, None)
                qt, F = maps[qk]
                choices = [(qt, F)] if red is None else [(qb, mm(M, F)) for qb, M in red.get(qt, ())]
                for qb, M in choices:
                    for a, qs, b, A in br.get((edge_b, qb), ()):
                        xi, xo, C = coefficients(self.reverse, a[0], ak[0], b[0], ck[0], qs[0], qk[0], self.S, kind)
                        incoming, outgoing = (xo, xi) if backward else (xi, xo)
                        scales = C.T if backward else C
                        if not incoming or not outgoing or not np.any(scales):
                            continue
                        cache_key = (ak, qk, ck, qb)
                        if cache_key not in transformed:
                            z = mm(M, B.transpose(1, 0, 2).reshape(B.shape[1], -1))
                            transformed[cache_key] = z.reshape(M.shape[0], B.shape[0], B.shape[2]).transpose(1, 0, 2)
                            self.be.sample()
                        Bt = transformed[cache_key]
                        for i, x in enumerate(incoming):
                            if x not in channels or not np.any(scales[:, i]):
                                continue
                            E = channels[x]
                            if self.profile_enabled:
                                scope = (edge_b, edge_k, x)
                            z = mm(E, Bt.reshape(Bt.shape[0], -1))
                            self.be.sample()
                            z = z.reshape(A.shape[0]*A.shape[1], Bt.shape[2])
                            product = mm(A.reshape(-1, A.shape[2]).T, z)
                            self.be.sample()
                            for j, y in enumerate(outgoing):
                                scale = float(scales[j, i])
                                if scale == 0.0:
                                    continue
                                key = (a, ak, y) if backward else (b, ck, y)
                                if self.profile_enabled:
                                    stats['out_accumulations'] += 1
                                if key not in out:
                                    out[key] = scale*product
                                else:
                                    out[key] += scale*product
                                self.be.sample()
        self.steps[label] += 1
        if self.profile_enabled:
            for count in scoped_shapes.values():
                multiplicity = str(count)
                hist = stats['repeated_shapes_per_step']
                hist[multiplicity] = hist.get(multiplicity, 0)+1
            if self.profile_sync:
                self.be.sync()
            stats['wall_seconds'] += time.perf_counter()-started
        return out

    def build(self):
        zero = (0, 0); ghost = (self.S, self.state_K)
        if self.reverse:
            first, last = (zero, ghost), (ghost, zero)
        else:
            first, last = (zero, zero), (ghost, ghost)
        self.E = [{(*first, x): self.be.array([[v]]) for x, v in boundary(self.reverse, self.S, True)}]
        for r in range(self.n):
            self.E.append(self.step(self.E[-1], r))
        self.G = [None]*(self.n+1)
        self.G[-1] = {(*last, x): self.be.array([[v]]) for x, v in boundary(self.reverse, self.S, False)}
        for r in range(self.n-1, -1, -1):
            self.G[r] = self.step(self.G[r+1], r, backward=True)
        self.cuts = self.read_scalars([self.dot(E, G) for E, G in zip(self.E, self.G)])
        return self.cuts[-1]

    def hamiltonian(self, model, cut_check='full'):
        """Evaluate terms in original order; cache only identical local maps."""
        full = cut_check == 'full'
        # Keep references to operators and environments in cache entries so ids cannot be reused.
        tails = {}; forward = {}; entries = []; groups = defaultdict(list)
        before = dict(peak_used_bytes=self.be.peak_used, peak_reserved_bytes=self.be.peak_reserved)
        tail_hits = forward_hits = 0
        for r, H in enumerate(model.Hs):
            O = {(q, q): M for q, M in H.items()}
            val = self.dot(self.step(self.E[r], r, op=O), self.G[r+1])
            alt = self.dot(self.E[r], self.step(self.G[r+1], r, op=O, backward=True)) if full else None
            entries.append((None, val, alt))
        for r, terms in enumerate(model.terms):
            for (cf, dk, X, Y), (kind, l, tt) in zip(terms, model.meta[r]):
                if kind == 'arr':
                    continue
                end = r+1
                if kind == 'dep':
                    end = r+2
                    iy = model.where[r+1][('arr', l, tt)]
                    Y = model.terms[r+1][iy][3]
                assert X and Y, ('missing Hamiltonian endpoint', r, end, kind, tt)
                groups[r, id(X)].append((end, cf, X, Y))
        for (r, _), terms in groups.items():
            opened = self.step(self.E[r], r, 'open', terms[0][2])
            carried = {r+1: opened}
            # No carried environment is shared across openings, so release these per group.
            forward.clear()
            for end, cf, X, Y in terms:
                if end not in carried:
                    assert end == r+2
                    carried[end] = self.step(opened, r+1, 'pass')
                key = (end, id(carried[end]), id(Y))
                if self.cache and key in forward:
                    close = forward[key][2]; forward_hits += 1
                else:
                    close = self.step(carried[end], end, 'close', Y)
                    if self.cache:
                        forward[key] = (carried[end], Y, close)
                val = self.dot(close, self.G[end+1])
                alt = None
                if full:
                    key = (end, id(Y), end == r+2)
                    if self.cache and key in tails:
                        tail = tails[key][1]; tail_hits += 1
                    else:
                        tail = self.step(self.G[end+1], end, 'close', Y, backward=True)
                        if end == r+2:
                            tail = self.step(tail, r+1, 'pass', backward=True)
                        if self.cache:
                            tails[key] = (Y, tail)
                    alt = self.dot(opened, tail)
                entries.append((cf, val, alt))
        self.be.sample()
        if self.profile_enabled:
            self.cache_profile.append(dict(before=before,
                after=dict(peak_used_bytes=self.be.peak_used, peak_reserved_bytes=self.be.peak_reserved),
                tail_entries=len(tails), forward_entries_last_group=len(forward),
                retained_tail_array_bytes=sum(a.nbytes for _, env in tails.values() for a in env.values()),
                tail_hits=tail_hits, forward_hits=forward_hits))
        flat = [x for _, v, a in entries for x in ((v, a) if full else (v,))]
        numbers = iter(self.read_scalars(flat))
        values = []; alternate = []; absdiff = []
        for cf, _, _ in entries:
            val = next(numbers)
            if full:
                alt = next(numbers)
                alternate.append(alt if cf is None else cf*alt)
                absdiff.append(abs(val-alt) if cf is None else abs(cf)*abs(val-alt))
            values.append(val if cf is None else cf*val)
        csum = lambda v: complex(math.fsum(x.real for x in v), math.fsum(x.imag for x in v))
        return dict(value=csum(values), alternate=csum(alternate) if full else None,
                    sum_absolute_differences=math.fsum(absdiff) if full else None,
                    terms=len(values), opening_groups=len(groups))


def q2_classes(c, L, t, K):
    q1 = Fraction(K, c); out = {'plus': [], 'minus': []}
    for m in range(L):
        q2 = (Fraction(m, L)-Fraction(t, L)*q1) % 1
        phase = (q2*L/2) % 1
        assert phase in (0, Fraction(1, 2)), ('T not an involution at q2', q2)
        out['plus' if phase == 0 else 'minus'].append(str(q2))
    return out


def git_commit():
    try:
        return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def measure(S, ops=('T', 'P'), energy=True, device='cpu', log=print,
            profile=False, profile_sync=False, cache=False, deferred_reads=True, cut_check='full', batched=False):
    """Measure a saved centre-at-zero singlet-with-ghost MPS, float64 / complex128 (layer maps are complex phases for c > 2).

    If both T and P are requested, PT is included. Energy computes H and HT
    (HT when T is requested). Failed consistency checks are returned and logged;
    incompatible geometry or a CG residual failure raises immediately.
    """
    if cut_check not in ('full', 'value'):
        raise ValueError("cut_check must be 'full' or 'value'")
    if batched:
        raise NotImplementedError('batching requires GEMM shape evidence from a cluster profile')
    if profile_sync and not profile:
        raise ValueError('profile_sync requires profile=True')
    started = time.perf_counter(); checks = {}; timings = {}; ops = tuple(ops)
    if log:
        log(f'SU2 symmetry measurement: S2={S["S2"]} K={S["K"]} D={S["D"]} device={device}; building model/maps')
    if not set(ops) <= {'T', 'P', 'PT'}:
        raise ValueError('ops must be drawn from T,P,PT')
    want_T = 'T' in ops or 'PT' in ops
    want_P = 'P' in ops or 'PT' in ops
    c, L, t = (int(S[x]) for x in ('c', 'L', 't'))
    lat = kagome_torus(c, L, t, ed=sf.ed); model = sf.SU2ModelFar(lat)
    n = len(S['T']); assert n == model.n
    assert S['Dims'][0] == {(0, 0): 1}, 'left boundary must be the singlet'
    assert {q: d for q, d in S['Dims'][-1].items() if d} == {(S['S2'], S['K']): 1}
    for r, blocks in enumerate(S['T']):
        for (a, q, b), X in blocks.items():
            assert X.shape == (S['Dims'][r][a], len(model.lay[r].by[q]), S['Dims'][r+1][b])
            assert np.isrealobj(X) and np.all(np.isfinite(X))
            assert triangle(q[0], b[0], a[0])
    targets, tp, pp = site_maps(lat, c, L, t)
    Tperm = global_permutation(lat, targets, tp)
    Pperm = global_permutation(lat, list(range(n)), pp)
    validate_sites(lat, Tperm, Pperm, checks, int(S['K']), need_P=want_P)
    ident = [{q: (q, np.eye(len(ix))) for q, ix in lay.by.items()} for lay in model.lay]
    tm = multiplet_maps(model, targets, tp, 'T', checks) if want_T else None
    pm = multiplet_maps(model, list(range(n)), pp, 'P', checks) if want_P else None
    pt = None
    if want_T and want_P:
        pt = []
        for s in range(n):
            row = {}
            for q, (qt, F) in tm[s].items():
                qp, G = pm[targets[s]][qt]; row[q] = (qp, G @ F)
            pt.append(row)
    timings['maps_and_model'] = time.perf_counter()-started
    if log:
        log(f'model/maps completed in {timings["maps_and_model"]:.3f} s')
    be = Backend(device); rec = dict(S2=int(S['S2']), K=int(S['K']), D=int(S['D']), E_saved=float(S['E']),
                                    expect={}, H_zipper=None, HT=None, checks=checks, timings=timings,
                                    device=device, device_name=be.name, git_commit=git_commit())
    before_cg = COEFFICIENT_STATS['seconds']; precision = {}; hrec = {}; steps = {}; profiles = {}
    with be.context():
        ts = time.perf_counter()
        tensors = [{key: be.array(X) for key, X in row.items()} for row in S['T']]
        be.sync(); timings['upload'] = time.perf_counter()-ts
        specs = [('1', ident, False)]
        if want_T:
            specs.append(('T', tm, True))
        if want_P:
            specs.append(('P', pm, False))
        if pt is not None:
            specs.append(('PT', pt, True))
        for name, maps, reverse in specs:
            be.begin(name+'_environments'); ts = time.perf_counter()
            pair = Pair(S, tensors, maps, reverse, be, profile, profile_sync, cache, deferred_reads)
            raw = pair.build(); be.sync(); timings[name+'_environments'] = time.perf_counter()-ts
            if log:
                log(f'{name} environments completed in {timings[name+"_environments"]:.3f} s; pool in-use peak {be.peak_used} bytes')
            if name == '1':
                assert raw.real > 0 and math.isfinite(raw.real), ('invalid norm', raw)
                norm = raw.real; rec['norm'] = norm; rec['norm_imag'] = raw.imag
                _check(checks, '1_imaginary_part', abs(raw.imag)/norm, 1e-12)
            else:
                rec['expect'][name] = raw.real/norm; rec.setdefault('expect_imag', {})[name] = raw.imag/norm
                _check(checks, name+'_imaginary_part', abs(raw.imag)/norm, 1e-10)
            spread = max(abs(v-raw) for v in pair.cuts)/norm
            precision[name] = dict(cut_values=[v.real/norm for v in pair.cuts], spread=spread)
            _check(checks, name+'_cut_consistency', spread, 1e-10)
            if energy and name in ('1', 'T'):
                be.begin(name+'_H_terms'); ts = time.perf_counter()
                hr = pair.hamiltonian(model, cut_check); be.sync(); timings[name+'_H_terms'] = time.perf_counter()-ts
                hrec[name] = hr; val = hr['value'].real/norm
                rec['H_zipper' if name == '1' else 'HT'] = val; rec[('H_zipper' if name == '1' else 'HT')+'_imag'] = hr['value'].imag/norm
                _check(checks, ('H' if name == '1' else 'HT')+'_imaginary_part', abs(hr['value'].imag)/norm, 1e-9)
                if name == '1':
                    ok = _check(checks, 'H_zipper_matches_saved', abs(val-rec['E_saved']), 1e-9)
                    if log:
                        log(f'{"PASS" if ok else "FAIL"} H_zipper_matches_saved before reversal: {checks["H_zipper_matches_saved"]}')
                if log:
                    log(f'{name} H terms completed in {timings[name+"_H_terms"]:.3f} s')
                if cut_check == 'full':
                    delta = (hr['sum_absolute_differences']/norm + abs(val)*precision['1']['spread'])
                    precision['H' if name == '1' else 'HT'] = dict(
                        delta=delta, alternate=hr['alternate'].real/norm,
                        method='sum of absolute per-term differences between meeting after Y and after X, plus norm cut spread; numerical estimate, not a rigorous bound',
                        terms=hr['terms'], opening_groups=hr['opening_groups'])
                else:
                    precision['H' if name == '1' else 'HT'] = dict(
                        delta=None, alternate=None, cut_check='not run',
                        terms=hr['terms'], opening_groups=hr['opening_groups'])
            steps[name] = dict(pair.steps)
            if profile:
                for stats in pair.profile.values():
                    seconds = stats['wall_seconds']
                    stats['flops_per_second'] = stats['flops']/seconds if seconds else None
                profiles[name] = dict(steps=pair.profile, hamiltonian_cache=pair.cache_profile)
            del pair
            be.begin(name+'_done')
    rec['precision'] = precision
    rec['precision']['delta_T'] = precision.get('T', {}).get('spread')
    rec['precision']['delta_P'] = precision.get('P', {}).get('spread')
    rec['precision']['delta_HT'] = precision.get('HT', {}).get('delta')
    rec['class_q2'] = q2_classes(c, L, t, S['K']) if want_T else None
    if want_T and (c, L, t, S['K']) == (4, 4, 0, 2):
        rec['class_labels'] = {'plus': 'M', 'minus': 'Lambda'}
    rec['class_weights'] = {}
    if 'T' in rec['expect']:
        Tval = rec['expect']['T']
        delta = precision['T']['spread']+abs(Tval)*precision['1']['spread']
        threshold = max(1e-12, 100*delta)
        for sign, name in ((1, 'plus'), (-1, 'minus')):
            w = (1+sign*Tval)/2; rec['w_'+name] = w; rec['E_'+name] = None
            rec['precision']['class_'+name] = dict(weight=w, delta=delta, threshold=threshold)
            if energy and cut_check == 'value':
                rec['precision']['class_'+name]['status'] = 'not run: H/HT cut check unavailable'
                rec['precision']['class_'+name]['threshold'] = None
            if energy and cut_check == 'full':
                # Also require the numerator to be resolvable on its own scale.
                dH = precision['H']['delta']; dHT = precision['HT']['delta']
                bound = max(threshold, 100*(dH+dHT)/max(1.0, abs(rec['H_zipper'])))
                rec['precision']['class_'+name]['threshold'] = bound
                if w > bound:
                    rec['E_'+name] = (rec['H_zipper']+sign*rec['HT'])/(2*w)
                    rec['precision']['class_'+name]['status'] = 'resolved'
                else:
                    rec['precision']['class_'+name]['status'] = 'energy not resolvable'
        _check(checks, 'weights_sum_one', abs(rec['w_plus']+rec['w_minus']-1), 1e-12)
        _check(checks, 'T_weights_nonnegative', max(0.0, -rec['w_plus'], -rec['w_minus']), max(1e-12, delta))
        if energy and rec['E_plus'] is not None and rec['E_minus'] is not None:
            err = abs(rec['w_plus']*rec['E_plus']+rec['w_minus']*rec['E_minus']-rec['H_zipper'])
            _check(checks, 'energy_reconstruction', err, 1e-10)
        elif energy:
            checks['energy_reconstruction'] = dict(pass_=None, status='not run: H/HT cut check unavailable' if cut_check == 'value' else 'energy not resolvable')
            checks['energy_reconstruction']['pass'] = checks['energy_reconstruction'].pop('pass_')
    if pt is not None:
        ex = rec['expect']
        for a in (1, -1):
            for b in (1, -1):
                key = f'T{"+" if a > 0 else "-"}P{"+" if b > 0 else "-"}'
                rec['class_weights'][key] = (1+a*ex['T']+b*ex['P']+a*b*ex['PT'])/4
        _check(checks, 'four_weights_sum_one', abs(math.fsum(rec['class_weights'].values())-1), 1e-12)
        _check(checks, 'four_weights_nonnegative', max(0.0, -min(rec['class_weights'].values())),
               max(1e-12, sum(precision[k]['spread'] for k in ('T', 'P', 'PT'))))
    _check(checks, 'CG_projection_residual', COEFFICIENT_STATS['max_residual'], 1e-10)
    timings['coefficients_included_in_environment_and_H_times'] = COEFFICIENT_STATS['seconds']-before_cg
    timings['total'] = time.perf_counter()-started
    if profile:
        rec['profile'] = dict(sync=profile_sync, timing='synchronized step wall time' if profile_sync else 'host enqueue wall time', pairs=profiles)
    rec['zipper_steps'] = steps
    rec['memory'] = dict(peak_device_in_use_bytes=be.peak_used, peak_pool_reserved_bytes=be.peak_reserved,
                         phases=be.phase_peaks, tracking='allocator hook on every pool allocation, plus block-operation samples')
    rec['all_checks_pass'] = (False if any(v['pass'] is False for v in checks.values()) else
                              None if cut_check == 'value' and energy else True)
    if log:
        for key, v in checks.items():
            log(f'{"PASS" if v["pass"] else "SKIP" if v["pass"] is None else "FAIL"} {key}: {v}')
    return rec


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    kw = dict(a.split('=', 1) for a in args if '=' in a)
    files = [a for a in args if '=' not in a]
    if not files or 'out' not in kw:
        raise SystemExit('usage: edc/dmrg/su2_sym.py STATE.pkl [...] out=res.json [device=gpu] [energy=1] [ops=T,P]')
    unknown = set(kw)-{'out', 'device', 'energy', 'ops', 'profile', 'profile_sync', 'cache', 'deferred_reads', 'cut_check', 'batched'}
    if unknown:
        raise SystemExit(f'unknown options: {unknown}')
    result = []; failed = False
    for path in files:
        with open(path, 'rb') as f:
            state = pickle.load(f)
        rec = measure(state, tuple(kw.get('ops', 'T,P').split(',')), kw.get('energy', '1') == '1', kw.get('device', 'cpu'), log=lambda msg: print(msg, flush=True), profile=kw.get('profile', '0') == '1', profile_sync=kw.get('profile_sync', '0') == '1', cache=kw.get('cache', '0') == '1', deferred_reads=kw.get('deferred_reads', '1') == '1', cut_check=kw.get('cut_check', 'full'), batched=kw.get('batched', '0') == '1')
        rec['file'] = str(path); result.append(rec); failed |= rec['all_checks_pass'] is False
        print(f'{path}: S={rec["S2"]/2:g} K={rec["K"]} D={rec["D"]} norm={rec["norm"]:.12g} '
              f'expect={rec["expect"]} H={rec["H_zipper"]} HT={rec["HT"]} '
              f'E+={rec.get("E_plus")} E-={rec.get("E_minus")} checks={rec["all_checks_pass"]}', flush=True)
        print('FULL_PRECISION '+repr(rec), flush=True)
        with open(kw['out'], 'w') as f:
            json.dump(result, f, indent=2, allow_nan=False)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
