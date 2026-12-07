"""Gutzwiller projection into EDC translation-sector bases.

The torus and GF(2) construction below are ported from parton_ref/mf.py.
"""
import itertools
import functools
import numpy as np

def nbrs(st):
    s, n1, n2 = st
    if s == 0: return [(1, n1, n2), (2, n1, n2), (1, n1 - 1, n2), (2, n1, n2 - 1)]
    if s == 1: return [(0, n1, n2), (2, n1, n2), (0, n1 + 1, n2), (2, n1 + 1, n2 - 1)]
    return [(0, n1, n2), (1, n1, n2), (0, n1, n2 + 1), (1, n1 - 1, n2 + 1)]

class KTorus:
    def __init__(self, T1, T2):
        self.T = np.array([T1, T2], dtype=int); self.Nc = abs(int(round(np.linalg.det(self.T)))); self.N = 3 * self.Nc
        self.Tinv = np.linalg.inv(self.T.astype(float))
        cells = {}
        for n1 in range(-30, 31):
            for n2 in range(-30, 31):
                c, k = self.reduce((n1, n2)); cells.setdefault(c, len(cells))
        assert len(cells) == self.Nc
        self.cells = cells
        self.index = {(s,) + c: 3 * k + s for c, k in cells.items() for s in range(3)}
        bonds = {}
        for st in self.index:
            i, _ = self.site(st)
            for nb in nbrs(st):
                j, wrap = self.site(nb)
                key = (min(i, j), max(i, j))
                bonds.setdefault(key, []).append(tuple(int(w) % 2 for w in wrap))
        self.simple = all(len(set(v)) == 1 and len(v) == 2 for v in bonds.values()) and len(bonds) == 2 * self.N
        self.bonds = sorted(bonds); self.wrap = {b: bonds[b][0] for b in self.bonds}
    def reduce(self, n):
        f = np.array(n, dtype=float) @ self.Tinv; k = np.floor(f + 1e-9)
        c = np.rint((f - k) @ self.T).astype(int)
        return (int(c[0]), int(c[1])), k
    def site(self, st):
        c, k = self.reduce(st[1:]); return self.index[(st[0],) + c], k
    def faces(self):
        out = []
        for (c1, c2) in self.cells:
            A = lambda d1, d2: self.site((0, c1 + d1, c2 + d2))[0]
            B = lambda d1, d2: self.site((1, c1 + d1, c2 + d2))[0]
            C = lambda d1, d2: self.site((2, c1 + d1, c2 + d2))[0]
            out.append(([A(0, 0), B(0, 0), C(0, 0)], 0))                       # up triangle
            out.append(([A(0, 0), B(-1, 0), C(0, -1)], 0))                     # down triangle
            out.append(([C(1, 0), B(0, 1), A(0, 1), C(0, 0), B(0, 0), A(1, 0)], 1))   # hexagon ring
        return out
    def shortest_loop(self):
        """Shortest non-contractible loop length in bonds (= 2 x shortest period length in lattice units for straight lines)."""
        best = None
        for m1 in range(-6, 7):
            for m2 in range(-6, 7):
                if (m1, m2) == (0, 0): continue
                v = m1 * self.T[0] + m2 * self.T[1]
                # graph distance on the triangular Bravais lattice (hex norm), each lattice step = 2 kagome bonds
                a, b = int(v[0]), int(v[1]); d = max(abs(a), abs(b), abs(a + b))
                best = d if best is None else min(best, d)
        return 2 * best

def solve_gf2(A, b):
    A = A.copy() % 2; b = b.copy() % 2; m, n = A.shape; piv = []; r = 0
    for c in range(n):
        rows = [i for i in range(r, m) if A[i, c]]
        if not rows: continue
        A[[r, rows[0]]] = A[[rows[0], r]]; b[[r, rows[0]]] = b[[rows[0], r]]
        for i in range(m):
            if i != r and A[i, c]: A[i] ^= A[r]; b[i] ^= b[r]
        piv.append(c); r += 1
        if r == m: break
    if any(b[r:]): return None, r
    x = np.zeros(n, dtype=np.uint8)
    for i, c in enumerate(piv): x[c] = b[i]
    return x, r

def ansatz(tor):
    bidx = {b: k for k, b in enumerate(tor.bonds)}; faces = tor.faces()
    A = np.zeros((len(faces), len(tor.bonds)), dtype=np.uint8); rhs = np.zeros(len(faces), dtype=np.uint8)
    for f, (ring, phi) in enumerate(faces):
        for a in range(len(ring)):
            i, j = ring[a], ring[(a + 1) % len(ring)]
            A[f, bidx[(min(i, j), max(i, j))]] ^= 1
        rhs[f] = phi
    x, rank = solve_gf2(A, rhs)
    return x, rank, bidx


def site_map(tor, cl):
    """Sandbox index -> EDC index; verify geometry and the simple bond graph."""
    if cl.kind != 'kagome' or tor.N != cl.N or not np.array_equal(tor.T, cl.M.T):
        raise ValueError('clusters must have the same kagome periodic vectors')
    if not tor.simple:
        raise ValueError('sandbox torus has repeated or ambiguous nearest-neighbour bonds')
    offsets = ((0., 0.), (.5, 0.), (0., .5))
    result = np.empty(tor.N, dtype=int)
    for (s, x, y), i in tor.index.items():
        target = np.array((x, y), float) + offsets[s] + .5
        matches = []
        for j in range(cl.N):
            delta = np.asarray(cl.position(j), float) - target
            periods = cl.Minv @ delta
            if np.allclose(periods, np.rint(periods), atol=1e-9, rtol=0):
                matches.append(j)
        if len(matches) != 1:
            raise ValueError('site positions do not match uniquely modulo the torus')
        result[i] = matches[0]
    mapped = {tuple(sorted((int(result[a]), int(result[b])))) for a, b in tor.bonds}
    if len(set(result)) != tor.N or mapped != set(cl.bonds(1)):
        raise ValueError('nearest-neighbour bond sets do not match')
    return result


def hopping(tor, cl, sector=(0, 0), seed=None):
    """Dirac or reference random-sign hopping in EDC site order."""
    mapping = site_map(tor, cl)
    if len(sector) != 2 or any(v not in (0, 1) for v in sector):
        raise ValueError('sector must contain two binary cut signs')
    x, _, bidx = ansatz(tor)
    if seed is not None:
        x = np.random.default_rng(seed).integers(0, 2, len(tor.bonds)).astype(np.uint8)
    if x is None:
        raise ValueError('Dirac flux pattern is not realisable on this torus')
    h = np.zeros((tor.N, tor.N))
    for (a, b), i in bidx.items():
        parity = int(x[i]) + sum(m*w for m, w in zip(sector, tor.wrap[(a, b)]))
        h[mapping[a], mapping[b]] = h[mapping[b], mapping[a]] = -(-1.)**parity
    return h


def occupied_orbitals(h, n):
    """Diagonalise a user-provided Hermitian hopping matrix in EDC order."""
    h = np.asarray(h)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.allclose(h, h.conj().T, atol=1e-12, rtol=0):
        raise ValueError('hopping matrix must be Hermitian and square')
    if not 0 < n < len(h):
        raise ValueError('invalid occupied orbital count')
    e, v = np.linalg.eigh(h)
    return e, v[:, :n]


@functools.lru_cache(maxsize=256)
def _byte_tables(perm, xp):
    tables = np.zeros((8, 256), dtype=np.uint64)
    for old, new in enumerate(perm):
        tables[old // 8] |= (((np.arange(256, dtype=np.uint64) >> np.uint64(old % 8)) & 1) << np.uint64(new))
    return xp.asarray(tables)


def _permute(states, perm, xp):
    tables = _byte_tables(tuple(perm), xp)
    out = xp.zeros_like(states)
    for byte in range((len(perm) + 7) // 8):
        index = ((states >> np.uint64(8 * byte)) & np.uint64(255)).astype(xp.int64)
        out |= tables[byte, index]
    return out


def _chunk_size(eng, chunk):
    if chunk is not None:
        if chunk <= 0:
            raise ValueError('chunk must be positive')
        return chunk
    if eng.device != 'gpu':
        return 2048
    free, _ = eng.xp.cuda.runtime.memGetInfo()
    # Include both determinant matrices and workspace, plus site-index arrays.
    bytes_per_state = 64 * eng.cluster.N**2 + 256 * eng.cluster.N
    return max(1, min(1 << 20, int(free * 0.3 / bytes_per_state)))


def _stabilisers(eng, states):
    result = eng.xp.zeros(len(states), dtype=eng.xp.float64)
    for perm in eng._perms:
        result += (_permute(states, perm, eng.xp) == states)
    return result


def amplitudes(eng, states, up, down):
    """Full spin-basis amplitudes for engine-labelled bit strings (1 = up)."""
    xp = eng.xp
    N = eng.cluster.N
    up = xp.asarray(up, dtype=xp.complex128); down = xp.asarray(down, dtype=xp.complex128)
    if up.shape != (N, eng.nup) or down.shape != (N, N-eng.nup):
        raise ValueError('occupied orbital shapes do not match the particle counts')
    # Convert engine labels to the original EDC site order. One means down here.
    bits = 1 - ((states[:, None] >> xp.asarray([eng._new[i] for i in range(N)], dtype=xp.uint64)[None, :]) & np.uint64(1)).astype(xp.int8)
    order = xp.argsort(bits, axis=1, kind='stable')
    U, D = order[:, :eng.nup], order[:, eng.nup:]
    parity = (xp.sum((xp.cumsum(bits, axis=1)-bits)*(1-bits), axis=1) % 2)
    return (1-2*parity) * xp.linalg.det(up[U]) * xp.linalg.det(down[D])


def project(eng, up, down, full_norm=None, chunk=None):
    """Return (unit vector, unnormalised norm, full-state fraction or None).

    If full_norm is supplied it must be the *norm*, not its square. Use
    full_projected_norm with the k=0 sector to obtain it.
    """
    chunk = _chunk_size(eng, chunk)
    xp = eng.xp
    up = xp.asarray(up, dtype=xp.complex128); down = xp.asarray(down, dtype=xp.complex128)
    a = eng.dev if eng.device == 'gpu' else eng.arrs
    states = a['ST'][:eng.dim]
    coeff = xp.zeros(eng.dim, dtype=xp.complex128)
    G = len(eng._perms)
    for start in range(0, eng.dim, chunk):
        s = states[start:start+chunk]
        stabilisers = _stabilisers(eng, s)
        z = xp.zeros(len(s), dtype=xp.complex128)
        for perm, chi in zip(eng._perms, eng._chars_all):
            z += chi * amplitudes(eng, _permute(s, perm, xp), up, down)
        coeff[start:start+len(s)] = z / xp.sqrt(G*stabilisers)
    norm = float(xp.linalg.norm(coeff).item())
    fraction = None if full_norm is None else (norm/full_norm)**2 if full_norm else 0.0
    if norm:
        coeff /= norm
    return coeff, norm, fraction


def full_projected_norm(zero_engine, up, down, chunk=None):
    """Full norm using all orbits represented in the translation k=0 sector."""
    eng = zero_engine
    chunk = _chunk_size(eng, chunk)
    if not np.allclose(eng._chars_all, 1, atol=1e-12, rtol=0):
        raise ValueError('the k=0 engine is required to cover every orbit')
    xp = eng.xp
    up = xp.asarray(up, dtype=xp.complex128); down = xp.asarray(down, dtype=xp.complex128)
    a = eng.dev if eng.device == 'gpu' else eng.arrs
    total = xp.asarray(0., dtype=xp.float64)
    for start in range(0, eng.dim, chunk):
        s = a['ST'][start:min(start+chunk, eng.dim)]
        stabilisers = _stabilisers(eng, s)
        for perm in eng._perms:
            v = amplitudes(eng, _permute(s, perm, xp), up, down)
            total += xp.sum(xp.abs(v)**2 / stabilisers)
    return float(xp.sqrt(total).item())


def span_weights(states, eigenvectors, rtol=1e-10):
    """Weights of columns of eigenvectors in the complex span of state columns."""
    states = np.asarray(states); eigenvectors = np.asarray(eigenvectors)
    gram = states.conj().T @ states
    w, v = np.linalg.eigh((gram + gram.conj().T)/2)
    if len(w) == 0 or w[-1] <= 0:
        return np.zeros(eigenvectors.shape[1]), 0
    keep = w > rtol*w[-1]
    transform = v[:, keep] / np.sqrt(w[keep])
    overlap = transform.conj().T @ states.conj().T @ eigenvectors
    return np.sum(np.abs(overlap)**2, axis=0), int(keep.sum())

def analyse_vacua(T1, T2, device='cpu', levels=6, nulls=(), window=None):
    """window: also report the most vacuum-like singlet among the levels with E - E0 <= window (the sandbox listed only its few
    lowest S_z = 0 states: 24 sites up to 0.0724), next to the most vacuum-like singlet among all computed levels."""
    """Resolve projected vacua by translation momentum and low ED levels."""
    import time
    import edc.lattice.clusters as edc_lattices
    import edc.ed.dsf as edc_dsf
    if levels < 1:
        raise ValueError('levels must be positive')
    if device == 'gpu':
        import cupy as xp
        from cupyx.scipy.sparse.linalg import LinearOperator, eigsh
        solver_name = 'cupyx.scipy.sparse.linalg.eigsh'
    elif device == 'cpu':
        xp = np
        from scipy.sparse.linalg import LinearOperator, eigsh
        solver_name = 'scipy.sparse.linalg.eigsh'
    else:
        raise ValueError('device must be cpu or gpu')
    timings = dict(orbital_setup=0., norm_pass={}, projection_per_momentum={}, eigensolver_per_sector={}, weights=0.)
    peak = 0
    def mark():
        nonlocal peak
        if device == 'gpu':
            xp.cuda.Stream.null.synchronize()
            peak = max(peak, int(xp.get_default_memory_pool().used_bytes()))
    def host(a):
        return xp.asnumpy(a) if device == 'gpu' else np.asarray(a)
    start = time.perf_counter()
    tor = KTorus(T1, T2); cl = edc_lattices.LatticeCluster('kagome', T1, T2)
    model = cl.heisenberg(1.); n = cl.N // 2
    if 2*n != cl.N:
        raise ValueError('even number of sites required')
    models = []
    for seed in [None, *nulls]:
        vac = []
        for sector in itertools.product((0, 1), repeat=2):
            energy, occ = occupied_orbitals(hopping(tor, cl, sector, seed), n)
            gap = float(energy[n] - energy[n-1])
            vac.append(dict(sector=list(sector), mf_gap=gap, closed=gap > 1e-8, orbitals=occ, momentum=[]))
        models.append(dict(seed=seed, vacua=vac))
    timings['orbital_setup'] = time.perf_counter()-start; mark()
    momenta = cl.momenta()
    zero = next(k for k in momenta if np.allclose(np.exp(1j*np.asarray(k)), 1, atol=1e-10))
    eng = edc_dsf.TranslationSector(model, n, cl, zero, device=device, stored=False)
    for mi, m in enumerate(models):
        for vi, v in enumerate(m['vacua']):
            start = time.perf_counter()
            v['norm'] = full_projected_norm(eng, v['orbitals'], v['orbitals'])
            mark(); timings['norm_pass'][f'{mi}:{vi}'] = time.perf_counter()-start
            if not v['norm']:
                raise ValueError('a projected vacuum has zero norm')
    del eng
    # Obtain the global ground momentum, even if it has no vacuum weight.
    def solve(e, count):
        if e.dim <= count:
            raise ValueError(f'sector dimension {e.dim} must exceed requested eigenpairs {count}')
        wrapper = edc_dsf._ComplexEngine(e) if e.real else e
        def mv(x):
            x = xp.ascontiguousarray(x, dtype=xp.complex128)
            y = xp.empty_like(x); wrapper.matvec(x, y); return y
        op = LinearOperator((e.dim, e.dim), matvec=mv, dtype=xp.complex128)
        requested = min(e.dim-2, count+1)
        while True:
            w, V = eigsh(op, k=requested, which='SA', tol=1e-12)
            ix = xp.argsort(w); w, V = w[ix], V[:, ix]
            energies = host(w)
            if requested <= count or abs(energies[count]-energies[count-1]) >= 1e-8:
                end = min(count, requested)
                break
            end = count
            while end < requested and abs(energies[end]-energies[count-1]) < 1e-8:
                end += 1
            if end < requested:
                break
            if requested >= e.dim-2:
                raise RuntimeError('cannot establish complete degeneracy at eigensolver cutoff')
            requested = min(e.dim-2, max(requested+1, 2*requested))
        w, V = energies[:end], V[:, :end]
        # Complex ARPACK vectors belonging to a degenerate eigenvalue need not
        # be numerically orthogonal. Preserve their span before using overlaps.
        first = 0
        while first < end:
            last = first+1
            while last < end and abs(w[last]-w[first]) < 1e-8:
                last += 1
            if last-first > 1:
                V[:, first:last], _ = xp.linalg.qr(V[:, first:last])
            first = last
        return w, V
    ground = []
    for ki, k in enumerate(momenta):
        start = time.perf_counter()
        e = edc_dsf.TranslationSector(model, n, cl, k, device=device, stored=False)
        w, _ = solve(e, 1); ground.append(float(w[0]))
        mark(); timings['eigensolver_per_sector'][f'{ki}:ground'] = time.perf_counter()-start
        del e
    E0 = min(ground)
    # All four orbitals are projected; only closed-shell vacua enter the span.
    grams = [np.zeros((4, 4), complex) for _ in models]
    records = []
    for ki, k in enumerate(momenta):
        e = edc_dsf.TranslationSector(model, n, cl, k, device=device, stored=False)
        vectors = []; active = False
        for mi, m in enumerate(models):
            cols = []
            for vi, v in enumerate(m['vacua']):
                start = time.perf_counter()
                vec, _, frac = project(e, v['orbitals'], v['orbitals'], v['norm'])
                mark(); timings['projection_per_momentum'][f'{ki}:{mi}:{vi}'] = time.perf_counter()-start
                v['momentum'].append(dict(k=list(k), fraction=frac))
                active |= frac > 1e-10
                cols.append(vec * np.sqrt(frac))
            X = xp.stack(cols, axis=1); vectors.append(X)
            grams[mi] += host(X.conj().T @ X)
        if active or abs(ground[ki]-E0) < 1e-8:
            start = time.perf_counter(); w, V = solve(e, levels)
            mark(); timings['eigensolver_per_sector'][f'{ki}:Sz0'] = time.perf_counter()-start
            start = time.perf_counter()
            e1 = edc_dsf.TranslationSector(model, n+1, cl, k, device=device, stored=False)
            w1, _ = solve(e1, levels)
            mark(); timings['eigensolver_per_sector'][f'{ki}:Sz1'] = time.perf_counter()-start
            start = time.perf_counter()
            overlaps = [host(X.conj().T @ V) for X in vectors]
            for j, energy in enumerate(w):
                records.append(dict(E=float(energy), S=1 if np.any(np.abs(w1-energy)<1e-8) else 0,
                                    momentum=list(k), overlaps=[a[:, j] for a in overlaps]))
            mark(); timings['weights'] += time.perf_counter()-start
            del e1, V
        del e, vectors
    start = time.perf_counter()
    records.sort(key=lambda z: (z['E'], z['S']))
    groups = []
    for r in records:
        if groups and abs(r['E']-groups[-1][0]['E']) < 1e-8 and r['S'] == groups[-1][0]['S']:
            groups[-1].append(r)
        else:
            groups.append([r])
    results = []
    for mi, m in enumerate(models):
        closed = [i for i,v in enumerate(m['vacua']) if v['closed']]
        G = grams[mi][np.ix_(closed, closed)]
        if closed:
            gw, gv = np.linalg.eigh((G+G.conj().T)/2)
            keep = gw > 1e-10 * gw[-1]
            transform = gv[:, keep] / np.sqrt(gw[keep])
        level_data = []
        for group in groups:
            overlaps = np.stack([r['overlaps'][mi] for r in group], axis=1)
            weight = float(np.mean(np.sum(np.abs(transform.conj().T @ overlaps[closed])**2, axis=0))) if closed else 0.
            single = np.sum(np.abs(overlaps)**2, axis=1)
            level_data.append(dict(E_minus_E0=group[0]['E']-E0, S=group[0]['S'], deg=len(group),
                                   weight_in_span=weight, single_sector_overlap2=single.tolist()))
        singlets = [x for x in level_data if x['S'] == 0]
        best = max(singlets, key=lambda x: (x['weight_in_span'], x['E_minus_E0'])) if singlets else None
        inside = [x for x in singlets if window is None or x['E_minus_E0'] <= window + 1e-9]
        best_w = max(inside, key=lambda x: (x['weight_in_span'], x['E_minus_E0'])) if inside else None
        gs = level_data[0]
        vacua = []
        for v in m['vacua']:
            v = dict(v); del v['orbitals']
            v['momentum_fraction_sum'] = sum(x['fraction'] for x in v['momentum'])
            if abs(v['momentum_fraction_sum']-1) > 1e-10:
                raise ArithmeticError('momentum fractions do not sum to one')
            vacua.append(v)
        results.append(dict(seed=m['seed'], E0=E0, n_closed_sectors=len(closed),
                            GS_weight_in_span_of_vacua=gs['weight_in_span'],
                            best_vacuum_like_level_E_minus_E0=None if best is None else best['E_minus_E0'],
                            its_weight_in_span_of_vacua=None if best is None else best['weight_in_span'],
                            window=window, best_in_window_E_minus_E0=None if best_w is None else best_w['E_minus_E0'],
                            best_in_window_weight=None if best_w is None else best_w['weight_in_span'],
                            max_single_sector_vacuum_GS_overlap2=max((gs['single_sector_overlap2'][i] for i in closed), default=0.),
                            vacua=vacua, levels=level_data))
    mark(); timings['weights'] += time.perf_counter()-start
    return dict(T1=list(T1), T2=list(T2), N=cl.N, device=device, solver=solver_name,
                requested_levels=levels, models=results, timings_seconds=timings,
                gpu_peak_sampled_pool_used_bytes=peak if device == 'gpu' else None)


def main():
    import json
    import sys
    if len(sys.argv) < 4 or sys.argv[1] != 'vacua':
        raise SystemExit('usage: edc/ed/parton.py vacua T1x,T1y T2x,T2y [device=cpu|gpu] [levels=6] [nulls=seed,...] [window=dE] [out=file.json]')
    def vector(s):
        v = tuple(map(int, s.split(',')))
        if len(v) != 2: raise ValueError('expected two vector components')
        return v
    options = dict(arg.split('=', 1) for arg in sys.argv[4:])
    unknown = set(options) - {'device', 'levels', 'nulls', 'window', 'out'}
    if unknown: raise ValueError(f'unknown options: {sorted(unknown)}')
    result = analyse_vacua(vector(sys.argv[2]), vector(sys.argv[3]), options.get('device', 'cpu'),
                           int(options.get('levels', 6)), tuple(map(int, filter(None, options.get('nulls', '').split(',')))),
                           None if 'window' not in options else float(options['window']))
    data = json.dumps(result, indent=2, allow_nan=False)
    if 'out' in options:
        with open(options['out'], 'w') as f: f.write(data + '\n')
    else:
        print(data)


if __name__ == '__main__':
    main()
