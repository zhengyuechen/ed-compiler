#!/usr/bin/env python3
"""Long-range zz couplings without exchange (e.g. dipolar terms) on the triangular lattice: nearest-neighbour XXZ plus
zz couplings on every further distance shell of the torus (shell sh >= 2: V = 0.1 / sh^1.5, so the couplings have every
symmetry of the cluster).  Checks
- the six-table form of the zz energy of a pair of parts (layout engine, GPU) against the direct sum, random couplings;
- 12 sites: all levels of every symmetry block, with multiplicities, against all levels of the S_z sector from a dense
  Hamiltonian built from the bond list alone: layout engine (CPU: zz couplings in the bond loop) and SubEngine (zz-only
  bonds without off-diagonal code); on a GPU also the layout engine with the tables, in the four (expand, fold) modes and
  in real form;
- on a GPU, 18 sites: layout-engine products with the tables against the CPU bond loop."""
import itertools, math, sys
import numpy as np
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as gl, edc.ed.sub as edc_sub


def model_of(cl, alpha=0.6, D=0.1):
    m = edc.SpinHalfModel(cl.N)
    for b0, b1 in cl.bonds(1):
        m.zz(b0, b1, 1.0); m.exchange(b0, b1, alpha)
    sh = 2
    while True:
        b = cl.bonds(sh)
        if not b or sh > 60:
            break
        for b0, b1 in b:
            m.zz(b0, b1, D/sh**1.5)
        sh += 1
    return m


def dense_sector(m, N, nup):
    states = [sum(1 << k for k in c) for c in itertools.combinations(range(N), nup)]
    idx = {s: n for n, s in enumerate(states)}; H = np.zeros((len(states),)*2)
    for n, s in enumerate(states):
        for (i, j), (jxy, jz) in m.bonds.items():
            bi, bj = (s >> i) & 1, (s >> j) & 1
            H[n, n] += jz*(0.25 if bi == bj else -0.25)
            if bi != bj and jxy:
                H[idx[s ^ (1 << i) ^ (1 << j)], n] += 0.5*jxy
    return np.linalg.eigvalsh(H)


def block_levels(e, xp):
    n = e.dim; dt = np.float64 if e.real else np.complex128
    if getattr(e, 'antiunitary', False):
        # real form: the product is real-linear; its matrix on the real coordinates (real parts of all rows, imaginary
        # parts of the rows that are not self-conjugate) has the levels of the block
        sc = np.zeros(n, bool); r = e.selfconjugate_rows(); sc[r.get() if xp is not np else r] = True; free = np.flatnonzero(~sc)
        cols = [(j, 1.0) for j in range(n)] + [(int(j), 1j) for j in free]; H = np.zeros((len(cols), len(cols)))
        x = xp.zeros(n, e.dtype); y = xp.zeros(n, e.dtype)
        for c, (j, v) in enumerate(cols):
            x[:] = 0; x[j] = v; y[:] = 0; e.matvec(x, y, accumulate=True); yv = y.get() if xp is not np else y
            H[:, c] = np.concatenate([yv.real, yv.imag[free]])
        assert H.shape[0] == e.levels
        return np.linalg.eigvalsh(0.5*(H + H.T))
    H = np.empty((n, n), dt); x = xp.zeros(n, dt); y = xp.zeros(n, dt)
    for j in range(n):
        x[j] = 1.0; y[:] = 0.0; e.matvec(x, y, accumulate=True); H[:, j] = y.get() if xp is not np else y; x[j] = 0.0
    return np.linalg.eigvalsh(0.5*(H + H.conj().T))


def union_levels(cl, m, nup, make, xp):
    out = []
    for (k, ir, fl, pops, mult) in hs.sectors(cl, nup, cl.N - nup):
        e = make(k, ir, fl, pops)
        out += list(np.repeat(block_levels(e, xp), mult))
    return np.sort(np.array(out))


# 1. six tables against the direct sum
rng = np.random.default_rng(3)
for w in (5, 6, 12, 13):
    eng = type('E', (), {})(); eng.w = w
    bits = [(a, b) for a in range(2*w) for b in range(a+1, 2*w)]
    dq = {ab: float(rng.standard_normal()) for ab in bits if rng.random() < 0.5}
    DT = gl.LayoutEngine._diag_tables(eng, dq); hl = (w+1)//2; hh = w-hl; N = 1 << w
    o00 = 2*N; o01 = o00 + (1 << 2*hl); o10 = o01 + N; o11 = o10 + N
    worst = 0.0
    for wd in rng.integers(0, 1 << (2*w), 400):
        wd = int(wd); a, b = wd & (N-1), wd >> w; al, ah, bl, bh = a & ((1 << hl)-1), a >> hl, b & ((1 << hl)-1), b >> hl
        lut = (DT[a] + DT[N+b] + DT[o00 + (al << hl) + bl] + DT[o01 + (al << hh) + bh] + DT[o10 + (ah << hl) + bl]
               + DT[o11 + (ah << hh) + bh])
        direct = sum(v*(0.5 if (wd >> i) & 1 else -0.5)*(0.5 if (wd >> j) & 1 else -0.5) for (i, j), v in dq.items())
        worst = max(worst, abs(lut - direct))
    assert worst < 1e-12, (w, worst)
    print(f'six tables, w = {w}: {len(dq)} couplings, largest difference to the direct sum {worst:.1e}')

# 2. 12 sites against a dense Hamiltonian
cl = L.LatticeCluster('triangular', (2, 2), (-2, 4)); m = model_of(cl)
nzz = sum(1 for v in m.bonds.values() if v[0] == 0 and v[1] != 0)
gpu = False
try:
    import cupy as cp
    gpu = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    pass
for nup in (6, 5):
    ref = dense_sector(m, cl.N, nup)
    runs = [('layout, CPU', lambda k, ir, fl, pops: gl.LayoutEngine(m, nup, cl, k, ir, fl, device='cpu', point_ops=pops), np),
            ('SubEngine, CPU', lambda k, ir, fl, pops: edc_sub.SubEngine(m, nup, cl, k, ir, fl, device='cpu', point_ops=pops), np)]
    if gpu:
        for ex, fo in (('table', 'table'), ('table', 'fly'), ('table', 'scatter'), ('fly', 'scatter')):
            runs.append((f'layout, GPU {ex}/{fo}', (lambda ex, fo: lambda k, ir, fl, pops: gl.LayoutEngine(
                m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, expand=ex, fold=fo))(ex, fo), cp))
        runs.append(('layout, GPU auto, real form', lambda k, ir, fl, pops: gl.LayoutEngine(
            m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, real_form=True), cp))
    for name, make, xp in runs:
        got = union_levels(cl, m, nup, make, xp)
        assert len(got) == len(ref), (name, len(got), len(ref))
        d = float(np.max(np.abs(got - ref)))
        print(f'12 sites, N_up = {nup}, {nzz} zz-only bonds, {name}: {len(ref)} levels, largest difference {d:.1e}')
        assert d < 1e-11, (name, d)
    if gpu:
        e = gl.LayoutEngine(m, nup, cl, *hs.sectors(cl, nup, cl.N - nup)[0][:3], device='gpu',
                            point_ops=hs.sectors(cl, nup, cl.N - nup)[0][3])
        assert e._has_diag, 'the GPU engine did not use the tables'

# 3. 18 sites, GPU tables against the CPU bond loop
if gpu:
    cl = L.LatticeCluster('triangular', (3, 3), (-3, 3)); m = model_of(cl, D=0.06)
    for nup in (9, 8):
        for (k, ir, fl, pops, mult) in hs.sectors(cl, nup, cl.N - nup)[:4]:
            ec = gl.LayoutEngine(m, nup, cl, k, ir, fl, device='cpu', point_ops=pops)
            dt = np.float64 if ec.real else np.complex128
            x = np.random.default_rng(1).standard_normal(ec.dim).astype(dt)
            if not ec.real:
                x = x + 1j*np.random.default_rng(2).standard_normal(ec.dim)
            yc = np.zeros_like(x); ec.matvec(x, yc)
            for ex, fo in (('table', 'table'), ('fly', 'scatter')):
                eg = gl.LayoutEngine(m, nup, cl, k, ir, fl, device='gpu', point_ops=pops, expand=ex, fold=fo)
                yg = cp.zeros(eg.dim, dt); eg.matvec(cp.asarray(x), yg); d = float(np.max(np.abs(yg.get() - yc)))
                assert eg._has_diag and d < 1e-12*max(1.0, float(np.max(np.abs(yc)))), (nup, k, ir, fl, ex, fo, d)
        print(f'18 sites, N_up = {nup}: GPU tables against the CPU bond loop on 4 blocks, two modes: ok')
print('test_glayout_diag: all checks passed' + ('' if gpu else ' (CPU part; no GPU)'))
