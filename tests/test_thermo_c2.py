#!/usr/bin/env python3
"""thermo_run.py on triangular tori whose point group is only C2 (point_ops R3, E), XXZ model alpha = 0.636.
(1) The smallest such tori with N <= 16, one odd and one even N (nearest-neighbour bonds all distinct, 3N of them):
    thermo_run with every block diagonalised densely; the levels of all blocks, repeated mult times (N_up < N/2 from the
    mirror sectors), against a dense diagonalisation of every S_z sector of the whole 2^N space, to 1e-10.
(2) The 30-site torus (6,0),(-4,5): for N_up = 0..3 and 27..30, sum over the blocks of mult * dim (dim of the block built
    by edc.ed.sub.SubEngine) = binom(30, N_up); for N_up <= 3 also the levels against a dense diagonalisation.
CPU only.
Usage: test_thermo_c2.py"""
import os, sys, json, math, itertools, subprocess, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.sub as edc_sub

ALPHA = 0.636; C2 = {'R3', 'E'}


def xxz(cl):
    m = edc.SpinHalfModel(cl.N)
    for b0, b1 in cl.bonds(1):
        m.zz(b0, b1, 1.0); m.exchange(b0, b1, ALPHA)
    return m


def dense_sector(cl, nup):
    """Every level of the S_z sector with nup up spins, no lattice symmetry."""
    states = [sum(1 << b for b in c) for c in itertools.combinations(range(cl.N), nup)]
    idx = {s: i for i, s in enumerate(states)}
    H = np.zeros((len(states),)*2); bonds = cl.bonds(1)
    for i, s in enumerate(states):
        for b0, b1 in bonds:
            u0, u1 = (s >> b0) & 1, (s >> b1) & 1
            H[i, i] += 0.25 if u0 == u1 else -0.25
            if u0 != u1:
                H[idx[s ^ ((1 << b0) | (1 << b1))], i] += 0.5*ALPHA
    return np.linalg.eigvalsh(H)


def block_levels(e):
    H = np.zeros((e.dim, e.dim), np.float64 if e.real else np.complex128); x = np.zeros(e.dim, H.dtype); y = np.zeros(e.dim, H.dtype)
    for c in range(e.dim):
        x[:] = 0; x[c] = 1; y[:] = 0; e.matvec(x, y); H[:, c] = y
    return np.linalg.eigvalsh((H+H.conj().T)/2)


def c2_torus(parity):
    """The smallest triangular torus (a,0),(b,c), N = a c <= 16 of the given parity, with point group C2 only and 3N
    distinct nearest-neighbour bonds."""
    for N in range(7, 17):
        if N % 2 != parity:
            continue
        for a in (d for d in range(1, N+1) if N % d == 0):
            for b in range(a):
                cl = L.LatticeCluster('triangular', (a, 0), (b, N//a))
                if set(cl.point_ops()) == C2 and len(cl.bonds(1)) == 3*N:
                    return (a, 0, b, N//a), cl
    raise SystemExit(f'no C2-only triangular torus with N <= 16 and N % 2 == {parity}')


worst = 0.0
with tempfile.TemporaryDirectory() as work:
    for parity in (1, 0):
        vec, cl = c2_torus(parity); N = cl.N; vs = ','.join(map(str, vec))
        out = os.path.join(work, f'tri{N}.jsonl')
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'bench', 'ftlm', 'thermo_run.py'), 'triangular', vs, '1', '--out', out,
                            '--device', 'cpu', '--dense', str(10**9), '--alpha', repr(ALPHA)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        recs = [json.loads(l) for l in open(out)]
        assert all(rec['nup'] >= (N+1)//2 and 'eigs' in rec for rec in recs if rec['dim'])
        d_case = 0.0
        for nup in range(N+1):
            src = nup if nup >= (N+1)//2 else N-nup                                # N_up < N/2: mirror image of N - N_up
            mine = [rec for rec in recs if rec['nup'] == src]
            tot = sum(rec['mult']*rec['dim'] for rec in mine)
            assert tot == math.comb(N, nup), (vs, nup, tot, math.comb(N, nup))
            lv = np.sort(np.concatenate([np.repeat(rec['eigs'], rec['mult']) for rec in mine if rec['dim']]))
            d = float(np.abs(lv-dense_sector(cl, nup)).max()); d_case = max(d_case, d)
        worst = max(worst, d_case)
        print(f'triangular {vs} N={N} point_ops={cl.point_ops()}: {len(recs)} blocks from thermo_run, all 2^{N} levels '
              f'against brute force: {d_case:.1e}', flush=True)

cl = L.LatticeCluster('triangular', (6, 0), (-4, 5)); N = cl.N; model = xxz(cl)
assert N == 30 and set(cl.point_ops()) == C2, (N, cl.point_ops())
for nup in (0, 1, 2, 3, 27, 28, 29, 30):
    tot = 0; levels = []; secs = hs.sectors(cl, nup, N-nup)
    for k, ir, fl, pops, mult in secs:
        e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='cpu', point_ops=pops, stored=False)
        tot += mult*e.dim
        if nup <= 3 and e.dim:
            levels += list(np.repeat(block_levels(e), mult))
    assert tot == math.comb(N, nup), (nup, tot, math.comb(N, nup))
    msg = f'triangular 6,0,-4,5 N=30 nup={nup}: {len(secs)} blocks, sum mult*dim = {tot} = binom(30, {nup})'
    if nup <= 3:
        d = float(np.abs(np.sort(levels)-dense_sector(cl, nup)).max()); worst = max(worst, d)
        msg += f'; levels against brute force: {d:.1e}'
    print(msg, flush=True)
assert worst < 1e-10, worst
print('test_thermo_c2: ok')
