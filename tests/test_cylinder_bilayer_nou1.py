#!/usr/bin/env python3
"""Regression checks of the open triangular cylinder (thermo_run KIND triangular-cylinder, symmetry blocks), the AA bilayer
with outside couplings (triangular-bilayer --couplings), --bond-scale, and the S_z-free FTLM kernels (bench/ftlm/nou1_ftlm.py):
every spectrum against an independent brute-force build per S^z sector.  CPU only, under a minute."""
import itertools, json, math, os, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'bench', 'ftlm'))
import edc.lattice.clusters as L
ALPHA = 0.595

def brute(N, pairs, nup):
    """pairs {(i, j): (Jz, Jxy)}: eigenvalues of sum Jz SzSz + Jxy (SxSx + SySy) in the sector with nup up spins"""
    states = [sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)]; pos = {s: k for k, s in enumerate(states)}
    H = np.zeros((len(states), len(states)))
    for k, s in enumerate(states):
        for (i, j), (jz, jxy) in pairs.items():
            bi, bj = (s >> i) & 1, (s >> j) & 1; H[k, k] += jz*(0.25 if bi == bj else -0.25)
            if bi != bj and jxy: H[pos[s ^ (1 << i) ^ (1 << j)], k] += 0.5*jxy
    return np.linalg.eigvalsh(H)

def add(pairs, i, j, jz, jxy):
    k = (min(i, j), max(i, j)); x = pairs.get(k, (0.0, 0.0)); pairs[k] = (x[0] + jz, x[1] + jxy)

def run(work, name, args):
    out = os.path.join(work, name + '.jsonl')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bench', 'ftlm', 'thermo_run.py')] + args +
                       ['--alpha', str(ALPHA), '--dense', '20000', '--device', 'cpu', '--out', out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    E, dims = {}, {}
    for rec in map(json.loads, open(out)):
        m = rec.get('mult', 1)
        E.setdefault(rec['nup'], []).extend(list(rec.get('eigs', []))*m); dims[rec['nup']] = dims.get(rec['nup'], 0) + rec['dim']*m
    return E, dims

def compare(N, pairs, E, dims, nmin):
    assert all(dims[n] == math.comb(N, n) for n in dims), 'block dimensions do not add up'
    return max(np.max(abs(np.sort(E[n]) - brute(N, pairs, n))) for n in range(nmin, N + 1))

with tempfile.TemporaryDirectory() as work:
    # 1. cylinders: symmetry blocks with multiplicities vs brute force
    for W, Lc in ((3, 4), (4, 3)):
        cl = L.TriangularCylinder(W, Lc); pairs = {}
        for a, b in cl.bonds(1): add(pairs, a, b, 1.0, ALPHA)
        assert len(cl.bonds(1)) == 3*cl.N - 2*W
        E, dims = run(work, f'cyl{W}x{Lc}', ['triangular-cylinder', f'{W},{Lc}', '1'])
        w = compare(cl.N, pairs, E, dims, cl.N//2); print(f'cylinder {W}x{Lc}: max |dE| {w:.1e}'); assert w < 1e-10
    # 2. bilayer of two 6-site tori with interlayer couplings
    cl = L.TriangularBilayerNoSymmetry('triangular', (3, 0), (0, 2)); n = cl.Nc; pairs = {}
    for a, b in cl.bonds(1): add(pairs, a, b, 1.0, ALPHA)
    rng = np.random.default_rng(1); cpl = [[i, i + n, 0.3, 0.2] for i in range(n)] + \
        [[int(i), int(j) + n, float(rng.normal(0, 0.1)), 0.0] for i, j in rng.integers(0, n, (8, 2)) if i != j]
    for i, j, jz, jxy in cpl: add(pairs, i, j, jz, jxy)
    f = os.path.join(work, 'cpl.json'); json.dump(cpl, open(f, 'w'))
    E, dims = run(work, 'bil', ['triangular-bilayer', '3,0,0,2', '1', '--nosym', '--couplings', f])
    w = compare(cl.N, pairs, E, dims, cl.N//2); print(f'bilayer 2x6: max |dE| {w:.1e}'); assert w < 1e-10
    # 3. --bond-scale on a 12-site torus: one bond removed, one at 0.2
    cl = L.LatticeCluster('triangular', (2, 2), (-2, 4)); bl = [tuple(map(int, b)) for b in cl.bonds(1)]
    sc = [[bl[0][0], bl[0][1], 0.0], [bl[5][0], bl[5][1], 0.2]]; s = {(a, b): x for a, b, x in sc}; pairs = {}
    for a, b in bl: add(pairs, a, b, s.get((a, b), 1.0), ALPHA*s.get((a, b), 1.0))
    f = os.path.join(work, 'sc.json'); json.dump(sc, open(f, 'w'))
    E, dims = run(work, 'bs', ['triangular', '2,2,-2,4', '1', '--nosym', '--bond-scale', f])
    w = compare(cl.N, pairs, E, dims, cl.N//2); print(f'bond scale 12: max |dE| {w:.1e}'); assert w < 1e-10
# 4. S_z-free kernels: C matvec vs the dense matrix with every term on; lambda = 0 dense spectrum vs brute force
import nou1_ftlm as F
cl = L.LatticeCluster('triangular', (3, 0), (0, 3)); N = cl.N
P, S = F.terms(cl, ALPHA, 0.07, -0.11, 0.4, 0.13); H = F.dense_H(N, P, S); op = F.Op(N, P, S)
x = np.random.default_rng(2).normal(size=(1 << N, 2)) @ np.array([1, 1j]); y = np.empty_like(x); op(x, y)
w = np.max(abs(y - H @ x)); print(f'nou1 matvec 9 sites: max |dy| {w:.1e}'); assert w < 1e-12
assert np.max(abs(H - H.conj().T)) < 1e-14
E0 = np.linalg.eigvalsh(F.dense_H(N, *F.terms(cl, ALPHA))); pairs = {}
for a, b in cl.bonds(1): add(pairs, int(a), int(b), 1.0, ALPHA)
ref = np.sort(np.concatenate([brute(N, pairs, m) for m in range(N + 1)]))
w = np.max(abs(ref - E0)); print(f'nou1 lambda = 0 vs brute force: max |dE| {w:.1e}'); assert w < 1e-10
A, B = F.lanczos(op, 5, 1 << N); T = np.diag(A) + np.diag(B, 1) + np.diag(B, -1)
assert abs(np.linalg.eigvalsh(T)[0] - np.linalg.eigvalsh(H)[0]) < 1e-9
print('test_cylinder_bilayer_nou1: ok')
