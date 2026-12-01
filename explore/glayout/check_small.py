#!/usr/bin/env python3
"""glayout.py against the sub engine, block by block, on small kagome clusters (numpy, CPU).
For every S_z sector and every block of edc_hubbard_sym.sectors: the dimension, and the spectrum (dense, blocks up to
--dense states) or the lowest level (larger blocks).
Usage: check_small.py A1x,A1y,A2x,A2y [J1,J2] [--dense 300] [--nup a:b]"""
import sys, os, time, argparse
import numpy as np, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_lattices as L, edc_hubbard_sym as hs, edc_sub
from glayout import GLayout

ap = argparse.ArgumentParser(); ap.add_argument('vectors'); ap.add_argument('J', nargs='?', default='1')
ap.add_argument('--dense', type=int, default=300); ap.add_argument('--nup', default=''); ap.add_argument('--maxdim', type=int, default=60000)
args = ap.parse_args()
a = [int(v) for v in args.vectors.split(',')]; J = [float(v) for v in args.J.split(',')]
cl = L.LatticeCluster('kagome', (a[0], a[1]), (a[2], a[3])); N = cl.N; model = cl.heisenberg(*J)
lo, hi = (int(v) for v in args.nup.split(':')) if args.nup else ((N+1)//2, N)
worst = 0.0; nblocks = 0; ndense = 0; t0 = time.perf_counter(); tot = 0
for nup in range(lo, hi+1):
    secs = hs.sectors(cl, nup, N-nup); sdim = 0
    for k, ir, fl, allowed, mult in secs:
        g = GLayout(cl, nup, k, ir, fl, allowed, J)
        e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='cpu', point_ops=allowed, stored=False)
        assert g.dim == e.dim, (nup, k, ir, fl, g.dim, e.dim)
        sdim += g.dim*mult; nblocks += 1
        if g.dim == 0 or g.dim > args.maxdim:
            continue
        dt = np.float64 if e.real else np.complex128
        if g.dim <= args.dense:
            Hg = g.dense(); assert np.abs(Hg-Hg.conj().T).max() < 1e-12, 'not Hermitian'
            Hs = np.zeros((e.dim, e.dim), dt)
            for j in range(e.dim):
                x = np.zeros(e.dim, dt); x[j] = 1.0; y = np.zeros(e.dim, dt); e.matvec(x, y); Hs[:, j] = y
            d = float(np.abs(np.linalg.eigvalsh(Hg)-np.linalg.eigvalsh(Hs)).max()); ndense += 1
        else:
            op = sla.LinearOperator((g.dim, g.dim), matvec=lambda x: g.matvec_np(np.asarray(x).ravel()), dtype=g.dtype)
            Eg = float(sla.eigsh(op, k=1, which='SA', tol=1e-11)[0][0]); Es = e.ground_energy(tol=1e-13)
            Es = float(Es[0] if isinstance(Es, (tuple, list)) else Es); d = abs(Eg-Es)
        worst = max(worst, d)
        if d > 1e-8:
            print(f'  MISMATCH nup {nup} k {k} {ir} flip {fl}: dim {g.dim}, difference {d:.2e}', flush=True)
    tot += sdim
print(f'kagome {args.vectors}, {N} sites, J = {J}: {nblocks} blocks ({ndense} dense), dimensions equal, largest difference {worst:.1e}; '
      f'{time.perf_counter()-t0:.0f} s')
