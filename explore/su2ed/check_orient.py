#!/usr/bin/env python3
"""Cost-chosen factor order (b-first steps) in the planned engines: momentum engine with orient (and with q0) against
the host product (12: S = 0..3, 24: S = 0, 1, 18b: S = 0, 1; Gamma and K = 1; adapted bases); point-group product with
orient against without (12, all sectors).  Prints the share of (pair, block, q) groups done b-first and the planned
flop ratio.

    python explore/su2ed/check_orient.py cpu|gpu"""
import sys
import numpy as np
import su2ed_proto as S, su2ed_adapt as AD, su2ed_pg as PGm, su2ed_symfast as SF

backend = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
if backend == 'cpu':
    import su2ed_cpu as C
    make = lambda A1, A2, St, H, q0: C.SU2CPU(A1, A2, host=H, Stot=St, log=lambda *a: None, q0_diag=q0, orient=True)
    arr, get = (lambda x: x), (lambda y: y)
else:
    import cupy as cp, su2ed_gpu as G
    make = lambda A1, A2, St, H, q0: G.SU2GPU(A1, A2, host=H, Stot=St, log=lambda *a: None, q0_diag=q0, orient=True)
    arr, get = cp.asarray, cp.asnumpy
worst = 0.0
for A1, A2, Ss in (((2, 0), (0, 2), (0, 1, 2, 3)), ((2, -2), (-2, -1), (0, 1)), ((1, 2), (-3, 2), (0, 1))):
    E0 = S.KagomeSU2(A1, A2); AB = AD.AdaptedBasis(E0, log=lambda *x: None); Ap = AB.reduced()
    for St in Ss:
        for K in (None, 1):
            H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=E0.part, Apart=Ap)
            if H.dim == 0:
                continue
            x = np.random.default_rng(4).standard_normal(H.dim)
            yh = H.matvec(x)
            for q0 in (False, True):
                E = make(A1, A2, St, H, q0)
                y = get(E.matvec(arr(x)))
                d = float(np.abs(y - yh).max() / np.abs(yh).max()); worst = max(worst, d)
                st = E.orient_stats
                print(f'{E0.N} sites S={St} K={K} q0={q0}: orient vs host {d:.1e}; b-first {st[0]}/{st[1]} groups, planned flops x{st[3] / max(st[2], 1):.3f}', flush=True)
                assert d < 1e-12
A1, A2 = (2, 0), (0, 2)
for St in (0, 1, 2):
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part; AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    for K in range(P.nk):
        H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
        PG = PGm.PointGroup(H, log=lambda *x: None)
        tab = H.cl.irrep_table(P.ks[K], PG.little)
        for ir, chars in tab.items():
            if any(abs(complex(chars[g]).imag) > 1e-12 for g in PG.little):
                continue
            Ma = SF.SU2SymFast(A1, A2, K, St, ir, part=P, AB=AB, backend=backend, q0=False, orient=False, log=lambda *x: None)
            Mb = SF.SU2SymFast(A1, A2, K, St, ir, part=P, AB=AB, backend=backend, q0=True, orient=True, log=lambda *x: None)
            if Ma.n == 0:
                continue
            v = Ma.symmetric(np.random.default_rng(2).standard_normal(Ma.n))
            ya, yb = get(Ma.matvec(v)), get(Mb.matvec(v))
            d = float(np.abs(ya - yb).max() / max(np.abs(ya).max(), 1e-300)); worst = max(worst, d)
            assert d < 1e-12, (St, K, ir, d)
    print(f'12 sites S={St}: point-group product with q0 + orient = plain, every momentum and real 1D irrep', flush=True)
print(f'ok, worst {worst:.1e}')
