#!/usr/bin/env python3
"""Pair-coupled bases for the pairs (0, 2), (1, 2) (stage 2 without repeated B T): (1) momentum engine with pair_basis
(with and without q0) against the host product (12: S = 0..3, 24: S = 0..2, 18b: S = 0..2; Gamma and K = 1; adapted
bases), with the planned GEMM flops against the storage basis (CPU); (2) point-group product (su2ed_symfast, fused) with
pair_basis + q0 against plain (12, every momentum and real 1D irrep, S = 0..2).  Also the largest number of nonzeros in
a column of W' (1 = no repeats left).

    python explore/su2ed/check_pairb.py cpu|gpu [odd]"""
import sys, os
import numpy as np
import su2ed_proto as S, su2ed_adapt as AD, su2ed_pg as PGm, su2ed_symfast as SF

backend = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
PB = ((0, 2), (1, 2))
if backend == 'cpu':
    import su2ed_cpu as C
    make = lambda A1, A2, St, H, q0, pb: C.SU2CPU(A1, A2, host=H, Stot=St, log=lambda *a: None, q0_diag=q0, pair_basis=pb)
    arr, get = (lambda x: x), (lambda y: y)
else:
    import cupy as cp, su2ed_gpu as G
    make = lambda A1, A2, St, H, q0, pb: G.SU2GPU(A1, A2, host=H, Stot=St, log=lambda *a: None, q0_diag=q0, pair_basis=pb)
    arr, get = cp.asarray, cp.asnumpy

def flops(E):
    if backend != 'cpu':
        return float('nan')
    return sum(float((2.0 * c['m'] * c['nn'] * c['k']).sum()) for _, c1, c2 in E.exe for c in [c1] + list(c2))

def maxnz(E):
    pb = getattr(E, '_pb', None)
    return max((int((W != 0).sum(0).max()) for W in pb['Wc'].values() if W.size), default=0) if pb else 0

worst = 0.0
CASES = (((2, 0), (0, 2), (0, 1, 2, 3)), ((2, -2), (-2, -1), (0, 1, 2)), ((1, 2), (-3, 2), (0, 1, 2)))
if 'odd' in sys.argv[2:]:                      # odd N: half-integer total spin (15 and 21 sites)
    CASES = (((2, 1), (-1, 2), (0.5, 1.5, 2.5)), ((2, 1), (-1, 3), (0.5, 1.5)))
for A1, A2, Ss in CASES:
    E0 = S.KagomeSU2(A1, A2, Stot=Ss[0]); AB = AD.AdaptedBasis(E0, log=lambda *x: None); Ap = AB.reduced()
    for St in Ss:
        for K in (None, 1):
            H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=E0.part, Apart=Ap)
            if H.dim == 0:
                continue
            x = np.random.default_rng(4).standard_normal(H.dim)
            yh = H.matvec(x)
            f0 = flops(make(A1, A2, St, H, False, ()))
            for q0 in (False, True):
                E = make(A1, A2, St, H, q0, PB)
                y = get(E.matvec(arr(x)))
                d = float(np.abs(y - yh).max() / np.abs(yh).max()); worst = max(worst, d)
                print(f'{E0.N} sites S={St} K={K} q0={q0}: pair basis vs host {d:.1e}; planned flops x{flops(E) / f0:.3f} '
                      f'(storage basis, q = 0 GEMMs kept); max nonzeros per W\' column {maxnz(E)}', flush=True)
                assert d < 1e-12, d
A1, A2, SS = ((2, 1), (-1, 2), (0.5, 1.5)) if 'odd' in sys.argv[2:] else ((2, 0), (0, 2), (0, 1, 2))
for St in SS:
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part; AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    for K in range(P.nk):
        H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
        PG = PGm.PointGroup(H, log=lambda *x: None)
        tab = H.cl.irrep_table(P.ks[K], PG.little)
        for ir, chars in tab.items():
            if any(abs(complex(chars[g]).imag) > 1e-12 for g in PG.little):
                continue
            os.environ['SU2ED_PAIRB'] = '0'
            Ma = SF.SU2SymFast(A1, A2, K, St, ir, part=P, AB=AB, backend=backend, q0=False, orient=False, log=lambda *x: None)
            os.environ['SU2ED_PAIRB'] = '1'
            Mb = SF.SU2SymFast(A1, A2, K, St, ir, part=P, AB=AB, backend=backend, q0=True, orient=False, log=lambda *x: None)
            os.environ['SU2ED_PAIRB'] = '0'
            if Ma.n == 0:
                continue
            assert Mb.eng.pair_basis == PB
            v = Ma.symmetric(np.random.default_rng(2).standard_normal(Ma.n))
            ya, yb = get(Ma.matvec(v)), get(Mb.matvec(v))
            d = float(np.abs(ya - yb).max() / max(np.abs(ya).max(), 1e-300)); worst = max(worst, d)
            assert d < 1e-12, (St, K, ir, d)
    print(f'{E0.N} sites S={St}: point-group product with pair basis + q0 = plain, every momentum and real 1D irrep', flush=True)
print(f'ok, worst {worst:.1e}')
