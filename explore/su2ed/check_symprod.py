#!/usr/bin/env python3
"""Planned point-group product (su2ed_symprod, CPU back end or GPU) against the reference (su2ed_sym): same compact size,
symmetric compact matrix, same spectrum.  kagome 12 (S = 0, 1, 2, every momentum) and 18b (S = 0 every momentum,
S = 1 at Gamma), every real 1D irrep.

    python explore/su2ed/check_symprod.py cpu|gpu"""
import sys, time
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_sym as SY, su2ed_symprod as SP

backend = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
CL = {'12': ((2, 0), (0, 2)), '18b': ((2, -2), (-2, -1))}
quiet = lambda *x: None
worst_all = 0.0
for name, St, Ks in (('12', 0, 'all'), ('12', 1, 'all'), ('12', 2, 'all'), ('18b', 0, 'all'), ('18b', 1, 'gamma')):
    A1, A2 = CL[name]
    E0 = S.KagomeSU2(A1, A2, Stot=St)
    P = E0.part
    AB = AD.AdaptedBasis(E0, log=quiet)
    for K in (range(P.nk) if Ks == 'all' else [P.zero]):
        t0 = time.time()
        host = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
        if host.dim == 0:
            continue
        PG = PGm.PointGroup(host, log=quiet)
        tab = host.cl.irrep_table(P.ks[K], PG.little)
        parts = []
        for ir, chars in tab.items():
            if any(abs(complex(chars[g]).imag) > 1e-12 for g in PG.little):
                parts.append(f'{ir}:complex'); continue
            ref = SY.SymSector(host, AB, chars, PG=PG, log=quiet)
            M = SP.SU2Sym(A1, A2, K, St, ir, backend=backend, part=P, AB=AB, log=quiet)
            assert M.n == ref.n, (name, St, K, ir, M.n, ref.n)
            if M.n == 0:
                parts.append(f'{ir}:0'); continue
            xp = M.xp
            Hs = np.stack([np.asarray(M.matvec(xp.asarray(np.eye(M.n)[:, i])).get() if xp is not np else M.matvec(np.eye(M.n)[:, i]))
                           for i in range(M.n)], axis=1)
            Hr = np.stack([ref.matvec(np.eye(ref.n)[:, i]) for i in range(ref.n)], axis=1)
            herm = float(np.abs(Hs - Hs.T).max())
            d = float(np.abs(np.linalg.eigvalsh((Hs + Hs.T) / 2) - np.linalg.eigvalsh((Hr + Hr.T) / 2)).max())
            worst_all = max(worst_all, d, herm)
            parts.append(f'{ir}:{M.n}')
            assert herm < 1e-10 and d < 1e-10, (name, St, K, ir, herm, d)
        print(f'{name} S={St} K={K}: {" ".join(parts)}; planned = reference ({time.time() - t0:.1f} s)', flush=True)
print(f'ok, worst difference {worst_all:.1e}')
