#!/usr/bin/env python3
"""Structured fold (su2ed_symfast, redundant coordinates) against the compact sparse form (su2ed_symprod), kagome 12,
S = 0, 1, 2, every momentum and real 1D irrep, and the C2v subgroup at Gamma: on the symmetric subspace (range of the projection,
whose rank equals the compact size) the redundant operator is symmetric, maps the subspace into itself and has the
compact spectrum; the projection of a random vector is idempotent."""
import sys
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_symprod as SP, su2ed_symfast as SF

A1, A2 = (2, 0), (0, 2)
backend = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
host_np = (lambda a: a.get()) if backend == 'gpu' else (lambda a: a)
quiet = lambda *x: None
worst = 0.0
for St in (0, 1, 2):
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    AB = AD.AdaptedBasis(E0, log=quiet)
    for K in range(P.nk):
        for ops in (None, ['E', 'R3', 'S0', 'S3']) if K == P.zero else (None,):
            host = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
            PG = PGm.PointGroup(host, log=quiet)
            grp = ops or PG.little
            tab = host.cl.irrep_table(P.ks[K], grp)
            parts, engf, engs = [], None, None
            for ir, chars in tab.items():
                if any(abs(complex(chars[g]).imag) > 1e-12 for g in grp):
                    continue
                Mf = SF.SU2SymFast(A1, A2, K, St, ir, part=P, AB=AB, eng=engf, ops=ops, log=quiet, backend=backend); engf = Mf.eng
                Ms = SP.SU2Sym(A1, A2, K, St, ir, backend='cpu', part=P, AB=AB, eng=engs, log=quiet, ops=ops); engs = Ms.eng
                Hf = np.stack([host_np(Mf.matvec(np.eye(Mf.n)[:, i])) for i in range(Mf.n)], axis=1) if Mf.n else np.zeros((0, 0))
                Hs = np.stack([Ms.matvec(np.eye(Ms.n)[:, i]) for i in range(Ms.n)], axis=1) if Ms.n else np.zeros((0, 0))
                # the redundant operator acts on the symmetric subspace: orthonormal basis Q of it from projected unit vectors
                Pm = np.stack([host_np(Mf.symmetric(np.eye(Mf.n)[:, i])) for i in range(Mf.n)], axis=1) if Mf.n else np.zeros((0, 0))
                U, sv, _ = np.linalg.svd(Pm) if Mf.n else (np.zeros((0, 0)), np.zeros(0), None)
                Q = U[:, sv > 1e-8]
                assert Q.shape[1] == Ms.n, (St, K, ir, Q.shape[1], Ms.n)
                Hq = Q.T @ Hf @ Q
                herm = float(np.abs(Hq - Hq.T).max()) if Ms.n else 0.0
                stay = float(np.abs(Q @ (Q.T @ (Hf @ Q)) - Hf @ Q).max()) if Ms.n else 0.0
                ef = np.linalg.eigvalsh((Hq + Hq.T) / 2) if Ms.n else np.zeros(0)
                es = np.linalg.eigvalsh((Hs + Hs.T) / 2) if Ms.n else np.zeros(0)
                d = float(np.abs(ef - es).max()) if Ms.n else 0.0
                herm = max(herm, stay)
                r = np.random.default_rng(1).standard_normal(Mf.n)
                p1 = host_np(Mf.symmetric(r)); p2 = host_np(Mf.symmetric(p1))
                idem = float(np.abs(p2 - p1).max()) if Mf.n else 0.0
                worst = max(worst, herm, d, idem)
                parts.append(f'{ir}:{Mf.n}/{Ms.n}')
                assert herm < 1e-10 and d < 1e-10 and idem < 1e-12, (St, K, ir, herm, d, idem)
            print(f'S={St} K={K} {"C2v" if ops else "little group"}: {" ".join(parts)} (redundant/compact); same spectra on the symmetric subspace', flush=True)
print(f'ok, worst {worst:.1e}')
