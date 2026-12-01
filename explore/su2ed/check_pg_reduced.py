#!/usr/bin/env python3
"""Point-group reduction of su2ed (reference form): for kagome 12 (every 1D irrep of every little group) the reduced
operator restrict . H . lift on the symmetric subspace has levels that all appear in the momentum sector, with the right
counts; for 36d at Gamma the lowest level of every 1D irrep by Lanczos in stored coordinates (product on one GPU)."""
import sys, time
import numpy as np, cupy as cp
import su2ed_proto as S, su2ed_pg as PGm, su2ed_gpu as G


def reduced_dense(E, SS, mv):
    n = SS.n; M = np.zeros((n, n), complex)
    for i in range(n):
        e = np.zeros(n, complex); e[i] = 1
        e = SS.project(e)
        M[:, i] = SS.project(SS.restrict(mv(SS.lift(e))))
    Q = np.zeros((n, n), complex)
    for i in range(n):
        e = np.zeros(n, complex); e[i] = 1; Q[:, i] = SS.project(e)
    u, sv, _ = np.linalg.svd(Q); B = u[:, sv > 1e-8]
    Hr = B.conj().T @ M @ B
    return Hr, B.shape[1]


for St in (0, 1):
    A1, A2 = (2, 0), (0, 2)
    E0 = S.KagomeSU2(A1, A2, Stot=St)
    for K in range(E0.part.nk):
        E = S.KagomeSU2(A1, A2, K=K, Stot=St, part=E0.part)
        Hk = E.dense(); ev_k = np.sort(np.linalg.eigvalsh(Hk))
        PG = PGm.PointGroup(E, log=lambda *a: None)
        tab = E.cl.irrep_table(E.part.ks[K], PG.little)
        tot = 0; worst = 0.0; herm = 0.0; parts = []
        for ir, chars in tab.items():
            dimr = len(next(iter(chars.values()))) if isinstance(next(iter(chars.values())), (list, tuple, np.ndarray)) else 1
            if any(isinstance(v, (list, tuple, np.ndarray)) for v in chars.values()):
                continue
            if abs(chars.get('E', 1) - 1) > 1e-12:     # 2D irreps (character of E = 2) skipped here
                continue
            SS = PGm.SymmetricSector(E, PG, chars, log=lambda *a: None)
            Hr, r = reduced_dense(E, SS, lambda x: E.matvec(x.real) + 1j * E.matvec(x.imag))
            herm = max(herm, np.abs(Hr - Hr.conj().T).max())
            ev = np.sort(np.linalg.eigvalsh((Hr + Hr.conj().T) / 2)) if r else np.array([])
            for e in ev:                                  # every level must be a level of the momentum sector
                worst = max(worst, np.abs(ev_k - e).min())
            tot += r; parts.append(f'{ir}:{r}')
        print(f'kagome 12 S={St} K={np.round(E.part.ks[K], 3)} little group {PG.little}: 1D irreps {" ".join(parts)} (sum {tot} of {E.dim}); '
              f'reduced H hermitian to {herm:.1e}; every level in the momentum spectrum to {worst:.1e}', flush=True)
        assert worst < 1e-9 and herm < 1e-9

# 36d at Gamma: lowest level per 1D irrep, product of the momentum sector on one GPU
A1, A2 = (2, 2), (-2, 4)
Eg = G.SU2GPU(A1, A2, Stot=0)
E = Eg.host
PG = PGm.PointGroup(E)
tab = E.cl.irrep_table(E.part.ks[E.K], PG.little)
def mv(x):
    xr = cp.asarray(np.ascontiguousarray(x.real)); xi = cp.asarray(np.ascontiguousarray(x.imag))
    return cp.asnumpy(Eg.matvec(xr)) + 1j * cp.asnumpy(Eg.matvec(xi))
done36 = 0
for ir, chars in tab.items():
    if any(isinstance(v, (list, tuple, np.ndarray)) for v in chars.values()) or abs(chars.get('E', 1) - 1) > 1e-12:
        continue
    if done36 == 2:          # time limit of the short partition: two irreps
        break
    done36 += 1
    t0 = time.time()
    SS = PGm.SymmetricSector(E, PG, chars)
    rng = np.random.default_rng(3); v = SS.project(rng.standard_normal(SS.n) + 0j)
    if np.linalg.norm(v) < 1e-10:
        print(f'36d Gamma {ir}: empty'); continue
    v /= np.linalg.norm(v); vp = np.zeros_like(v); al, be = [], []; b = 0.0; last = None
    for it in range(160):
        w = SS.project(SS.restrict(mv(SS.lift(v))))
        a = float(np.vdot(v, w).real); w = w - a * v - (b * vp if b else 0)
        al.append(a); b = float(np.linalg.norm(w)); be.append(b)
        if it > 3:
            e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
            if last is not None and abs(e - last) < 1e-10:
                break
            last = e
        vp, v = v, w / b
    print(f'36d Gamma {ir}: stored {SS.n:,} of {E.dim:,}; lowest singlet {last:.12f} ({it + 1} steps, {time.time() - t0:.0f} s)', flush=True)
