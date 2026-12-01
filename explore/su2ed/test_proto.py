#!/usr/bin/env python3
"""Checks of su2ed_proto against brute force: (1) the coupled singlet basis is orthonormal and H in it equals the
factorized product (kagome 12, every momentum); (2) the singlet levels of every momentum equal the S = 0 levels of
S_z = 0 ED (kagome 12 all levels; kagome 18b and 24 the lowest ones)."""
import sys, time, itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import su2ed_proto as S


def full_h(cl, nup=None):
    N = cl.N
    conf = np.array([m for m in range(1 << N) if nup is None or bin(m).count('1') == nup], dtype=np.int64)
    idx = {int(m): i for i, m in enumerate(conf)}
    rows, cols, vals = [], [], []
    bonds = cl.bonds(1)
    for i, m in enumerate(conf):
        d = 0.0
        for a, b in bonds:
            sa, sb = (m >> a) & 1, (m >> b) & 1
            d += 0.25 if sa == sb else -0.25
            if sa != sb:
                rows.append(idx[int(m ^ (1 << a) ^ (1 << b))]); cols.append(i); vals.append(0.5)
        rows.append(i); cols.append(i); vals.append(d)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(conf), len(conf)))
    return H, conf, idx


def s2_op(N, conf, idx):
    rows, cols, vals = [], [], []
    for i, m in enumerate(conf):
        sz = (2 * bin(m).count('1') - N) / 2
        diag = 0.0
        for a in range(N):
            for b in range(N):
                if a == b:
                    diag += 0.75; continue
                sa, sb = (m >> a) & 1, (m >> b) & 1
                diag += 0.25 if sa == sb else -0.25
                if sa != sb:
                    rows.append(idx[int(m ^ (1 << a) ^ (1 << b))]); cols.append(i); vals.append(0.5)
        rows.append(i); cols.append(i); vals.append(diag)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(conf), len(conf)))


def coupled_states(E, conf, idx):
    """Columns: the 3j-coupled singlet basis of E written in the S_z = 0 basis (conf, idx)."""
    P, Nc = E.part, E.Nc
    low = {t: P.lowered(t) for t in P.tS}
    sec = P.sectors
    Phi = np.zeros((len(conf), E.dim), complex)
    for lab, sh, o in E.blocks:
        (t1, k1), (t2, k2), (t3, k3), t12 = lab
        cv = S.coupled(t1, t2, t3, t12, E.tS)
        for a1, a2, a3 in itertools.product(range(sh[0]), range(sh[1]), range(sh[2])):
            col = o + (a1 * sh[1] + a2) * sh[2] + a3
            ph = np.exp(1j * (E.phi[0][k1] + E.phi[1][k2] + E.phi[2][k3]))
            for m1 in range(-t1, t1 + 1, 2):
                for m2 in range(-t2, t2 + 1, 2):
                    m3 = E.tS - m1 - m2
                    if abs(m3) > t3:
                        continue
                    c = cv[(m1 + t1) // 2, (m2 + t2) // 2, (m3 + t3) // 2]
                    if c == 0:
                        continue
                    v1 = low[t1][m1][:, P.kslice[t1][k1].start + a1]
                    v2 = low[t2][m2][:, P.kslice[t2][k2].start + a2]
                    v3 = low[t3][m3][:, P.kslice[t3][k3].start + a3]
                    c1 = sec[(P.n + m1) // 2][0]; c2 = sec[(P.n + m2) // 2][0]; c3 = sec[(P.n + m3) // 2][0]
                    full = (c1[:, None, None] | (c2[None, :, None] << Nc) | (c3[None, None, :] << (2 * Nc))).ravel()
                    amp = (ph * c * v1[:, None, None] * v2[None, :, None] * v3[None, None, :]).ravel()
                    nz = np.abs(amp) > 1e-15
                    Phi[[idx[int(f)] for f in full[nz]], col] += amp[nz]
    return Phi


def check12(Stot=0):
    E0 = S.KagomeSU2((2, 0), (0, 2), Stot=Stot)
    H, conf, idx = full_h(E0.cl, nup=6 + Stot)
    S2 = s2_op(12, conf, idx)
    t = Stot * (Stot + 1)
    ev = np.linalg.eigvalsh((H + 100 * (S2 - t * sp.identity(H.shape[0]))).toarray())   # other S move by >= 200
    sing_ref = np.sort(ev[ev < 50])
    got = []
    for K in range(E0.part.nk):
        E = S.KagomeSU2((2, 0), (0, 2), K=K, Stot=Stot)
        Phi = coupled_states(E, conf, idx)
        orth = np.abs(Phi.conj().T @ Phi - np.eye(E.dim)).max()
        Hc = Phi.conj().T @ (H @ Phi)
        Hf = E.dense()
        assert np.isrealobj(Hf)
        print(f'kagome 12, K = {E.part.ks[K]}: real H, dim {E.dim}, |Phi^H Phi - 1| = {orth:.1e}, |H_brute - H_factorized| = {np.abs(Hc - Hf).max():.1e}, '
              f'|Hf - Hf^H| = {np.abs(Hf - Hf.conj().T).max():.1e}')
        got += list(np.linalg.eigvalsh(Hf))
    got = np.sort(got)
    print(f'kagome 12, S = {Stot}: {len(got)} levels vs {len(sing_ref)} S = {Stot} levels of S_z ED; max difference {np.abs(got - sing_ref).max():.1e}')
    print('   lowest:', np.round(got[:5], 10))


def check_low(name, A1, A2, nlow=6, Stot=0):
    t0 = time.time()
    E0 = S.KagomeSU2(A1, A2, Stot=Stot)
    N = E0.N
    got = []
    for K in range(E0.part.nk):
        E = S.KagomeSU2(A1, A2, K=K, Stot=Stot)
        if E.dim <= 3000:
            Hf = E.dense()
            assert np.isrealobj(Hf)
            assert np.abs(Hf - Hf.conj().T).max() < 1e-10
            got += [(e, K) for e in np.linalg.eigvalsh(Hf)[:nlow]]
        else:
            op = spla.LinearOperator((E.dim, E.dim), matvec=E.matvec, dtype=E.dtype)
            got += [(e, K) for e in np.sort(spla.eigsh(op, k=nlow, which='SA', tol=1e-12)[0])]
    got.sort()
    t1 = time.time()
    H, conf, idx = full_h(E0.cl, nup=N // 2 + Stot)
    S2 = s2_op(N, conf, idx)
    t = Stot * (Stot + 1)
    ref = np.sort(spla.eigsh(H + 20 * (S2 - t * sp.identity(H.shape[0])), k=12, which='SA', tol=1e-12)[0])   # other S move up by >= 40
    assert ref[-1] < ref[0] + 40
    n = min(len(ref), 8)
    print(f'kagome {name} ({N} sites), S = {Stot}: SU(2) {time.time()-t0:.0f} s; lowest levels SU(2)  ', np.round([g[0] for g in got[:n]], 9))
    print(f'{"":30s} S_z ED, S = 0       ', np.round(ref[:n], 9), f'  max diff {np.abs(np.array([g[0] for g in got[:n]]) - ref[:n]).max():.1e}')
    print(f'{"":30s} dims per K: {[S.KagomeSU2(A1, A2, K=K, Stot=Stot).dim for K in range(E0.part.nk)][:12]}')
    return got[0][0]


def check_wigner():
    r = [abs(S.w3j(1, 1, 2, 1, -1, 0) - 1 / np.sqrt(6)), abs(S.w6j(2, 2, 2, 2, 2, 2) - 1 / 6), abs(S.w3j(2, 2, 0, 2, -2, 0) - 1 / np.sqrt(3))]
    worst = max(r)
    for j1, j2 in itertools.product(range(0, 9), repeat=2):          # 3j orthogonality
        for j3, j3p in itertools.product(range(abs(j1 - j2), j1 + j2 + 1, 2), repeat=2):
            for m3 in range(-min(j3, j3p), min(j3, j3p) + 1, 2):
                if (j3 - m3) % 2 or (j3p - m3) % 2:
                    continue
                t = sum(S.w3j(j1, j2, j3, m1, -m1 - m3, m3) * S.w3j(j1, j2, j3p, m1, -m1 - m3, m3) for m1 in range(-j1, j1 + 1, 2))
                worst = max(worst, abs(t - (1 / (j3 + 1) if j3 == j3p else 0)))
    for a, b, c, d in itertools.product(range(0, 7), repeat=4):          # 6j orthogonality
        for f, fp in itertools.product(range(0, 9), repeat=2):
            t = sum((x + 1) * (f + 1) * S.w6j(a, b, x, c, d, f) * S.w6j(a, b, x, c, d, fp) for x in range(0, 15))
            ok = triangle(a, d, f) and triangle(c, b, f)
            worst = max(worst, abs(t - (1.0 if (f == fp and ok) else 0.0)))
    print(f'Wigner symbols: known values and orthogonality, worst deviation {worst:.1e}')


triangle = S.triangle

if __name__ == '__main__':
    check_wigner()
    check12(0)
    check12(1)
    e0 = check_low('18b', (2, -2), (-2, -1))
    e1 = check_low('18b', (2, -2), (-2, -1), Stot=1)
    print(f'kagome 18b triplet gap {e1 - e0:.9f} (known 0.284567178)')
    if len(sys.argv) > 1:
        check_low('24', (1, 2), (-3, 2))
