#!/usr/bin/env python3
"""Exact check of a certificate written by gapcert/local.py.  Standard library and numpy integer arrays only; it
imports nothing from the solver and uses no floating-point number in any step that the conclusion depends on.

    python gapcert/verify_local.py CERT.json [CERT2.json ...]

WHAT IS PROVED when this prints VERIFIED.  Let H = sum_<ij> S_i.S_j (spin 1/2, nearest neighbours) on a kagome torus
on which the nine sites of the patch below are distinct, E0 the lowest eigenvalue with total spin 0 and E1 the lowest
with total spin 1.  Then E1 - E0 < delta (the rational in the file).  For symmetry 'C1' the torus is arbitrary; for
'C2' also (inversion about a hexagon centre maps every lattice of periods to itself).

WHY.  rho = uniform mixture over the eigenvectors of H with eigenvalue E0 and total spin 0, restricted to the nine
sites.  rho is a real symmetric positive matrix of trace 1, and
 (a) for a real operator T on the triangle U that is a component of a rank-1 spin tensor, T rho T^T is supported on
     total spin 1, so  tr rho T^T [H, T] = tr rho T^T (H - E0) T >= (E1 - E0) tr rho T^T T.  The file gives integer
     combinations T_c = sum_a L[a][c] R_a of nine listed operators R_a; with their other two components
     [S^+, T], [S^-, T] this gives, if E1 - E0 >= delta, the inequality  tr rho W_gap >= 0;
 (b) for a real operator X on U that commutes with the total spin, X rho X^T is supported on total spin 0, so
     tr rho X^T [H, X] >= 0;
 (c) tr rho [H, Y] = 0 for every Y (rho commutes with H);
 (d) rho is invariant under the translations (and the inversion) of the torus, so P and its image g P g^-1 have the
     same expectation for every permutation operator P of patch sites whose image stays in the patch.
All commutators with H involve only bonds inside the patch because every neighbour of U is in the patch (checked).
The file combines (a)-(d) into one integer matrix K with tr rho K >= 0 under the assumption E1 - E0 >= delta.
This program rebuilds K from the lattice and the integers in the file and checks that K + K^T is negative definite
(all leading principal minors of -(K + K^T), by fraction-free elimination on integers, in every S_z sector).
Then tr rho K < 0: contradiction, hence E1 - E0 < delta.

Geometry.  Points are written in units of a1/2, a2/2 relative to a hexagon centre: p a1/2 + q a2/2 with integers p, q;
the lattice sites are the points with p, q not both even.  Cell (x, y), sublattice s: p = 2x + [s = 1] - 1,
q = 2y + [s = 2] - 1.  Nearest neighbours differ by one of (+-1, 0), (0, +-1), (1, -1), (-1, 1).  Lattice symmetries
used: (p, q) -> +-(p, q) + (2m, 2n)."""
import sys, json
import numpy as np

N = 9


def pq(site):
    x, y, s = site; return (2*x + (1 if s == 1 else 0) - 1, 2*y + (1 if s == 2 else 0) - 1)


def is_site(p, q):
    return not (p % 2 == 0 and q % 2 == 0)


def adjacent(a, b):
    return (b[0] - a[0], b[1] - a[1]) in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))


def check_patch(c):
    """Sites distinct lattice sites; bonds = all nearest-neighbour pairs among them; U has all four neighbours inside."""
    pts = [pq(tuple(s)) for s in c['patch']['sites']]; assert len(pts) == N and len(set(pts)) == N and all(is_site(*p) for p in pts)
    want = {(i, j) for i in range(N) for j in range(i + 1, N) if adjacent(pts[i], pts[j])}
    assert want == {(min(i, j), max(i, j)) for i, j in c['patch']['bonds']}, 'bond list is not the lattice restricted to the patch'
    U = c['patch']['interior']; assert U == [0, 1, 2]
    for i in U:
        nbrs = [(pts[i][0] + d[0], pts[i][1] + d[1]) for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))]
        nbrs = [x for x in nbrs if is_site(*x)]; assert len(nbrs) == 4 and all(x in pts for x in nbrs), 'a neighbour of U is outside the patch'
    return pts


def allowed_maps(pts, kind):
    """Partial maps patch -> patch of the lattice symmetries (p, q) -> sign (p, q) + (2m, 2n)."""
    signs = {'C1': (1,), 'C2': (1, -1)}[kind]; where = {p: i for i, p in enumerate(pts)}; maps = []
    for sg in signs:
        for m in range(-6, 7):
            for n in range(-6, 7):
                g = {i: where[(sg*p + 2*m, sg*q + 2*n)] for i, (p, q) in enumerate(pts) if (sg*p + 2*m, sg*q + 2*n) in where}
                if len(g) >= 2 and g not in maps: maps.append(g)
    return maps


def check_equality(d, maps):
    """perm_b is the image of perm_a under one allowed map: perm_a moves only sites of its domain, and
    perm_b[g(i)] = g(perm_a[i]) there, identity elsewhere."""
    pa, pb = d['perm_a'], d['perm_b']; assert sorted(pa) == list(range(N)) and sorted(pb) == list(range(N))
    supp = [i for i in range(N) if pa[i] != i]
    for g in maps:
        if all(i in g for i in supp):
            img = {g[i] for i in supp}
            if all(pb[g[i]] == g[pa[i]] for i in supp) and all(pb[j] == j for j in range(N) if j not in img): return True
    return False


# ---- integer operators on the 512-dimensional space: basis index sum_i b_i 2^(8-i), b = 1 up
IDX = np.arange(1 << N, dtype=np.int64)


def bit(i):
    return (IDX >> (N - 1 - i)) & 1


def perm_matrix(perm):
    img = np.zeros_like(IDX)
    for i in range(N):
        img |= bit(i) << (N - 1 - perm[i])
    P = np.zeros((1 << N, 1 << N), dtype=np.int64); P[img, IDX] = 1; return P


def swap_matrix(i, j):
    perm = list(range(N)); perm[i], perm[j] = j, i; return perm_matrix(perm)


def sz(i):
    return np.diag(2*bit(i) - 1).astype(np.int64)


def splus(i):
    M = np.zeros((1 << N, 1 << N), dtype=np.int64); src = IDX[bit(i) == 0]; M[src | (1 << (N - 1 - i)), src] = 1; return M


def comm(A, B):
    return A @ B - B @ A


def operators(c):
    """The nine listed spin-1 operators on U = sites 0, 1, 2 and the four scalars."""
    ident = np.eye(1 << N, dtype=np.int64); R = []
    for i in range(3): R.append(sz(i))
    for i, j in ((0, 1), (0, 2), (1, 2)): R.append(splus(i) @ splus(j).T - splus(i).T @ splus(j))
    for i in range(3):
        j, l = [x for x in range(3) if x != i]; R.append(sz(i) @ (2*swap_matrix(j, l) - ident))
    names = ['z0', 'z1', 'z2', 'A01', 'A02', 'A12', 'z0d12', 'z1d02', 'z2d01']
    assert [names[a] for a in c['ops']] == c['op_names']
    C = perm_matrix([1, 2, 0] + list(range(3, N))); X = [swap_matrix(0, 1), swap_matrix(0, 2), swap_matrix(1, 2), C - C.T]
    return [R[a] for a in c['ops']], X


def is_rank1(R, Sp):
    """R commutes with S^z and [S^+, [S^+, [S^+, R]]] = 0, [S^-, ...] = 0 with [S^-, [S^+, R]] = 2 R: a q = 0 component of spin rank 1."""
    Sm = Sp.T; Szt = comm(Sp, Sm)                                     # [S^+, S^-] = 2 S^z
    return not comm(Szt, R).any() and not comm(Sp, comm(Sp, comm(Sp, R))).any() and np.array_equal(comm(Sm, comm(Sp, R)), 2*R)


def positive_definite(M):
    """Exact test for a symmetric integer matrix (list of lists of Python ints): all leading principal minors > 0."""
    n = len(M); A = [row[:] for row in M]; prev = 1
    for k in range(n):
        if A[k][k] <= 0: return False                                 # A[k][k] is the k-th leading principal minor (Bareiss)
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = (A[i][j]*A[k][k] - aik*A[k][j])//prev
        prev = A[k][k]
    return True


def verify(path, log=print):
    c = json.load(open(path)); num, den = c['delta']; kind = c['symmetry']; q = c['denominator_log2']; assert den > 0 and kind in ('C1', 'C2')
    pts = check_patch(c); maps = allowed_maps(pts, kind)
    assert all(check_equality(d, maps) for d in c['equalities']), 'an equality is not the image of a lattice symmetry'
    ident = np.eye(1 << N, dtype=np.int64); H4 = sum(2*swap_matrix(i, j) - ident for i, j in c['patch']['bonds'])             # 4 H
    R, X = operators(c); k = len(R); Sp = sum(splus(i) for i in c['patch']['interior']); Sm = Sp.T
    Spall = sum(splus(i) for i in range(N)); assert all(is_rank1(r, Spall) for r in R), 'a listed operator is not a spin-1 component'
    assert all(not comm(Spall, x).any() and not comm(Spall.T, x).any() for x in X), 'a listed scalar does not commute with the total spin'
    LZ = [[int(v) for v in row] for row in c['LZ']]; LY = [[int(v) for v in row] for row in c['LY']]; assert len(LZ) == k and len(LY) == 4
    ZZ = [[sum(LZ[a][m]*LZ[b][m] for m in range(len(LZ[a]))) for b in range(k)] for a in range(k)]                     # L L^T: positive semidefinite
    YY = [[sum(LY[a][m]*LY[b][m] for m in range(len(LY[a]))) for b in range(4)] for a in range(4)]
    if c['level'] == 'site3': assert all(LZ[a][b] == 0 for a in range(k) for b in range(k) if a != b)                 # three separate one-site conditions
    comps = [(2, 0, R), (1, 1, [comm(Sp, r) for r in R]), (1, -1, [comm(Sm, r) for r in R])]                         # 2 R^T.. + [S+,R]^T.. + [S-,R]^T..
    pc = sum(bit(i) for i in range(N)); ok = True; dims = []
    for nup in range(N + 1):
        sec = IDX[pc == nup]; d = len(sec); Hs = H4[np.ix_(sec, sec)]; K = np.zeros((d, d), dtype=object)
        WF = [[np.zeros((d, d), dtype=np.int64) for _ in range(k)] for _ in range(k)]; WG = [[np.zeros((d, d), dtype=np.int64) for _ in range(k)] for _ in range(k)]
        for wgt, shift, comp in comps:                                # the component maps this sector into the one with nup + shift
            if not 0 <= nup + shift <= N: continue
            tgt = IDX[pc == nup + shift]; Ht = H4[np.ix_(tgt, tgt)]; Rb = [r[np.ix_(tgt, sec)] for r in comp]; Cb = [Ht @ r - r @ Hs for r in Rb]
            for a in range(k):
                for b in range(k):
                    WF[a][b] += wgt*(Rb[a].T @ Cb[b]); WG[a][b] += wgt*(Rb[a].T @ Rb[b])
        for a in range(k):
            for b in range(k):
                if ZZ[a][b]: K += ZZ[a][b]*(den*WF[a][b].astype(object) - 4*num*WG[a][b].astype(object))           # 24 den 4^q x gap term
        Xs = [x[np.ix_(sec, sec)] for x in X]; CX = [Hs @ x - x @ Hs for x in Xs]
        for a in range(4):
            for b in range(4):
                if YY[a][b]: K += (6*den*YY[a][b])*(Xs[a].T @ CX[b]).astype(object)                                # singlet term
        for mu, dsc in zip(c['mu'], c['equalities']):
            Pa = perm_matrix(dsc['perm_a'])[np.ix_(sec, sec)]; Pb = perm_matrix(dsc['perm_b'])[np.ix_(sec, sec)]
            K += (24*den*int(mu))*((Pa + Pa.T) - (Pb + Pb.T)).astype(object)                                       # symmetry equalities
        K += (6*den*int(c['nu']))*CX[3].astype(object)                                                           # stationarity: [H, C - C^-1]
        Mneg = [[-(int(K[i, j]) + int(K[j, i])) for j in range(d)] for i in range(d)]
        good = positive_definite(Mneg); ok = ok and good; dims.append(d)
        if not good: log(f'  S_z sector with {nup} up spins (dimension {d}): -(K + K^T) is NOT positive definite')
    verdict = 'VERIFIED' if ok else 'REJECTED'
    log(f'{verdict}: E_min(S=1) - E_min(S=0) < {num}/{den} = {num/den:.6f} J; symmetry {kind}, operators {c["op_names"]}, {len(c["equalities"])} equalities; sectors {dims}; file {path}')
    return ok


if __name__ == '__main__':
    res = [verify(p) for p in sys.argv[1:]]; sys.exit(0 if all(res) else 1)
