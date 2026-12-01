#!/usr/bin/env python3
"""Is the lowest triplet of a kagome torus dark to every one- and two-site spin-1 source by symmetry alone?
(Counts for the space group and for the full automorphism group of the bond graph, which can be larger.)

Model H = sum_<ij> S_i.S_j (J = 1) on the torus edc_lattices.LatticeCluster('kagome', A1, A2), full S_z bases (N <= 26 or so).
  1. |0> = lowest S_z = 0 state, |t> = lowest S_z = 1 state (S = 1 is checked against the lowest S_z = 2 level), both by eigsh.
  2. Space group G = translations x the point operations that map the torus onto itself; relative character
     chi(g) = <t|P_g|t> / <0|P_g|0> (both levels non-degenerate: |chi| = 1 is checked).
  3. Every spin-1 operator on at most two sites, raising component: S+_j and (S_i x S_j)+ = i (Sz_i S+_j - S+_i Sz_j)
     (the rank-2 part of two spins only connects S = 0 to S = 2).  Amplitudes A_j = <t|S+_j|0>, B_ij = <t|(S_i x S_j)+|0>.
  4. Symmetry count: the number of independent operators in span{S_j} + span{S_i x S_j} that transform with chi, minus the total
     spin when chi is trivial (S_tot annihilates singlets):  n = <chi, chi_V1> + <chi, chi_V2> - [chi trivial], with chi_V1(g) the
     number of fixed sites and chi_V2(g) = (pairs fixed pointwise) - (pairs swapped).  n = 0 means darkness forced by symmetry.
    python dark_triplet.py A1x,A1y,A2x,A2y out.json"""
import sys, os, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import edc_lattices as L_

t00 = time.time()


def log(*a):
    print(f'[{time.time()-t00:7.1f} s]', *a, flush=True)


v = [int(x) for x in sys.argv[1].split(',')]; out = sys.argv[2]
cl = L_.LatticeCluster('kagome', (v[0], v[1]), (v[2], v[3])); N = cl.N
bonds = sorted(cl.bonds(1)); log(f'torus A1={v[:2]} A2={v[2:]}: N = {N}, {len(bonds)} bonds')
assert len(bonds) == 2*N


def basis(nup):
    st = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); st.sort(); return st


def hamiltonian(st):
    n = len(st); rows = [np.arange(n)]; cols = [np.arange(n)]; diag = np.zeros(n); vals = []
    for a, b in bonds:
        ba = (st >> a) & 1; bb = (st >> b) & 1; same = ba == bb
        diag += np.where(same, 0.25, -0.25)
        idx = np.nonzero(~same)[0]; fl = st[idx] ^ ((1 << a) | (1 << b)); j = np.searchsorted(st, fl)
        rows.append(idx); cols.append(j); vals.append(np.full(len(idx), 0.5))
    data = np.concatenate([diag] + vals)
    return sp.csr_matrix((data, (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def lowest(st, k):
    H = hamiltonian(st); E, V = eigsh(H, k=k, which='SA', tol=1e-13, ncv=max(4*k, 24))
    o = np.argsort(E); return E[o], V[:, o], H


nh = N//2
B0 = basis(nh); log(f'S_z = 0 basis {len(B0)}'); E0s, V0, H0 = lowest(B0, 3)
B1 = basis(nh + 1); log(f'S_z = 1 basis {len(B1)}'); E1s, V1, H1 = lowest(B1, 3)
B2 = basis(nh + 2); E2s, _, _ = lowest(B2, 1)
psi0 = V0[:, 0]; psit = V1[:, 0]
res0 = float(np.linalg.norm(H0 @ psi0 - E0s[0]*psi0)); rest = float(np.linalg.norm(H1 @ psit - E1s[0]*psit))
log(f'E0 = {E0s[0]:.12f} (next S_z=0 {E0s[1]:.12f}), E_t = {E1s[0]:.12f} (next S_z=1 {E1s[1]:.12f}), lowest S_z=2 {E2s[0]:.12f}')
gap = E1s[0] - E0s[0]; log(f'triplet gap {gap:.12f}; residuals {res0:.1e} {rest:.1e}')
assert E2s[0] > E1s[0] + 1e-8, 'lowest S_z = 1 level is not S = 1'
assert E0s[1] - E0s[0] > 1e-8 and E1s[1] - E1s[0] > 1e-8, 'degenerate level: the relative-character test needs non-degenerate levels'

# ---------------------------------------------------------------- space group
T = []
for j in range(cl.m):
    for i in range(cl.n1):
        p = np.arange(N)
        for _ in range(j): p = np.asarray(cl.ty)[p]
        for _ in range(i): p = np.asarray(cl.tx)[p]
        T.append(p)
P = {'E': np.arange(N)}
for name in cl.point_ops():
    try:
        P[name] = np.asarray(cl.point_perm(name))
    except ValueError:
        pass
G = {}
for pn, pp in P.items():
    for ti, tt in enumerate(T):
        g = tt[pp]                                                    # site i -> g[i]
        G.setdefault(tuple(g), (pn, ti))
G = [np.array(g) for g in G]
bset = set(bonds)
for g in G:
    assert all(tuple(sorted((int(g[a]), int(g[b])))) in bset for a, b in bonds)
log(f'space group: {len(T)} translations x {len(P)} point operations = {len(G)} elements, all preserve the bonds')


def automorphisms():
    """All permutations of the sites that map the bond graph onto itself (backtracking in BFS order)."""
    adj = [set() for _ in range(N)]
    for a, b in bonds:
        adj[a].add(b); adj[b].add(a)
    order = [0]; seen = {0}
    for u in order:
        for w in sorted(adj[u]):
            if w not in seen: seen.add(w); order.append(w)
    found = []; f = {}; used = set()

    def ok(vtx, img):
        for u, fu in f.items():
            if (u in adj[vtx]) != (fu in adj[img]):
                return False
        return True

    def rec(k):
        if k == N:
            found.append(np.array([f[i] for i in range(N)])); return
        vtx = order[k]
        for img in range(N):
            if img not in used and ok(vtx, img):
                f[vtx] = img; used.add(img); rec(k + 1); del f[vtx]; used.discard(img)
    rec(0)
    return found


A_all = automorphisms(); spaceset = {tuple(g) for g in G}
hidden = [g for g in A_all if tuple(g) not in spaceset]
log(f'graph automorphisms: {len(A_all)} ({len(hidden)} not in the space group)')


def permute(st, g):
    new = np.zeros_like(st)
    for i in range(N):
        new |= ((st >> i) & 1) << int(g[i])
    return new


def expect_perm(st, psi, g):
    j = np.searchsorted(st, permute(st, g)); return float(psi[j] @ psi)        # <psi|P_g|psi> for real psi


def rel_chars(group):
    out = []
    for g in group:
        c0 = expect_perm(B0, psi0, g); ct = expect_perm(B1, psit, g); out.append(ct/c0)
        assert abs(abs(c0) - 1) < 1e-8 and abs(abs(ct) - 1) < 1e-8, (c0, ct)
    return np.array(out)


chi = rel_chars(G); trivial = bool(np.all(np.abs(chi - 1) < 1e-8))
log(f'relative character (space group): trivial = {trivial}; values {sorted(set(np.round(chi, 6)))}')
chiA = rel_chars(A_all); trivialA = bool(np.all(np.abs(chiA - 1) < 1e-8))
log(f'relative character (all {len(A_all)} automorphisms): trivial = {trivialA}; values {sorted(set(np.round(chiA, 6)))}')

# ---------------------------------------------------------------- symmetry count
def chi_V1(g): return int(np.sum(g == np.arange(N)))


def chi_V2(g):
    c = 0
    for a in range(N):
        for b in range(a + 1, N):
            ga, gb = int(g[a]), int(g[b])
            if ga == a and gb == b: c += 1
            elif ga == b and gb == a: c -= 1
    return c


def count(group, ch, triv):
    a = float(np.mean([ch[k]*chi_V1(g) for k, g in enumerate(group)])); b = float(np.mean([ch[k]*chi_V2(g) for k, g in enumerate(group)]))
    return a, b, a + b - (1 if triv else 0)


n1, n2, n_eff = count(G, chi, trivial)
log(f'symmetry count (space group, {len(G)}): one-site {n1:.6f}, two-site cross {n2:.6f}, minus S_tot {int(trivial)} -> {n_eff:.6f} allowed')
m1, m2, m_eff = count(A_all, chiA, trivialA)
log(f'symmetry count (automorphisms, {len(A_all)}): one-site {m1:.6f}, two-site cross {m2:.6f}, minus S_tot {int(trivialA)} -> {m_eff:.6f} allowed')
# orbits of sites and of pairs under the automorphisms (sublattices, pair classes)
site_orbits = len({frozenset(int(g[i]) for g in A_all) for i in range(N)})
log(f'site orbits: space group {len({frozenset(int(g[i]) for g in G) for i in range(N)})}, automorphisms {site_orbits}')

# ---------------------------------------------------------------- amplitudes
up = lambda st, j: ((st >> j) & 1).astype(bool)                               # bit 1 = up
W = np.zeros((N, len(B1)))                                                    # W[j] = S+_j |0> in the S_z = 1 basis
for j in range(N):
    m = ~up(B0, j); idx = np.searchsorted(B1, B0[m] | (1 << j)); W[j, idx] = psi0[m]
Z = np.array([np.where(up(B1, i), 0.5, -0.5) for i in range(N)])            # Sz_i on the S_z = 1 basis
A = W @ psit                                                                  # <t|S+_j|0>
M = (Z*psit[None, :]) @ W.T                                                   # M[i, j] = <t|Sz_i S+_j|0>
Bc = 1j*(M - M.T)                                                             # <t|(S_i x S_j)+|0>
iu = np.triu_indices(N, 1); Bv = Bc[iu]
amax = float(np.max(np.abs(A))); bmax = float(np.max(np.abs(Bv)))
log(f'max |<t|S+_j|0>| = {amax:.3e}, max |<t|(S_i x S_j)+|0>| = {bmax:.3e} (scale: ||S+_j|0>|| = {np.sqrt(0.5):.3f})')
top = sorted(((float(abs(Bv[k])), int(iu[0][k]), int(iu[1][k])) for k in range(len(Bv))), reverse=True)[:6]
json.dump(dict(torus=dict(A1=v[:2], A2=v[2:], N=N), E0=float(E0s[0]), E_t=float(E1s[0]), gap=float(gap), next_Sz0=float(E0s[1]),
               next_Sz1=float(E1s[1]), lowest_Sz2=float(E2s[0]), residuals=[res0, rest], group_order=len(G), point_ops=sorted(P),
               relative_character_trivial=trivial, relative_character=sorted(set(np.round(chi, 9).tolist())),
               count_one_site=n1, count_two_site_cross=n2, count_allowed=n_eff, automorphisms=len(A_all), hidden=len(hidden),
               aut_character_trivial=trivialA, aut_count_one_site=m1, aut_count_two_site_cross=m2, aut_count_allowed=m_eff, max_site=amax, max_cross=bmax,
               largest_cross=top, seconds=time.time()-t00), open(out, 'w'), indent=1)
log('done')
