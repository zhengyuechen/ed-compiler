#!/usr/bin/env python3
"""How much would momentum around the cylinder save in DMRG?  A count from exact ground states.

A matrix product state for a cylinder is cut between two rings; the states kept on the cut (the Schmidt states of the
left half) number D.  DMRG with S_z conservation splits them into S_z sectors; the costly contractions then scale as
the sum of (sector size)^3.  If the momentum k around the cylinder were a second conserved label on the bond, every S_z
sector would split into L_y momentum sectors.  This script takes the exact ground state of a small cylinder (L_x rings
of L_y spins 1/2, open ends, Heisenberg J1 [, J2 on the diagonals, or one diagonal for a triangular lattice]), computes
its Schmidt spectrum on the middle cut resolved by (S_z, k) of the left half, and prints, for several truncations,
  D            : number of Schmidt states kept (weight above the threshold)
  time gain    : sum_m D_m^3 / sum_{m,k} D_{m,k}^3     (what momentum would save on top of S_z; at most L_y^2)
  memory gain  : sum_m D_m^2 / sum_{m,k} D_{m,k}^2     (at most L_y)
Usage: schmidt_momentum.py Lx Ly [J2] [square|triangular]"""
import sys, itertools, math
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
kind = sys.argv[4] if len(sys.argv) > 4 else 'square'
N = Lx*Ly; site = lambda x, y: x*Ly + (y % Ly)
bonds = []
for x in range(Lx):
    for y in range(Ly):
        if Ly > 2 or y == 0:
            bonds.append((site(x, y), site(x, y+1), 1.0))
        if x+1 < Lx:
            bonds.append((site(x, y), site(x+1, y), 1.0))
            if kind == 'triangular':
                bonds.append((site(x, y), site(x+1, y+1), 1.0))
            elif J2:
                bonds.append((site(x, y), site(x+1, y+1), J2)); bonds.append((site(x, y), site(x+1, y-1), J2))
nup = N//2
states = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); states.sort()
n = len(states); diag = np.zeros(n); rows, cols, vals = [], [], []
for i, j, J in bonds:
    bi, bj = (states >> i) & 1, (states >> j) & 1
    diag += J*np.where(bi == bj, 0.25, -0.25)
    sel = np.nonzero(bi != bj)[0]; tgt = np.searchsorted(states, states[sel] ^ ((1 << i) | (1 << j)))
    rows.append(tgt); cols.append(sel); vals.append(np.full(len(sel), 0.5*J))
H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
E, V = sla.eigsh(H, k=2, which='SA', tol=1e-12); o = np.argsort(E); E = E[o]; psi = V[:, o[0]]
nl = (Lx//2)*Ly; mask = (1 << nl)-1; left, right = states & mask, states >> nl
shift = np.zeros(1 << nl, dtype=np.int64)                         # translation by one step around every ring of the left half
for c in range(1 << nl):
    t = 0
    for x in range(Lx//2):
        for y in range(Ly):
            if (c >> site(x, y)) & 1:
                t |= 1 << site(x, y+1)
    shift[c] = t
spec = []                                                          # (weight, n_left_up, k)
for m in range(max(0, nup-(N-nl)), min(nl, nup)+1):
    lc = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(nl), m)], dtype=np.int64); lc.sort()
    rc = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N-nl), nup-m)], dtype=np.int64); rc.sort()
    sel = np.nonzero(np.array([bin(int(v)).count('1') for v in left]) == m)[0] if n < 400000 else np.nonzero(((np.unpackbits(left.astype('>u8').view(np.uint8)).reshape(-1, 64).sum(1))) == m)[0]
    M = np.zeros((len(lc), len(rc))); M[np.searchsorted(lc, left[sel]), np.searchsorted(rc, right[sel])] = psi[sel]
    rho = M @ M.T
    T = np.zeros((len(lc), len(lc))); T[np.searchsorted(lc, shift[lc]), np.arange(len(lc))] = 1.0
    Tp = [np.eye(len(lc))]
    for t in range(1, Ly):
        Tp.append(T @ Tp[-1])
    for k in range(Ly):
        P = sum(np.exp(-2j*np.pi*k*t/Ly)*Tp[t] for t in range(Ly))/Ly
        w = np.linalg.eigvalsh(P.conj().T @ rho @ P)
        spec += [(float(x), m, k) for x in w if x > 1e-14]
spec.sort(reverse=True); tot = sum(s[0] for s in spec)
S = -sum(s[0]*math.log(s[0]) for s in spec)
print(f'{kind} cylinder {Lx} rings x {Ly} around, J2 = {J2}: {n} states, E0 = {E[0]:.8f}, gap to next level {E[1]-E[0]:.4f}; '
      f'Schmidt weights sum to {tot:.10f}, entanglement entropy of the middle cut {S:.4f}, {len(spec)} Schmidt states above 1e-14')
print('threshold   D   by S_z only: sum D_m^3 -> with k: sum D_mk^3 | time gain (max %d) | memory gain (max %d) | largest block before / after' % (Ly*Ly, Ly))
for eps in (1e-3, 1e-4, 1e-6, 1e-8, 1e-10):
    kept = [s for s in spec if s[0] > eps]
    Dm, Dmk = {}, {}
    for w, m, k in kept:
        Dm[m] = Dm.get(m, 0)+1; Dmk[(m, k)] = Dmk.get((m, k), 0)+1
    a3, b3 = sum(v**3 for v in Dm.values()), sum(v**3 for v in Dmk.values())
    a2, b2 = sum(v**2 for v in Dm.values()), sum(v**2 for v in Dmk.values())
    print(f'{eps:9.0e} {len(kept):4d}   {a3:12d} -> {b3:10d} | {a3/b3:6.1f} | {a2/b2:5.2f} | {max(Dm.values())} / {max(Dmk.values())}')
kc = {}
for w, m, k in spec:
    kc[k] = kc.get(k, 0)+w
print('weight by momentum of the left half:', {k: round(v, 6) for k, v in sorted(kc.items())})
