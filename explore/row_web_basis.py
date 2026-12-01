#!/usr/bin/env python3
"""Route A, search 8: 'ring of rows' singlet basis (brute-force check on small tori).
An Lx x Ly torus is a ring of Ly rows, each a ring of Lx sites.  Row r is described by a total-spin multiplet
(S_r, k_r, alpha_r): spin, row momentum, and an index inside the (S, k) block (eigenvector of the row Hamiltonian).
The row spins S_1 .. S_Ly are coupled to a total singlet by a planar (non-crossing) web: a non-crossing perfect matching
of sum_r 2 S_r points on a circle, 2 S_r consecutive points per row, no arc inside a group, each group symmetrised.
Claims tested here by explicit vectors in the S_z = 0 space:
  1. the states form a basis of the singlet space (count and rank = Catalan(N/2));
  2. x-translation is diagonal (phase exp(i sum k_r)); y-translation and the row-reversal mirror act as phased permutations;
  3. the Heisenberg Hamiltonian has few non-zeros per column (rows: diagonal; vertical bonds: adjacent legs of the web).
Usage: row_web_basis.py Lx Ly [triangular]"""
import sys, math, itertools, json, time
import numpy as np, scipy.sparse as sp

Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); tri = len(sys.argv) > 3 and sys.argv[3] == 'triangular'
N = Lx*Ly; D = 1 << Lx; t00 = time.time()
rng = np.random.default_rng(7)
bit = lambda s, i: (s >> i) & 1

# ---- one row: multiplets |S, k, alpha; M>
Sp = np.zeros((D, D)); T = np.zeros((D, D)); Hrow = np.zeros((D, D))
for s in range(D):
    for i in range(Lx):
        if not bit(s, i):
            Sp[s | (1 << i), s] += 1
    t = 0
    for i in range(Lx):
        if bit(s, i):
            t |= 1 << ((i+1) % Lx)
    T[t, s] = 1
    for i in range(Lx if Lx > 2 else 1):
        j = (i+1) % Lx
        if bit(s, i) == bit(s, j):
            Hrow[s, s] += 0.25
        else:
            Hrow[s, s] -= 0.25; Hrow[s ^ ((1 << i) | (1 << j)), s] += 0.5
Sm = Sp.T
nup = np.array([bin(s).count('1') for s in range(D)])
c1, c2 = rng.standard_normal(2)
A = Hrow+c1*(T+T.T)/2+c2*(T-T.T)/(2j)                            # Hermitian, commutes with S; generic joint eigenvectors of H_row and T
rows = {}                                                        # a = 2S -> list of (k index, energy, array[(a+1), D]) with M index = number of lowered steps
for a in range(Lx % 2, Lx+1, 2):
    idx = np.nonzero(nup == (Lx+a)//2)[0]
    u, sv, vh = np.linalg.svd(Sp[:, idx])
    null = vh[np.sum(sv > 1e-9):].conj().T                       # highest-weight vectors (kernel of S+ in the S_z = S sector)
    if null.shape[1] == 0:
        continue
    Q = np.zeros((D, null.shape[1]), complex); Q[idx] = null
    w, v = np.linalg.eigh(Q.conj().T @ A @ Q)
    lst = []
    for c in range(v.shape[1]):
        hw = Q @ v[:, c]
        ph = np.vdot(hw, T @ hw); kq = int(round(np.angle(ph)/(2*math.pi/Lx))) % Lx
        assert abs(abs(ph)-1) < 1e-8
        arr = np.zeros((a+1, D), complex); arr[0] = hw; S = a/2
        for d in range(1, a+1):
            M = S-d+1
            arr[d] = Sm @ arr[d-1]/math.sqrt(S*(S+1)-M*(M-1))
        lst.append((kq, float(np.vdot(hw, Hrow @ hw).real), arr))
    rows[a] = lst
mult = {a: len(v) for a, v in rows.items()}

# ---- webs: non-crossing perfect matchings of sum(a) points, consecutive groups of sizes a_r, no arc inside a group
def matchings(pts, grp):
    if not pts:
        yield ()
        return
    p0 = pts[0]
    for j in range(1, len(pts), 2):
        if grp[pts[j]] == grp[p0]:
            continue
        for inner in matchings(pts[1:j], grp):
            for outer in matchings(pts[j+1:], grp):
                yield ((p0, pts[j]),)+inner+outer

def web_tensor(avec, match):
    """Components on |S_r, M_r> (index = number of down spins in group r)."""
    grp = [r for r, a in enumerate(avec) for _ in range(a)]
    Wt = np.zeros([a+1 for a in avec])
    for o in itertools.product((0, 1), repeat=len(match)):
        d = [0]*len(avec); sign = 1
        for (p, q), b in zip(match, o):
            d[grp[q] if b == 0 else grp[p]] += 1                # b = 0: p up, q down; b = 1: p down, q up (-)
            sign = -sign if b else sign
        Wt[tuple(d)] += sign
    for r, a in enumerate(avec):
        shape = [1]*len(avec); shape[r] = a+1
        Wt = Wt*np.array([1/math.sqrt(math.comb(a, d)) for d in range(a+1)]).reshape(shape)
    return Wt

# ---- the basis, as vectors on the S_z = 0 states of the torus (row r occupies bits Lx*(Ly-1-r) .. )
full = np.arange(1 << N, dtype=np.int64)
pc = np.zeros(1 << N, np.int64)
for b in range(N):
    pc += (full >> b) & 1
sz0 = full[pc == N//2]; del full, pc
letters = 'abcdefgh'[:Ly]; outs = 'ijklmnop'[:Ly]
expr = letters+','+','.join(l+o for l, o in zip(letters, outs))+'->'+outs
labels = []; cols = []
for avec in itertools.product(sorted(rows), repeat=Ly):
    if sum(avec) % 2:
        continue
    grp = [r for r, a in enumerate(avec) for _ in range(a)]
    webs = list(matchings(list(range(sum(avec))), grp))
    if not webs:
        continue
    tens = [web_tensor(avec, m) for m in webs]
    for choice in itertools.product(*[range(mult[a]) for a in avec]):
        arrs = [rows[a][c][2] for a, c in zip(avec, choice)]
        for wi, Wt in enumerate(tens):
            v = np.einsum(expr, Wt, *arrs, optimize=True).reshape(-1)[sz0]
            cols.append(v/np.linalg.norm(v)); labels.append((avec, tuple(rows[a][c][0] for a, c in zip(avec, choice)), choice, webs[wi]))
B = np.stack(cols, axis=1); del cols
nb = B.shape[1]; cat = math.comb(N, N//2)//(N//2+1)
LEAN = nb > 3000                                                 # large case: three legs, one web per spin triple, orthonormal basis
if LEAN:
    assert Ly == 3
    smp = rng.choice(nb, 300, replace=False); Gs = B[:, smp].conj().T @ B
    Gs[np.arange(300), smp] -= 1
    rank = nb if np.max(np.abs(Gs)) < 1e-9 else -1; sv = np.array([1.0, 1.0])
else:
    sv = np.linalg.svd(B, compute_uv=False)
    rank = int(np.sum(sv > 1e-9*sv[0]))
out = dict(Lx=Lx, Ly=Ly, N=N, lattice='triangular' if tri else 'square', row_multiplets={a/2: m for a, m in mult.items()},
           states=nb, catalan=cat, rank=rank, cond=float(sv[0]/sv[-1]), seconds_basis=time.time()-t00)
print('#', json.dumps(out), file=sys.stderr, flush=True)

# ---- Hamiltonian on S_z = 0
def site(x, r):
    return Lx*(Ly-1-(r % Ly))+(x % Lx)
bonds = set()
for r in range(Ly):
    for x in range(Lx):
        for (x2, r2) in [(x+1, r), (x, r+1)]+([(x+1, r+1)] if tri else []):
            i, j = site(x, r), site(x2, r2)
            if i != j:
                bonds.add((min(i, j), max(i, j)))
bonds = sorted(bonds)
diag = np.zeros(len(sz0)); rr, cc, vv = [], [], []
for (i, j) in bonds:
    anti = (((sz0 >> i) ^ (sz0 >> j)) & 1).astype(bool)
    diag += np.where(anti, -0.25, 0.25)
    c = np.nonzero(anti)[0]
    rr.append(np.searchsorted(sz0, sz0[c] ^ ((1 << i) | (1 << j)))); cc.append(c); vv.append(np.full(len(c), 0.5))
H = sp.coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(len(sz0),)*2).tocsr()+sp.diags(diag)

def perm_matrix(f):
    """Site permutation (x, r) -> f(x, r) as a permutation of the S_z = 0 states."""
    img = np.zeros_like(sz0)
    for r in range(Ly):
        for x in range(Lx):
            img |= ((sz0 >> site(x, r)) & 1) << site(*f(x, r))
    return np.searchsorted(sz0, img)

if rank == nb and LEAN:
    nzl = []; resid = 0.0; kinds = {}
    for c0 in range(0, nb, 400):
        HB = H @ B[:, c0:c0+400]; Cb = B.conj().T @ HB
        if c0 == 0:
            resid = float(np.max(np.abs(B @ Cb-HB)))
        Cb[np.abs(Cb) < 1e-9] = 0; nzl.append((Cb != 0).sum(axis=0))
    nz = np.concatenate(nzl)
    out.update(H_nnz_per_column_mean=float(nz.mean()), H_nnz_per_column_max=int(nz.max()), H_fill=float(nz.sum()/nb**2), residual=resid,
               sz_nnz_per_column=float(H.nnz/len(sz0)), sz_dim=len(sz0), bonds=len(bonds), seconds=time.time()-t00)
elif rank == nb:
    Binv = np.linalg.pinv(B)
    C = Binv @ (H @ B)
    resid = float(np.max(np.abs(B @ C-H @ B)))
    C[np.abs(C) < 1e-9] = 0
    nz = (C != 0).sum(axis=0)
    ev = np.sort(np.linalg.eigvals(C).real)
    # split the non-zeros: diagonal / same row labels (web only) / others
    def monomial(f):
        Gm = Binv @ B[np.argsort(perm_matrix(f))]                # (g psi)(s) = psi(g^-1 s)
        Gm[np.abs(Gm) < 1e-9] = 0
        per = (Gm != 0).sum(axis=0)
        return int(per.max()), float(np.max(np.abs(np.abs(Gm[Gm != 0])-1))) if per.max() == 1 else None
    out.update(H_nnz_per_column_mean=float(nz.mean()), H_nnz_per_column_max=int(nz.max()), H_fill=float(nz.sum()/nb**2),
               residual=resid, E0=float(ev[0]), E0_reference=float(sp.linalg.eigsh(H, k=1, which='SA')[0][0]),
               sz_nnz_per_column=float(H.nnz/len(sz0)), sz_dim=len(sz0), bonds=len(bonds),
               Tx_nnz_per_column=monomial(lambda x, r: (x+1, r)), Ty_nnz_per_column=monomial(lambda x, r: (x, r+1)),
               mirror_rows=monomial(lambda x, r: (x, -r)), mirror_x=monomial(lambda x, r: (-x, r)),
               seconds=time.time()-t00)
print(json.dumps(out), flush=True)
