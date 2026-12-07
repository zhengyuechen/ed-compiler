#!/usr/bin/env python3
"""gapcert.local — upper bounds on the triplet gap that hold on every large enough torus, from a nine-site patch.

Model: H = J sum_<ij> S_i.S_j, spin 1/2, kagome, J = 1.  On a torus let rho be the uniform mixture over the lowest
level with total spin 0 (energy E0) and Delta_t = E_min(S=1) - E0.  Restricted to nine sites (an up triangle U and
the three down triangles at its corners) rho is real, SU(2)-invariant, invariant under the lattice symmetries of the
torus, and satisfies, for real operators supported on U (whose commutator with H stays inside the patch):
    <[H, X]> = 0                                              stationarity
    M_ab = <X_a^T [H, X_b]> >= 0        X scalar              nothing with spin 0 lies below E0
    F_ab - Delta G_ab >= 0              R spin 1, Delta <= Delta_t,   F_ab = <R_a^T [H, R_b]>, G_ab = <R_a^T R_b>.
If no density matrix on nine spins passes all of this at Delta = delta, then Delta_t < delta on every torus on which
the nine sites are distinct.  The search for the multipliers that prove it is a small linear matrix inequality
(about 90 unknowns) solved with gapcert.ipm.solve_lmi; the multipliers are written as integers and checked in exact
arithmetic by verify_local.py, which shares no code with this file.

Exact diagonalisation goes through the engine: edc.Engine compiles the product H v and lists the basis states.

    python gapcert/local.py validate OUT.json                 exact 12- and 18-site states pass every condition
    python gapcert/local.py ceilings p,q,r,s OUT.json [gpu] [seven]   best bound each operator set can give with the exact state
    python gapcert/local.py scan OUT.json [gpu]               threshold of every symmetry assumption x operator level
    python gapcert/local.py regions p,q,r,s OUT.json [gpu] [family=hexagon|triangles|both]   exploration: best bound of nested regions
(gpu: exact diagonalisation through edc.ed.gpu.GPUEngine, the relaxation through ipm.solve_lmi with CuPy)
    python gapcert/local.py cert KIND LEVEL DELTA OUT.json    integer multipliers for 'Delta_t < DELTA' (DELTA = p/q)

Symmetry assumption KIND: C1 = translations (every torus); C2 = + inversion (every torus); C6, C6v = tori with the
sixfold axis / all symmetries of the plane.  Operator LEVEL: site3 (sigma^z on each site of U, three separate
conditions), z3 (their 3 x 3 matrix), pair (+ A_ij = sigma^+_i sigma^-_j - sigma^-_i sigma^+_j), tri (all nine
spin-1 operators of U: + sigma^z_i (sigma_j . sigma_k)).

Conventions: site i of n is tensor axis i, basis index sum_i b_i 2^(n-1-i), b = 1 up.  All matrices real."""
import os, sys, json, time, itertools
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (ROOT, os.path.join(ROOT, 'explore', 'kagome_gap', 'torus')):
    if d not in sys.path: sys.path.insert(0, d)

Z1 = np.array([[-1, 0], [0, 1]]); SP1 = np.array([[0, 0], [1, 0]]); SM1 = SP1.T          # one site: index 0 = down, 1 = up


# ---------------------------------------------------------------------------------------------------------------------
# small dense operators (n <= 9) and index maps
def bit(idx, n, i):
    """Occupation (1 = up) of site i in the basis indices idx."""
    return (idx >> (n - 1 - i)) & 1


def popcount(n):
    """Number of up spins of every basis index of n sites."""
    idx = np.arange(1 << n); return sum(bit(idx, n, i) for i in range(n))


def swap_index(n, i, j):
    """Image of every basis index under the exchange of sites i and j."""
    idx = np.arange(1 << n); d = bit(idx, n, i) ^ bit(idx, n, j)
    return idx ^ ((d << (n - 1 - i)) | (d << (n - 1 - j)))


def perm_op(n, perm):
    """Dense integer matrix of the site permutation: the spin on site i moves to site perm[i]."""
    idx = np.arange(1 << n); img = np.zeros_like(idx)
    for i in range(n):
        img |= bit(idx, n, i) << (n - 1 - perm[i])
    P = np.zeros((1 << n, 1 << n), dtype=np.int64); P[img, idx] = 1
    return P


def exchange(n, i, j):
    """Dense integer matrix of P_ij."""
    P = np.zeros((1 << n, 1 << n), dtype=np.int64); P[swap_index(n, i, j), np.arange(1 << n)] = 1
    return P


def site_op(n, i, m):
    """One-site matrix m on site i (dense integer)."""
    return np.kron(np.kron(np.eye(1 << i, dtype=np.int64), m), np.eye(1 << (n - 1 - i), dtype=np.int64))


def heis4(n, bonds):
    """4 H = sum over bonds of sigma_i . sigma_j = 2 P_ij - 1 (dense integer; n <= 9)."""
    H = np.zeros((1 << n, 1 << n), dtype=np.int64)
    for i, j in bonds:
        H += 2*exchange(n, i, j) - np.eye(1 << n, dtype=np.int64)
    return H


def total_spin(n, sites=None):
    """S^+, S^- (sum of sigma^+, sigma^-) and 2 S^z of the listed sites (dense integer)."""
    sites = range(n) if sites is None else sites
    return sum(site_op(n, i, SP1) for i in sites), sum(site_op(n, i, SM1) for i in sites), sum(site_op(n, i, Z1) for i in sites)


def triangle_vector_ops():
    """The nine real spin-1 (m = 0) operators of three sites as integer 8 x 8 matrices, with names."""
    ops, names = [], []
    for i in range(3):
        ops.append(site_op(3, i, Z1)); names.append(f'z{i}')
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ops.append(site_op(3, i, SP1) @ site_op(3, j, SM1) - site_op(3, i, SM1) @ site_op(3, j, SP1)); names.append(f'A{i}{j}')
    for i in range(3):
        j, l = [x for x in range(3) if x != i]
        ops.append(site_op(3, i, Z1) @ (2*exchange(3, j, l) - np.eye(8, dtype=np.int64))); names.append(f'z{i}d{j}{l}')
    return ops, names


def rank_basis(k, J):
    """Orthonormal basis of the real S_z-conserving k-site operators of spin rank J (their m = 0 components)."""
    sp_, sm_, z2 = [m.astype(float) for m in total_spin(k)]; sx = (sp_ + sm_)/2; yr = (sp_ - sm_)/2; sz = z2/2   # S^y = -i yr
    pc = popcount(k); units = [(a, b) for a in range(1 << k) for b in range(1 << k) if pc[a] == pc[b]]; d = len(units)
    ad = lambda S, M: S @ M - M @ S; C = np.zeros((d, d))
    for c, (a, b) in enumerate(units):
        E = np.zeros((1 << k, 1 << k)); E[a, b] = 1.0; R = ad(sx, ad(sx, E)) - ad(yr, ad(yr, E)) + ad(sz, ad(sz, E))
        C[:, c] = [R[a2, b2] for a2, b2 in units]
    w, v = np.linalg.eigh((C + C.T)/2); out = []
    for s in np.nonzero(np.abs(w - J*(J + 1)) < 1e-8)[0]:
        M = np.zeros((1 << k, 1 << k))
        for c, (a, b) in enumerate(units):
            M[a, b] = v[c, s]
        out.append(M)
    return out


def gen_min(F, G, tol=1e-10):
    """Smallest generalised eigenvalue of F c = lambda G c on the range of G, and the rank of G."""
    F = (F + F.T)/2; G = (G + G.T)/2; w, v = np.linalg.eigh(G); keep = w > tol*max(w.max(), 1e-300)
    W = v[:, keep]/np.sqrt(w[keep])
    return float(np.linalg.eigvalsh(W.T @ F @ W)[0]), int(keep.sum())


# ---------------------------------------------------------------------------------------------------------------------
# exact diagonalisation through the engine
class _SectorOp:
    """One S_z sector of an engine (edc.Engine on the CPU, edc.ed.gpu.GPUEngine on the GPU) in the interface of the engine's
    generic Lanczos (edc.hubbard.sym.lanczos / ground_state_vector): xp, dim, real, matvec(x, y, accumulate).
    defl: (vector, shift) pairs added as shift |v><v|, to find the lowest states one after another."""
    real = True

    def __init__(self, e, device):
        self.e, self.dim = e, e.dim
        if device == 'gpu':
            import cupy as cp
            self.xp = cp
        else:
            self.xp = np
        self.t = self.xp.empty(self.dim); self.defl = []; self._lanczos = None

    def matvec(self, x, y, accumulate=False):
        self.e.matvec(x, self.t)                                         # both engines write H x into their second argument
        if accumulate:
            y += self.t
        else:
            y[...] = self.t
        for v, s in self.defl:
            y += (s*float(self.xp.dot(v, x)))*v
        return y


class _FuncOp:
    """A function x -> A x on vectors of length dim in the same interface (matrix-free problems of this module)."""
    real = True

    def __init__(self, xp, dim, f):
        self.xp, self.dim, self.f, self._lanczos = xp, dim, f, None

    def matvec(self, x, y, accumulate=False):
        r = self.f(x)
        if accumulate:
            y += r
        else:
            y[...] = r
        return y


def lanczos_vector(op, seed=42, tol=1e-12, maxit=6000, refine=3, rtol=1e-10, res_max=1e-9):
    """The engine's Lanczos (edc.hubbard.sym.lanczos, residual stop rtol) and refined vector (ground_state_vector) on
    one operator.  Raises unless the run's own record is there (seed), it ended before maxit, and the residual of the
    vector is below res_max max(1, |E|).  Returns vector, energy, residual, steps."""
    import edc.hubbard.sym as hs
    op._lanczos = None                                                   # a record of an earlier run must never be replayed
    E, it, _ = hs.lanczos(op, tol=tol, maxit=maxit, seed=seed, rtol=rtol)
    L = op._lanczos
    if L is None or ('dense' not in L and (L.get('seed') != seed or it >= maxit)):
        raise RuntimeError(f'Lanczos from seed {seed} did not converge ({it} steps)')
    psi, Er, res = hs.ground_state_vector(op, refine=refine)
    if not res < res_max*max(1.0, abs(Er)):
        raise RuntimeError(f'seed {seed}: residual {res:.1e} of the refined vector')
    return psi, float(Er), float(res), int(it)


class EngineH:
    """H = sum_bonds w S_i.S_j on n sites through the engine: one compiled product per S_z sector.
    device='cpu': edc.Engine (C/OpenMP); device='gpu': edc.ed.gpu.GPUEngine (CUDA through CuPy, same generated structure).
    Lanczos, vectors and refinement: the engine's edc.hubbard.sym.lanczos / ground_state_vector through _SectorOp.
    State -> index: the engine's Lin tables, JA[t >> LA] + JB[t & low]."""

    def __init__(self, n, bonds, device='cpu'):
        self.n = n; self.bonds = [(int(b[0]), int(b[1]), float(b[2]) if len(b) > 2 else 1.0) for b in bonds]; self.device = device
        self.eng, self.st, self.lin, self.ops, self._linx = {}, {}, {}, {}, {}

    def sector(self, nup):
        """(engine, full-space index of every basis state of the engine, or None above 26 sites) for nup up spins."""
        if nup not in self.eng:
            import edc
            m = edc.SpinHalfModel(self.n)
            for i, j, w in self.bonds:
                m.heisenberg(i, j, w)
            if self.device == 'gpu':
                import edc.ed.gpu as edc_gpu
                e = edc_gpu.GPUEngine(m, nup); c = e.cpu
            else:
                e = edc.Engine(m, nup); c = e
            st = c.st.astype(np.int64); LA = c.L//2; ja = c.ja.astype(np.int64); jb = c.jb.astype(np.int64)
            k = np.arange(len(st)) if len(st) <= 1 << 22 else np.random.default_rng(0).integers(0, len(st), 1 << 20)
            if not np.array_equal(ja[st[k] >> LA] + jb[st[k] & ((1 << LA) - 1)], k):
                raise RuntimeError('Lin tables and basis list disagree')
            self.st[nup] = st; self.lin[nup] = (ja, jb, LA); idx = None   # engine: bit i = site i
            if self.n <= 26:                                              # index in the full space (this module's convention)
                idx = np.zeros(e.dim, dtype=np.int64)
                for i in range(self.n):
                    idx |= ((st >> i) & 1) << (self.n - 1 - i)
            self.eng[nup] = (e, idx)
        return self.eng[nup]

    def op(self, nup):
        if nup not in self.ops:
            self.ops[nup] = _SectorOp(self.sector(nup)[0], self.device)
        return self.ops[nup]

    def index(self, nup, codes, xp=np):
        """Positions of the states `codes` (bit i = site i, all with nup up spins) in the engine's vector of that sector."""
        self.sector(nup); key = (nup, xp.__name__)
        if key not in self._linx:
            ja, jb, LA = self.lin[nup]; self._linx[key] = (xp.asarray(ja), xp.asarray(jb), LA)
        ja, jb, LA = self._linx[key]
        return ja[codes >> LA] + jb[codes & ((1 << LA) - 1)]

    def _mv(self, e, x):
        """One product of a sector engine on a host vector."""
        if self.device == 'gpu':
            import cupy as cp
            xd = cp.asarray(np.ascontiguousarray(x, dtype=np.float64)); yd = cp.empty_like(xd); e.matvec(xd, yd); return cp.asnumpy(yd)
        return e.matvec(np.ascontiguousarray(x, dtype=np.float64).reshape(-1)).copy()

    def level(self, nup, seeds=(42, 7, 3, 11, 19), max_dim=4):
        """The whole lowest level of a sector: every start gives (lanczos_vector) the projection of the start onto the
        level; starts are added until a new vector lies in the span of the earlier ones (the engine's check for a level
        degenerate inside a block: a second run from another seed).  Returns E, orthonormal basis (sector vectors on
        the engine's device, one column per state), record."""
        op = self.op(nup); xp = op.xp; vecs, rec = [], []
        for sd in seeds:
            psi, Er, res, it = lanczos_vector(op, sd); rec.append(dict(seed=sd, steps=it, E=Er, residual=res)); vecs.append(psi)
            Gm = xp.stack(vecs) @ xp.stack(vecs).T; Gm = Gm.get() if hasattr(Gm, 'get') else Gm; g = np.linalg.eigvalsh(Gm)
            if len(vecs) > 1 and g[0] < 1e-8: break                       # the new start added nothing: the span is the level
            if len(vecs) > max_dim: raise RuntimeError('level larger than max_dim')
        if max(abs(r['E'] - rec[0]['E']) for r in rec) > 1e-9: raise RuntimeError(f'starts ended in different levels: {rec}')
        w, U = np.linalg.eigh(Gm); keep = w > 1e-6*w.max(); W = U[:, keep]/np.sqrt(w[keep])
        V = xp.stack(vecs).T @ xp.asarray(W); del vecs; HV = xp.empty_like(V); y = xp.empty(V.shape[0])
        for c in range(V.shape[1]):
            op.matvec(xp.ascontiguousarray(V[:, c]), y); HV[:, c] = y
        Hp = V.T @ HV; Hp = Hp.get() if hasattr(Hp, 'get') else Hp; res = [float(xp.linalg.norm(HV[:, c] - Hp[c, c]*V[:, c])) for c in range(V.shape[1])]; del HV
        return float(np.mean(np.diag(Hp))), V, dict(starts=rec, gram_eigenvalues=g.tolist(), projected_H=Hp.tolist(), residuals=res)

    def ground(self, nup, seeds=(42, 7)):
        """Lowest state of a sector expected to be non-degenerate: lanczos_vector from two starts.  Returns E, vector
        (sector, engine's device), None, |overlap of the two vectors|, residual."""
        op = self.op(nup); xp = op.xp; out = [lanczos_vector(op, sd) for sd in seeds]
        ov = abs(float(xp.dot(out[0][0], out[1][0])))
        return out[0][1], out[0][0], None, ov, out[0][2]

    def lowest(self, nup, k=2):
        """Lowest k states of a sector one after another (each found states shifted up by deflation), as full-space
        vectors (n <= 26).  Returns energies and vectors (columns)."""
        op = self.op(nup); xp = op.xp; e, idx = self.sector(nup); vecs, Es = [], []
        try:
            for j in range(min(k, e.dim)):
                op.defl = [(v, 100.0) for v in vecs]; psi, Er, res, it = lanczos_vector(op, 42 + j); vecs.append(psi); Es.append(Er)
        finally:
            op.defl = []
        V = xp.stack(vecs).T; V = V.get() if hasattr(V, 'get') else V; o = np.argsort(Es)
        full = np.zeros((1 << self.n, len(Es))); full[idx] = V[:, o]
        return np.array(Es)[o], full

    def dense(self, nup):
        """H in one sector as a dense matrix in the full-space ordering of that sector (small sectors only)."""
        sec = np.array(sorted(sum(1 << (self.n - 1 - i) for i in c) for c in itertools.combinations(range(self.n), nup)), dtype=np.int64)
        pos = {int(s): c for c, s in enumerate(sec)}; H = np.zeros((len(sec), len(sec)))
        for i, j, w in self.bonds:
            sw = swap_index(self.n, i, j)[sec]; H[[pos[int(s)] for s in sw], np.arange(len(sec))] += 0.5*w; H[np.arange(len(sec)), np.arange(len(sec))] -= 0.25*w
        return H, sec

    def apply(self, V):
        """H on the columns of V (full space, any S_z content, n <= 26).  Sectors below 64 states use the dense matrix."""
        from math import comb
        V = V.reshape(1 << self.n, -1); out = np.zeros_like(V)
        for nup in range(self.n + 1):
            if comb(self.n, nup) < 64:
                H, sec = self.dense(nup)
                if np.any(V[sec]): out[sec] = H @ V[sec]
                continue
            e, idx = self.sector(nup); Vs = V[idx]
            if not np.any(Vs): continue
            for c in range(V.shape[1]):
                if np.any(Vs[:, c]): out[idx, c] = self._mv(e, Vs[:, c])
        return out


def casimir(vec, n, xp=np, chunk=1 << 24):
    """<S_tot^2> = |S^+ psi|^2 + <S_z^2 + S_z> of a full-space vector, in chunks of the index range (numpy or cupy)."""
    v = xp.asarray(vec); up = xp.zeros_like(v); acc = 0.0
    for a in range(0, 1 << n, chunk):
        idx = xp.arange(a, min(a + chunk, 1 << n), dtype=xp.int64); vc = v[a:a + len(idx)]; sz = xp.zeros(len(idx))
        for i in range(n):
            b = (idx >> (n - 1 - i)) & 1; sz += b - 0.5; m = b == 0; up[idx[m] | (1 << (n - 1 - i))] += vc[m]
        acc += float(vc @ ((sz*sz + sz)*vc))
    return float(up @ up) + acc


def apply_local(vec, mat, sites, n):
    """mat (on the ordered sites, first site = high bit) applied to a full-space vector."""
    k = len(sites); psi = vec.reshape((2,)*n)
    out = np.tensordot(mat.reshape((2,)*(2*k)), psi, axes=(list(range(k, 2*k)), list(sites)))
    return np.moveaxis(out, list(range(k)), list(sites)).reshape(-1)


def rdm(vec, sites, n):
    """Reduced density matrix of a full-space vector on the ordered sites."""
    k = len(sites); rest = [s for s in range(n) if s not in sites]
    M = vec.reshape((2,)*n).transpose(list(sites) + rest).reshape(1 << k, -1)
    return M @ M.T


# ---------------------------------------------------------------------------------------------------------------------
# the nine-site patch
# lattice: cell (x, y), sublattice 0 at x a1 + y a2, 1 at + a1/2, 2 at + a2/2; up triangle {0, 1, 2}(x, y);
# down triangle {0(x, y), 1(x-1, y), 2(x, y-1)}  (convention of explore/kagome_gap/torus/torus_geom.py)
SITES = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (-1, 0, 1), (0, -1, 2), (1, 0, 0), (1, -1, 2), (0, 1, 0), (-1, 1, 1)]
BONDS = [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4), (1, 5), (1, 6), (5, 6), (2, 7), (2, 8), (7, 8)]
U = [0, 1, 2]; NP = 9
A1 = np.array([1.0, 0.0]); A2 = np.array([0.5, np.sqrt(3)/2]); OFF = [np.zeros(2), A1/2, A2/2]; CENTRE = (A1 + A2)/2   # a hexagon centre


def position(site):
    x, y, s = site; return x*A1 + y*A2 + OFF[s]


def site_at(r):
    """Lattice site at the Cartesian point r, or None."""
    for s in range(3):
        c = np.linalg.solve(np.array([A1, A2]).T, r - OFF[s]); k = np.round(c)
        if np.abs(c - k).max() < 1e-7: return (int(k[0]), int(k[1]), s)
    return None


def neighbours(site):
    """The four neighbours of a lattice site."""
    x, y, s = site
    dn = {0: [(x - 1, y, 1), (x, y - 1, 2)], 1: [(x + 1, y, 0), (x + 1, y - 1, 2)], 2: [(x, y + 1, 0), (x - 1, y + 1, 1)]}[s]
    return [(x, y, a) for a in range(3) if a != s] + dn


def check_geometry():
    """The bond list is the lattice restricted to the patch; every neighbour of U is in the patch."""
    idx = {s: i for i, s in enumerate(SITES)}; got = set()
    for i, s in enumerate(SITES):
        for t in neighbours(s):
            assert abs(np.linalg.norm(position(s) - position(t)) - 0.5) < 1e-9
            if t in idx: got.add((min(i, idx[t]), max(i, idx[t])))
    assert got == set(BONDS) and all(t in idx for i in U for t in neighbours(SITES[i]))
    return True


def point_group(kind):
    """2 x 2 matrices of the point group about a hexagon centre."""
    rot = lambda k: np.array([[np.cos(k*np.pi/3), -np.sin(k*np.pi/3)], [np.sin(k*np.pi/3), np.cos(k*np.pi/3)]]); mir = np.diag([1.0, -1.0])
    return {'C1': [rot(0)], 'C2': [rot(0), rot(3)], 'C6': [rot(k) for k in range(6)], 'C6v': [rot(k) for k in range(6)] + [rot(k) @ mir for k in range(6)]}[kind]


def symmetry_maps(kind):
    """Distinct partial maps patch -> patch of the lattice symmetries (translations times the point group `kind`) that
    take at least two patch sites into the patch: dicts {patch site: image}."""
    idx = {s: i for i, s in enumerate(SITES)}; maps = []
    for M in point_group(kind):
        for a in range(NP):
            for b in range(NP):
                t = position(SITES[b]) - (M @ (position(SITES[a]) - CENTRE) + CENTRE); g = lambda r: M @ (r - CENTRE) + CENTRE + t
                if any(site_at(g(position((0, 0, s)))) is None for s in range(3)): continue          # not a symmetry of the lattice
                m = {i: idx[im] for i, im in ((i, site_at(g(position(s)))) for i, s in enumerate(SITES)) if im in idx}
                if len(m) >= 2 and any(i != j for i, j in m.items()) and m not in maps: maps.append(m)
    return maps


def block_basis(k):
    """{2S: [B_m]}: real orthonormal (2^k x f_S) matrices of the spin-S multiplets of k spins at every S_z (highest
    first), related by the lowering operator: a real SU(2)-invariant rho is sum_S sum_m B_m rho_S B_m^T."""
    pc = popcount(k); spl, sml, _ = [m.astype(float) for m in total_spin(k)]; out = {}
    for twoS in range(k % 2, k + 1, 2):
        nup = (k + twoS)//2; sec = np.nonzero(pc == nup)[0]
        if nup < k:
            up = np.nonzero(pc == nup + 1)[0]; u, sv, vt = np.linalg.svd(spl[np.ix_(up, sec)], full_matrices=True); null = vt[int((sv > 1e-9).sum()):].T
        else:
            null = np.eye(1)
        B = np.zeros((1 << k, null.shape[1])); B[sec] = null; Bs = [B]
        for step in range(twoS):
            Bn = sml @ Bs[-1]; nrm = np.sqrt((Bn**2).sum(axis=0)); assert nrm.std() < 1e-9*max(nrm.mean(), 1); Bs.append(Bn/nrm.mean())
        out[twoS] = Bs
    assert sum((tS + 1)*b[0].shape[1] for tS, b in out.items()) == 1 << k
    return out


class Patch:
    """Linear algebra of the real SU(2)-invariant states on the nine sites."""

    def __init__(self):
        check_geometry(); self.B = block_basis(NP); self.twoS = sorted(self.B); self.f = {t: self.B[t][0].shape[1] for t in self.twoS}
        self.H4 = heis4(NP, BONDS); self.H = self.H4/4.0
        tv, self.vnames = triangle_vector_ops(); self.R = [np.kron(o, np.eye(64, dtype=np.int64)) for o in tv]     # U = the first three sites
        C = perm_op(NP, [1, 2, 0] + list(range(3, NP)))
        self.Xs = [exchange(NP, 0, 1), exchange(NP, 0, 2), exchange(NP, 1, 2), C - C.T]; self.xnames = ['P01', 'P02', 'P12', 'C-C^-1']   # scalars on U
        self.stationarity = self.comm(self.Xs[3])

    def comm(self, O):
        return self.H @ O - O @ self.H

    def coef(self, O):
        """{2S: symmetric c} with tr(rho O) = sum_S tr(rho_S c_S) for every real invariant rho."""
        out = {}
        for t in self.twoS:
            c = sum(b.T @ (O @ b) for b in self.B[t]); out[t] = (c + c.T)/2
        return out

    def blocks_of(self, rho):
        """Blocks rho_S of the SU(2) average of a 512 x 512 density matrix."""
        return {t: sum(b.T @ rho @ b for b in self.B[t])/(t + 1) for t in self.twoS}

    def expect(self, blocks, O):
        c = self.coef(O); return float(sum(np.sum(c[t]*blocks[t]) for t in self.twoS))

    def gap_ops(self, level):
        return {'site3': [0, 1, 2], 'z3': [0, 1, 2], 'pair': [0, 1, 2, 3, 4, 5], 'tri': list(range(9))}[level]

    def FG(self, ops):
        """Operators with expectations F_ab (symmetrised) and G_ab."""
        R = [self.R[a].astype(float) for a in ops]; k = len(R); F = [[None]*k for _ in range(k)]; G = [[None]*k for _ in range(k)]
        for a in range(k):
            for b in range(a, k):
                F[a][b] = F[b][a] = (R[a].T @ self.comm(R[b]) + R[b].T @ self.comm(R[a]))/2; g = R[a].T @ R[b]; G[a][b] = G[b][a] = (g + g.T)/2
        return F, G

    def singlet_ops(self):
        """Operators with expectations M_ab = <X_a^T [H, X_b]> (symmetrised)."""
        X = [x.astype(float) for x in self.Xs]; M = [[None]*4 for _ in range(4)]
        for a in range(4):
            for b in range(a, 4):
                M[a][b] = M[b][a] = (X[a].T @ self.comm(X[b]) + X[b].T @ self.comm(X[a]))/2
        return M

    def equality_list(self, kind):
        """Operators with zero expectation in a state with the symmetry `kind`: (P_pi + P_pi^-1) on a sub-patch of
        2, 3 or 5 sites minus the same on its image.  Each as dict(perm_a, perm_b) of full site permutations."""
        out = []; seen = set()
        for m in symmetry_maps(kind):
            A = sorted(m); k = len(A)
            if k == NP: continue
            for pi in itertools.permutations(range(k)):
                if all(pi[i] == i for i in range(k)) or tuple(int(x) for x in np.argsort(pi)) < pi: continue
                fa = list(range(NP)); fb = list(range(NP))
                for i in range(k):
                    fa[A[i]] = A[pi[i]]; fb[m[A[i]]] = m[A[pi[i]]]
                key = (tuple(fa), tuple(fb))
                if fa == fb or key in seen or (key[1], key[0]) in seen: continue
                seen.add(key); out.append(dict(perm_a=fa, perm_b=fb))
        return out

    def equality_op(self, d):
        Pa = perm_op(NP, d['perm_a']); Pb = perm_op(NP, d['perm_b']); return (Pa + Pa.T) - (Pb + Pb.T)

    def automorphisms(self, kind):
        """Lattice symmetries that map the patch onto itself, as site permutations (identity left out)."""
        return [[m[i] for i in range(NP)] for m in symmetry_maps(kind) if len(m) == NP]

    def block_action(self, perm):
        """{2S: orthogonal R} with (g rho g^-1)_S = R rho_S R^T."""
        Pg = perm_op(NP, perm).astype(float); return {t: self.B[t][0].T @ (Pg @ self.B[t][0]) for t in self.twoS}


def torus_patch_sites(t):
    """Indices of the nine patch sites on a torus built by torus_geom.torus."""
    (p, q), (r, s) = t['T1'], t['T2']; det = p*s - q*r; D = abs(det); sg = 1 if det > 0 else -1
    key = lambda x, y: ((x*s - y*r)*sg % D, (p*y - q*x)*sg % D)
    where = {(key(*t['cell'][i]), t['sublattice'][i]): i for i in range(t['N'])}; out = [where[(key(x, y), sub)] for x, y, sub in SITES]
    assert len(set(out)) == NP, 'the nine patch sites are not distinct on this torus'
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the relaxation as a linear matrix inequality in the multipliers
class Relaxation:
    """Multipliers Z >= 0 (gap condition), Y >= 0 (singlet condition), mu (symmetry equalities), nu (stationarity):
        K = Z.(F - delta G) + Y.M + mu.E + nu St          has   <K> >= 0 in the state of the lowest singlet level.
    maximise eps subject to K <= -eps, tr Z + tr Y <= 1.   eps > 0  <=>  no density matrix passes at delta."""

    def __init__(self, pt, kind, level, singlet=True, stationarity=True):
        self.pt, self.kind, self.level, self.diag = pt, kind, level, level == 'site3'
        self.ops = pt.gap_ops(level); k = self.k = len(self.ops); F, G = pt.FG(self.ops)
        auts = pt.automorphisms(kind); acts = [pt.block_action(g) for g in auts]; self.n_aut = len(auts)

        def co(O):                                                    # coefficients, averaged over the patch automorphisms
            c = pt.coef(O)
            return {t: (c[t] + sum(a[t].T @ c[t] @ a[t] for a in acts))/(1 + len(acts)) for t in pt.twoS} if acts else c
        self.cF = [[co(F[a][b]) for b in range(k)] for a in range(k)]; self.cG = [[co(G[a][b]) for b in range(k)] for a in range(k)]
        M = pt.singlet_ops(); self.cM = [[co(M[a][b]) for b in range(4)] for a in range(4)] if singlet else None
        self.cSt = co(pt.stationarity) if stationarity else None
        desc = pt.equality_list(kind); ce = [co(pt.equality_op(d).astype(float)) for d in desc]; keep = []
        if desc:                                                      # a maximal independent subset (pivoted QR)
            import scipy.linalg as dla
            rows = np.array([np.concatenate([c[t].ravel() for t in pt.twoS]) for c in ce])
            q, r, piv = dla.qr(rows.T, mode='economic', pivoting=True); dg = np.abs(np.diag(r)); keep = sorted(int(x) for x in piv[:int((dg > 1e-9*dg[0]).sum())])
        self.eq = [desc[i] for i in keep]; self.cE = [ce[i] for i in keep]
        self.zidx = [(a, a) for a in range(k)] + ([] if self.diag else [(a, b) for a in range(k) for b in range(a + 1, k)])
        self.yidx = [(a, b) for a in range(4) for b in range(a, 4)] if singlet else []

    def lmi(self, delta):
        """(C, A, b) of gapcert.ipm.solve_lmi.  Unknowns: Z entries, Y entries, mu, nu, eps."""
        pt = self.pt; nz, ny, ne = len(self.zidx), len(self.yidx), len(self.cE); ns = 1 if self.cSt is not None else 0; n = nz + ny + ne + ns + 1
        C, A = [], []
        for t in pt.twoS:                                             # block  -K_S - eps (2S + 1)  >= 0
            f = pt.f[t]; Ak = np.zeros((n, f, f))
            for c, (a, b) in enumerate(self.zidx):
                Ak[c] = (1 if a == b else 2)*(self.cF[a][b][t] - delta*self.cG[a][b][t])
            for c, (a, b) in enumerate(self.yidx):
                Ak[nz + c] = (1 if a == b else 2)*self.cM[a][b][t]
            for j in range(ne):
                Ak[nz + ny + j] = self.cE[j][t]
            if ns: Ak[nz + ny + ne] = self.cSt[t]
            Ak[n - 1] = (t + 1)*np.eye(f); C.append(np.zeros((f, f))); A.append(Ak)

        def sym_block(index, off, m):                                 # block  Z >= 0  (or Y)
            Ak = np.zeros((n, m, m))
            for c, (a, b) in enumerate(index):
                Ak[off + c, a, b] -= 1.0
                if a != b: Ak[off + c, b, a] -= 1.0
            return Ak
        C.append(np.zeros((self.k, self.k))); A.append(sym_block(self.zidx, 0, self.k))
        if ny: C.append(np.zeros((4, 4))); A.append(sym_block(self.yidx, nz, 4))
        An = np.zeros((n, 1, 1))                                      # block  1 - tr Z - tr Y >= 0
        for c, (a, b) in enumerate(self.zidx):
            if a == b: An[c, 0, 0] = 1.0
        for c, (a, b) in enumerate(self.yidx):
            if a == b: An[nz + c, 0, 0] = 1.0
        C.append(np.ones((1, 1))); A.append(An); bvec = np.zeros(n); bvec[-1] = 1.0
        return C, A, bvec

    xp = np                                                           # set to cupy to solve on the GPU

    def solve(self, delta, tol=1e-7):
        """eps, multipliers, and the density-matrix blocks the solver carries on the other side."""
        from gapcert.ipm import solve_lmi
        C, A, bvec = self.lmi(float(delta)); r = solve_lmi(C, A, bvec, tol=tol, xp=self.xp); y = r['y']; nz, ny, ne = len(self.zidx), len(self.yidx), len(self.cE)
        Zm = np.zeros((self.k, self.k)); Ym = np.zeros((4, 4))
        for c, (a, b) in enumerate(self.zidx): Zm[a, b] = Zm[b, a] = y[c]
        for c, (a, b) in enumerate(self.yidx): Ym[a, b] = Ym[b, a] = y[nz + c]
        return dict(eps=float(y[-1]), status=r['status'], iterations=r['it'], Z=Zm, Y=Ym if ny else None, mu=y[nz + ny:nz + ny + ne],
                    nu=float(y[nz + ny + ne]) if self.cSt is not None else None, rho={t: r['X'][c] for c, t in enumerate(self.pt.twoS)}, pobj=r['pobj'])

    def multipliers_ok(self, delta, d):
        """Floating-point check of the multipliers of a solve: Z, Y positive semidefinite and K_S <= -(eps/2)(2S + 1)
        in every block, recomputed here from the coefficients (independent of the solver's status and residuals)."""
        pt, k = self.pt, self.k; Z = np.asarray(d['Z']); Y = None if d['Y'] is None else np.asarray(d['Y'])
        if not np.all(np.isfinite(Z)) or d['eps'] is None or not np.isfinite(d['eps']) or d['eps'] <= 0: return False
        if np.linalg.eigvalsh(Z)[0] < -1e-10 or (Y is not None and np.linalg.eigvalsh(Y)[0] < -1e-10): return False
        for t in pt.twoS:
            K = sum(Z[a, b]*(self.cF[a][b][t] - delta*self.cG[a][b][t]) for a in range(k) for b in range(k))
            if Y is not None: K = K + sum(Y[a, b]*self.cM[a][b][t] for a in range(4) for b in range(4))
            if len(self.cE): K = K + sum(float(d['mu'][j])*self.cE[j][t] for j in range(len(self.cE)))
            if self.cSt is not None: K = K + d['nu']*self.cSt[t]
            if np.linalg.eigvalsh((K + K.T)/2)[-1] > -0.5*d['eps']*(t + 1): return False
        return True

    def state_ok(self, delta, d):
        """Floating-point check that the density matrix the solver carries passes every condition at delta."""
        try:
            st = self.residuals(d['rho'], delta)
        except Exception:
            return False
        ok = abs(st['trace'] - 1) < 1e-6 and st['min_eig_rho'] > -1e-8 and st['equalities'] < 1e-6 and st['gap_condition'] > -1e-7
        ok = ok and st.get('stationarity', 0.0) < 1e-6 and st.get('singlet_condition', 1.0) > -1e-7
        return bool(ok)

    def decide(self, delta, eps_min=1e-7):
        """'excluded' (multipliers that pass the float check), 'passes' (a density matrix that passes the float check) or
        'undecided'.  One retry with a tighter solver tolerance before 'undecided'.  The solver's status never decides."""
        for tol in (1e-7, 1e-9):
            try:
                d = self.solve(delta, tol=tol)
            except Exception:
                continue
            if d['eps'] > eps_min and self.multipliers_ok(delta, d): return 'excluded'
            if d['eps'] <= eps_min and self.state_ok(delta, d): return 'passes'
        return 'undecided'

    def threshold(self, lo=0.0, hi=4.0, tol=2e-5, eps_min=1e-7):
        """[lo, hi]: a density matrix passes at lo, multipliers exclude hi, both checked in floating point (decide).
        An undecided midpoint stops the bisection and is recorded in self.undecided; the interval then keeps only
        decided endpoints.  Undecided endpoints raise."""
        self.undecided = []
        a, b = self.decide(lo, eps_min), self.decide(hi, eps_min)
        if a != 'passes' or b != 'excluded':
            raise RuntimeError(f'threshold: endpoints not decided ({lo}: {a}, {hi}: {b})')
        while hi - lo > tol:
            mid = (lo + hi)/2; v = self.decide(mid, eps_min)
            if v == 'excluded': hi = mid
            elif v == 'passes': lo = mid
            else:
                self.undecided.append(mid); break
        return lo, hi

    def residuals(self, blocks, delta):
        """How well density-matrix blocks pass the conditions at delta."""
        pt = self.pt; blocks = {t: np.asarray(blocks[t]) for t in pt.twoS}; ex = lambda c: float(sum(np.sum(c[t]*blocks[t]) for t in pt.twoS)); k = self.k
        Fm = np.array([[ex(self.cF[a][b]) for b in range(k)] for a in range(k)]); Gm = np.array([[ex(self.cG[a][b]) for b in range(k)] for a in range(k)])
        D = Fm - delta*Gm; out = dict(trace=sum((t + 1)*np.trace(blocks[t]) for t in pt.twoS), min_eig_rho=min(float(np.linalg.eigvalsh(blocks[t])[0]) for t in pt.twoS),
                                      equalities=max([abs(ex(c)) for c in self.cE] + [0.0]), gap_condition=float(min(np.diag(D)) if self.diag else np.linalg.eigvalsh(D)[0]))
        if self.cSt is not None: out['stationarity'] = abs(ex(self.cSt))
        if self.cM is not None: out['singlet_condition'] = float(np.linalg.eigvalsh(np.array([[ex(self.cM[a][b]) for b in range(4)] for a in range(4)]))[0])
        return out


def factor(Zm, q):
    """Integer matrix L with L L^T / 4^q close to the positive semidefinite Zm."""
    w, v = np.linalg.eigh((Zm + Zm.T)/2); return np.round((v*np.sqrt(np.clip(w, 0, None)))*(1 << q)).astype(object)


def write_certificate(kind, level, delta, out, q=40):
    """Search multipliers at delta (a Fraction) and write them as integers for verify_local.py."""
    assert kind in ('C1', 'C2'), 'certificates are written for the symmetry assumptions that hold on every torus'
    pt = Patch(); rx = Relaxation(pt, kind, level); d = rx.solve(float(delta))
    print(f'delta = {delta} ({float(delta):.6f}): eps = {d["eps"]:.3e} ({d["status"]}, {d["iterations"]} iterations)')
    if d['eps'] <= 1e-7 or not rx.multipliers_ok(float(delta), d):
        print('no multipliers that pass the floating-point check: nothing written'); return None
    # three separate one-site conditions: the multiplier is diagonal, its factor the square roots of the diagonal
    lz = np.diag(np.round(np.sqrt(np.clip(np.diag(d['Z']), 0, None))*(1 << q)).astype(object)) if rx.diag else factor(d['Z'], q)
    c = dict(claim=f'E_min(S=1) - E_min(S=0) < {delta} J on every kagome torus on which the nine patch sites are distinct', delta=[delta.numerator, delta.denominator], symmetry=kind,
             level=level, ops=rx.ops, op_names=[pt.vnames[a] for a in rx.ops], denominator_log2=q, eps_float=d['eps'], LZ=[[int(x) for x in r] for r in lz],
             LY=[[int(x) for x in r] for r in factor(d['Y'], q)], mu=[int(round(float(x)*(1 << (2*q)))) for x in d['mu']], nu=int(round(d['nu']*(1 << (2*q)))), equalities=rx.eq,
             patch=dict(sites=[list(s) for s in SITES], bonds=[list(b) for b in BONDS], interior=U),
             note='multiplier of the gap term = LZ LZ^T / 4^q, of the singlet term = LY LY^T / 4^q; mu, nu in units of 4^-q; H = sum S.S')
    json.dump(c, open(out, 'w')); print('wrote', out); return c


# ---------------------------------------------------------------------------------------------------------------------
# exact states of small tori: validation and ceilings
STATE_INFO = {}


def casimir_sector(eh, nup, v, xp=np):
    """<S^2> of a normalised vector of the sector nup of eh, without leaving the sectors: S^+ into the sector nup + 1
    when eh already holds it (S^2 = |S^+ v|^2 + S_z^2 + S_z), else S^- into nup - 1 (S^2 = |S^- v|^2 + S_z^2 - S_z)."""
    n = eh.n; sz = nup - n/2; raising = (nup + 1) in eh.eng; to = nup + 1 if raising else nup - 1; eh.sector(to)
    s0 = xp.asarray(eh.st[nup]); v = xp.asarray(v); out = xp.zeros(len(eh.st[to]))
    for i in range(n):
        b = (s0 >> i) & 1; m = (b == 0) if raising else (b == 1); tgt = s0[m] ^ (1 << i); out[eh.index(to, tgt, xp)] += v[m]   # Lin tables
    return float(out @ out) + (sz*sz + sz if raising else sz*sz - sz)


def torus_level(vec, device='cpu'):
    """The kagome torus with periodic vectors vec = (T1, T2): its lowest singlet level kept in the S_z = 0 sector
    (all states of the level, one column each; on the device for device='gpu') and the lowest S_z = 1 level.
    Returns dict(t, eh, nup, E0, V, E1, gap); STATE_INFO keeps the record (degeneracy, residuals, <S^2>)."""
    from torus_geom import torus
    t = torus(*vec); N = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]; eh = EngineH(N, bonds, device); nup = N//2
    phi, E1, r1, it1 = lanczos_vector(eh.op(nup + 1), 42)         # one state of the lowest S_z = 1 level (degenerate or not): E1 and its spin
    E0, V, r0 = eh.level(nup); xp = eh.op(nup).xp
    s1 = casimir_sector(eh, nup + 1, phi, xp); del phi
    info = dict(device=device, E0=E0, degeneracy=int(V.shape[1]), level=r0, E1=E1, residual_S_z1=r1, steps_S_z1=it1)
    s0 = [casimir_sector(eh, nup, V[:, c], xp) for c in range(V.shape[1])]; info['S2'] = [s0, s1]; STATE_INFO[t['name']] = info
    if not (max(abs(x) for x in s0) < 1e-7 and abs(s1 - 2) < 1e-6): raise RuntimeError(f'total spin check failed: {s0}, {s1}')
    return dict(t=t, eh=eh, nup=nup, E0=E0, V=V, E1=E1, gap=E1 - E0)


def to_full(eh, nup, V):
    """Sector vectors (host or device) as full-space vectors in this module's index convention (n <= 26)."""
    e, idx = eh.sector(nup); assert idx is not None, 'full-space vectors only up to 26 sites'
    V = V.get() if hasattr(V, 'get') else np.asarray(V); full = np.zeros((1 << eh.n,) + V.shape[1:]); full[idx] = V
    return full


def torus_state(vec, device='cpu'):
    """(torus dict, EngineH, E0, ground vector in the full space, E1, gap); several columns for a degenerate level.
    Full-space vectors: small tori only (validation, operator lists); large tori use torus_level."""
    L = torus_level(vec, device); psi = to_full(L['eh'], L['nup'], L['V'])
    return L['t'], L['eh'], L['E0'], psi[:, 0].copy() if psi.shape[1] == 1 else psi, L['E1'], L['gap']


def validate(out=None, log=print):
    """Exact ground states of the 12- and 18-site tori pass every condition; exact-data value of each operator level."""
    pt = Patch(); res = {}
    for vec, kinds in ((((2, 0), (0, 2)), ('C1', 'C2', 'C6', 'C6v')), (((2, -2), (-2, -1)), ('C1', 'C2'))):
        t, eh, E0, psi, E1, gap = torus_state(vec); N = t['N']; sites = torus_patch_sites(t); blk = pt.blocks_of(rdm(psi, sites, N))
        r = dict(E0=E0, E1=E1, gap=gap, patch_sites=sites, stationarity=pt.expect(blk, pt.stationarity), symmetry={}, levels={})
        for kind in kinds:
            v = max(abs(pt.expect(blk, pt.equality_op(d).astype(float))) for d in pt.equality_list(kind))
            for g in pt.automorphisms(kind):
                act = pt.block_action(g); v = max(v, max(np.abs(act[tS] @ blk[tS] @ act[tS].T - blk[tS]).max() for tS in pt.twoS))
            r['symmetry'][kind] = v
        for level in ('z3', 'pair', 'tri'):
            ops = pt.gap_ops(level); F, G = pt.FG(ops); k = len(ops)
            Fm = np.array([[pt.expect(blk, F[a][b]) for b in range(k)] for a in range(k)]); Gm = np.array([[pt.expect(blk, G[a][b]) for b in range(k)] for a in range(k)])
            r['levels'][level] = dict(exact_data_bound=gen_min(Fm, Gm)[0], min_eig_F_minus_gap_G=float(np.linalg.eigvalsh(Fm - gap*Gm)[0]), one_site=[float(Fm[a, a]/Gm[a, a]) for a in range(min(k, 3))])
        M = pt.singlet_ops(); r['singlet_matrix_eigs'] = np.linalg.eigvalsh(np.array([[pt.expect(blk, M[a][b]) for b in range(4)] for a in range(4)])).tolist()
        res[t['name']] = r; log(t['name'], json.dumps({k: v for k, v in r.items() if k != 'patch_sites'}))
        assert abs(r['stationarity']) < 1e-9 and all(v < 1e-9 for v in r['symmetry'].values()) and all(l['min_eig_F_minus_gap_G'] > -1e-9 for l in r['levels'].values()) and min(r['singlet_matrix_eigs']) > -1e-9
    if out: json.dump(res, open(out, 'w'), indent=1)
    return res


def _wb(bonds):
    """Bonds as (i, j, w)."""
    return [(int(b[0]), int(b[1]), float(b[2]) if len(b) > 2 else 1.0) for b in bonds]


def region_bound(psi, E0, N, bonds, A, device='cpu'):
    """Lowest energy above E0 of H inside {O_A |0>: O_A any operator on A} with total spin 1 (and the spin-0 check).
    That space is H_A (x) supp(rho_B); H is projected with the Schmidt vectors of |0> on B = the rest.
    psi with several columns = an orthonormal basis of a degenerate level: the uniform mixture over the level is
    purified with an ancilla a that H does not touch, |Psi> = sum_a |g_a>|a>/sqrt(d); the bound is then
    min_T sum_a <g_a|T^+(H - E0)T|g_a> / sum_a <g_a|T^+ T|g_a>, the quantity the relaxation works with."""
    P = psi.reshape(1 << N, -1); da = P.shape[1]; bonds = _wb(bonds)
    A = list(A); k = len(A); B = [x for x in range(N) if x not in A]; nB = len(B); dA = 1 << k
    Mx = P.reshape((2,)*N + (da,)).transpose(A + B + [N]).reshape(dA, (1 << nB)*da)/np.sqrt(da); del P
    rhoA = Mx @ Mx.T; pcA = popcount(k); us, ws, szA = [], [], []
    for m in range(k + 1):                                            # Schmidt vectors with definite S_z of A
        sel = np.nonzero(pcA == m)[0]; w, u = np.linalg.eigh(rhoA[np.ix_(sel, sel)]); keep = w > 1e-13
        full = np.zeros((dA, int(keep.sum()))); full[sel] = u[:, keep]; us.append(full); ws.append(w[keep]); szA += [m - k/2]*int(keep.sum())
    u = np.concatenate(us, axis=1); w = np.concatenate(ws); rk = len(w); chi = (Mx.T @ u)/np.sqrt(w); del Mx
    posB = {x: c for c, x in enumerate(B)}; posA = {x: c for c, x in enumerate(A)}; idxB = np.arange(1 << nB)
    onB = lambda V: V.reshape(1 << nB, -1)                            # rows (b, a) -> rows b, columns (a, column)
    back = lambda W: W.reshape((1 << nB)*da, -1)

    def sig(j, kind, V):                                              # sigma^z, sigma^+ or sigma^- of site j of B on the columns of V
        V = onB(V); bj = bit(idxB, nB, posB[j]); mask = 1 << (nB - 1 - posB[j])
        if kind == 'z': return back(V*(2*bj - 1)[:, None])
        o = np.zeros_like(V); tgt = np.nonzero(bj == (1 if kind == '+' else 0))[0]; o[tgt] = V[tgt ^ mask]; return back(o)
    hB = chi.T @ back(EngineH(nB, [(posB[i], posB[j], w) for i, j, w in bonds if i in posB and j in posB], device).apply(onB(chi)))   # engine product on B
    HA = sum(w*(0.5*exchange(k, posA[i], posA[j]) - 0.25*np.eye(dA)) for i, j, w in bonds if i in posA and j in posA) if k > 1 else np.zeros((2, 2))
    Hv = np.kron(HA, np.eye(rk)) + np.kron(np.eye(dA), hB); loc = lambda i, m: site_op(k, posA[i], m).astype(float)
    for i, j, w in bonds:
        if (i in posA) != (j in posA):
            a, b = (i, j) if i in posA else (j, i)
            Hv += 0.25*w*(np.kron(loc(a, Z1), chi.T @ sig(b, 'z', chi)) + 2*np.kron(loc(a, SP1), chi.T @ sig(b, '-', chi)) + 2*np.kron(loc(a, SM1), chi.T @ sig(b, '+', chi)))
    spv = np.kron(total_spin(k)[0].astype(float), np.eye(rk)) + np.kron(np.eye(dA), chi.T @ sum(sig(j, '+', chi) for j in B))
    z0 = np.nonzero(np.abs(np.add.outer(pcA - k/2, -np.array(szA)).reshape(-1)) < 1e-9)[0]
    S2 = spv[:, z0].T @ spv[:, z0]; sw, sv = np.linalg.eigh((S2 + S2.T)/2); H0 = Hv[np.ix_(z0, z0)]; o = {}       # S^2 = S^- S^+ at S_z = 0
    for S in (0, 1):
        V = sv[:, np.abs(sw - S*(S + 1)) < 1e-6]; o[S] = (float(np.linalg.eigvalsh(V.T @ H0 @ V)[0]) - E0, V.shape[1])
    return dict(sites=[int(x) for x in A], schmidt_rank=rk, bound=o[1][0], spin1_multiplets=o[1][1], singlet_check=o[0][0])


def region_bound_sector(eh, nup, V, E0, bonds, A, device='cpu', matrix_free=None):
    """region_bound without leaving the S_z sectors (same quantity, same purification for a degenerate level).
    The level is given as sector vectors V (columns) of eh's sector nup.  Per S_z of the region A: the block
    M_p[a, (b, alpha)] of the purified state, its Schmidt vectors chi on B in the one sector of B that carries
    weight (engines of B only for those sectors), B operators applied there (H_B by the engine, sigma^z, sigma^+
    through the sorted basis lists); the final matrices are built only on total S_z = 0 (and S_z = 1 for S^+):
    at most C(2k, k) rows for a region of k sites."""
    from math import comb
    xp = np
    if device == 'gpu':
        import cupy as xp
    N = eh.n; A = list(A); k = len(A); B = [x for x in range(N) if x not in A]; nB = len(B); dA = 1 << k; bonds = _wb(bonds)
    V = xp.asarray(V); V = V.reshape(V.shape[0], -1); da = V.shape[1]; s = xp.asarray(eh.st[nup])
    acode = xp.zeros(len(s), dtype=xp.int64); bcode = xp.zeros(len(s), dtype=xp.int64)
    for t_, i in enumerate(A): acode |= ((s >> i) & 1) << (k - 1 - t_)           # first site of A = high bit (site_op convention)
    for u, i in enumerate(B): bcode |= ((s >> i) & 1) << u                       # B engine convention: bit u = site u of B
    del s
    pa = popcount(k); rankA = np.zeros(dA, dtype=np.int64); codes = {}
    for p in range(k + 1):
        c = np.nonzero(pa == p)[0]; rankA[c] = np.arange(len(c)); codes[p] = c
    pa_x = xp.asarray(pa)[acode]; ra_x = xp.asarray(rankA)[acode]; del acode
    posB = {x: c for c, x in enumerate(B)}; ehB = EngineH(nB, [(posB[i], posB[j], w) for i, j, w in bonds if i in posB and j in posB], device)
    chi, rp, stB = {}, {}, {}
    for p in range(k + 1):
        m = nup - p
        if not 0 <= m <= nB: continue
        sel = xp.nonzero(pa_x == p)[0]
        if len(sel) == 0: continue
        ehB.sector(m); sb = xp.asarray(ehB.st[m]); bi = ehB.index(m, bcode[sel], xp)                      # Lin tables of the B sector
        Mx = xp.zeros((comb(k, p), len(sb)*da))
        for al in range(da): Mx[ra_x[sel], bi*da + al] = V[sel, al]/np.sqrt(da)
        rho = Mx @ Mx.T; rho = rho.get() if hasattr(rho, 'get') else rho; w, u = np.linalg.eigh(rho); keep = w > 1e-13
        if keep.any():
            chi[p] = (Mx.T @ xp.asarray(u[:, keep]))/xp.asarray(np.sqrt(w[keep])); rp[p] = int(keep.sum()); stB[p] = sb
        del Mx, sel, bi
    del pa_x, ra_x, bcode
    ps = sorted(chi); off = {}; rk = 0
    for p in ps:
        off[p] = rk; rk += rp[p]
    pr = np.concatenate([[p]*rp[p] for p in ps])                                  # A-side up count of every Schmidt vector
    host = lambda X: X.get() if hasattr(X, 'get') else X
    cols = lambda X, p: X.reshape(len(stB[p]), da*rp[p])                          # rows b, columns (alpha, r)
    hB = np.zeros((rk, rk))
    for p in ps:                                                                  # H_B through the engine of that sector
        opB = ehB.op(nup - p); X = cols(chi[p], p); Y = xp.empty_like(X); y = xp.empty(X.shape[0])
        for c in range(X.shape[1]):
            opB.matvec(xp.ascontiguousarray(X[:, c]), y); Y[:, c] = y
        hB[off[p]:off[p] + rp[p], off[p]:off[p] + rp[p]] = host(chi[p].T @ Y.reshape(-1, rp[p])); del X, Y

    def zmat(u):                                                                  # <chi|sigma^z_u|chi>
        Z = np.zeros((rk, rk))
        for p in ps:
            zz = (2*((stB[p] >> u) & 1) - 1).astype(xp.float64); X = cols(chi[p], p)*zz[:, None]
            Z[off[p]:off[p] + rp[p], off[p]:off[p] + rp[p]] = host(chi[p].T @ X.reshape(-1, rp[p]))
        return Z

    def pmat(u):                                                                  # <chi|sigma^+_u|chi>: B sector m -> m + 1, i.e. p -> p - 1
        Pm = np.zeros((rk, rk))
        for p in ps:
            if p - 1 not in chi: continue
            src = xp.nonzero(((stB[p] >> u) & 1) == 0)[0]; tgt = stB[p][src] | (1 << u); pos = ehB.index(nup - (p - 1), tgt, xp)
            X = cols(chi[p], p); Y = xp.zeros((len(stB[p - 1]), X.shape[1])); Y[pos] = X[src]
            Pm[off[p - 1]:off[p - 1] + rp[p - 1], off[p]:off[p] + rp[p]] = host(chi[p - 1].T @ Y.reshape(-1, rp[p])); del X, Y
        return Pm
    crossing = [((i, j) if i in A else (j, i)) + (w,) for i, j, w in bonds if (i in A) != (j in A)]
    Zb = {j: zmat(posB[j]) for j in sorted({j for _, j, _ in crossing})}; Pb = {j: pmat(posB[j]) for j in B}
    SpB = sum(Pb.values())
    posA = {x: c for c, x in enumerate(A)}
    HA = sum(w*(0.5*exchange(k, posA[i], posA[j]) - 0.25*np.eye(dA)) for i, j, w in bonds if i in posA and j in posA) if k > 1 else np.zeros((2, 2))
    if matrix_free is None: matrix_free = k >= 8
    if matrix_free:
        return _region_matrix_free(HA, hB, Zb, Pb, SpB, crossing, posA, k, pr, rk, E0, A, nup, ps, device)
    # basis of total S_z = 0: |a>|chi_r> with up count of a = p_r; total S_z = 1: up count of a = p_r + 1
    z0 = [(int(a), r) for r in range(rk) for a in codes[int(pr[r])]]
    z1 = [(int(a), r) for r in range(rk) if int(pr[r]) + 1 <= k for a in codes[int(pr[r]) + 1]]
    a0 = np.array([x[0] for x in z0]); r0 = np.array([x[1] for x in z0]); a1 = np.array([x[0] for x in z1], dtype=int); r1 = np.array([x[1] for x in z1], dtype=int)
    same_r = r0[:, None] == r0[None, :]; same_a = a0[:, None] == a0[None, :]
    Hv = HA[a0[:, None], a0[None, :]]*same_r + same_a*hB[r0[:, None], r0[None, :]]
    for i, j, w in crossing:
        t_ = posA[i]; zA = site_op(k, t_, Z1); spA = site_op(k, t_, SP1); smA = spA.T
        Hv = Hv + 0.25*w*(zA[a0[:, None], a0[None, :]]*Zb[j][r0[:, None], r0[None, :]] + 2*spA[a0[:, None], a0[None, :]]*Pb[j].T[r0[:, None], r0[None, :]]
                        + 2*smA[a0[:, None], a0[None, :]]*Pb[j][r0[:, None], r0[None, :]])
    SpA = total_spin(k)[0].astype(float)
    Sp = SpA[a1[:, None], a0[None, :]]*(r1[:, None] == r0[None, :]) + (a1[:, None] == a0[None, :])*SpB[r1[:, None], r0[None, :]]
    S2 = Sp.T @ Sp; sw, sv = np.linalg.eigh((S2 + S2.T)/2); o = {}
    for S in (0, 1):
        W = sv[:, np.abs(sw - S*(S + 1)) < 1e-6]; o[S] = (float(np.linalg.eigvalsh(W.T @ Hv @ W)[0]) - E0, W.shape[1])
    return dict(sites=[int(x) for x in A], schmidt_rank=rk, bound=o[1][0], spin1_multiplets=o[1][1], singlet_check=o[0][0], basis_S_z0=len(z0),
                B_sectors_built=sorted(nup - p for p in ps))


def _region_matrix_free(HA, hB, Zb, Pb, SpB, crossing, posA, k, pr, rk, E0, A, nup, ps, device):
    """The same bound as the dense path of region_bound_sector, for large regions: the space H_A (x) span(chi) as
    coefficient matrices X (2^k x rank), (O_A (x) O_B) X = O_A X O_B^T, a handful of small matrix products per
    application.  Lowest S = 1 energy: lowest eigenvalue of H + c [(S^2 - 2)^2 + (S_z - 1)^2] (exact: H and S^2 commute
    on this space, every other spin is pushed up by at least 4c = 8 J, above every S = 1 energy of interest, since
    the space lies above E0); singlet check with c [(S^2)^2 + S_z^2]."""
    xp = np
    if device == 'gpu':
        import cupy as xp
    dA = 1 << k; pa = popcount(k); c = 2.0                              # every state here is above E0: a shift of 4c = 8 J clears the S = 1 energies (< E0 + 1.2)
    T = lambda M: xp.asarray(np.ascontiguousarray(M, dtype=np.float64))
    HAx, hBx = T(HA), T(hB); SpAx = T(total_spin(k)[0]); SpBx = T(SpB)
    terms = []
    for i, j, w in crossing:
        t_ = posA[i]; terms.append((0.25*w, T(site_op(k, t_, Z1)), T(Zb[j]), T(site_op(k, t_, SP1)), T(Pb[j])))
    szA = xp.asarray(pa - k/2.0); szB = xp.asarray(-(np.asarray(pr) - k/2.0)); Sz = szA[:, None] + szB[None, :]      # total S_z of |a>|chi_r>

    def Hx(X):
        Y = HAx @ X + X @ hBx.T
        for w, zA, Zj, spA, Pj in terms:
            Y += w*(zA @ X @ Zj.T + 2*spA @ X @ Pj + 2*spA.T @ X @ Pj.T)       # sigma^+_i sigma^-_j: Pj^T on B -> X (Pj^T)^T
        return Y

    def Spx(X):
        return SpAx @ X + X @ SpBx.T

    def S2x(X):                                                                  # S^2 = S^- S^+ + S_z^2 + S_z
        U = Spx(X); return SpAx.T @ U + U @ SpBx + (Sz*Sz + Sz)*X

    def lowest(target_sz, spin):
        def mv(x):                                                               # H + c [(S^2 - s(s+1))^2 + (S_z - m)^2]: both terms >= 0, zero only on spin s
            X = x.reshape(dA, rk); D = S2x(X) - spin*(spin + 1)*X
            return (Hx(X) + c*(S2x(D) - spin*(spin + 1)*D) + c*((Sz - target_sz)**2)*X).ravel()
        v, lam, res, it = lanczos_vector(_FuncOp(xp, dA*rk, mv), seed=5)          # the engine's Lanczos and refinement
        X = v.reshape(dA, rk); e = float(xp.sum(X*Hx(X))); s2 = float(xp.sum(X*S2x(X))); sz = float(xp.sum(X*Sz*X))
        return e, s2, sz, lam
    e1, s21, sz1, lam1 = lowest(1.0, 1); e0, s20, sz0, lam0 = lowest(0.0, 0)
    if abs(s21 - 2) > 1e-6 or abs(sz1 - 1) > 1e-6 or abs(s20) > 1e-6: raise RuntimeError(f'spin of the matrix-free eigenvectors: {s21}, {sz1}, {s20}')
    return dict(sites=[int(x) for x in A], schmidt_rank=rk, bound=e1 - E0, singlet_check=e0 - E0, space=dA*rk, matrix_free=True,
                B_sectors_built=sorted(nup - p for p in ps), S2_check=[s20, s21])


def ceilings(vec, out=None, log=print, device='cpu', seven=False):
    """Best bound each operator set can give with the exact ground state of the torus `vec`."""
    t0 = time.time(); TL = torus_level(vec, device); t, eh, E0, E1, gap, nup = TL['t'], TL['eh'], TL['E0'], TL['E1'], TL['gap'], TL['nup']
    N = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]; psi = None
    if N <= 18:
        psi = to_full(eh, nup, TL['V']); psi = psi[:, 0].copy() if psi.shape[1] == 1 else psi
    nb = {i: set() for i in range(N)}
    for i, j in bonds:
        nb[i].add(j); nb[j].add(i)
    tri = sorted({tuple(sorted((i, j, k))) for i in range(N) for j in nb[i] for k in nb[i] & nb[j]}); assert len(tri) == 2*N//3

    def hexagon():
        def grow(path):
            if len(path) == 6:
                ok = path[0] in nb[path[-1]] and all(path[a] not in nb[path[b]] for a in range(6) for b in range(a + 2, 6) if (a, b) != (0, 5))
                return path if ok else None
            for x in sorted(nb[path[-1]]):
                if x not in path and all(x not in nb[y] for y in path[:-1] if not (len(path) == 5 and y == path[0])):
                    got = grow(path + [x])
                    if got: return got
            return None
        return grow([0])
    res = dict(name=t['name'], N=N, T1=list(vec[0]), T2=list(vec[1]), bonds=bonds, E0=E0, E1=E1, gap=gap, baseline=-8*E0/(3*N), device=device,
               solver='edc_gpu.GPUEngine Lanczos + replay' if device == 'gpu' else 'edc.Engine product + ARPACK', state=STATE_INFO.get(t['name']), regions={}, sets={},
               seconds_states=round(time.time() - t0, 1))
    log(f'{t["name"]}: E0 = {E0:.9f}  E1 = {E1:.9f}  gap = {gap:.9f}  baseline -8E0/3N = {res["baseline"]:.6f}')
    j0 = sorted(nb[0])[0]; k0 = sorted(nb[0] & nb[j0])[0]; hx = hexagon()
    regions = {'one site': [0], 'one bond': [0, j0], 'one triangle': sorted([0, j0, k0]), 'bowtie (5)': [0] + sorted(nb[0])}
    if N > 24: del regions['one site'], regions['one bond']
    if hx: regions['hexagon (6)'] = hx
    if hx and seven: regions['hexagon + one tip (7)'] = hx + [sorted(nb[hx[0]] & nb[hx[1]])[0]]
    for name, A in regions.items():                                   # all operators of a region
        if 3*len(A) > N: continue
        t1 = time.time(); r = region_bound_sector(eh, nup, TL['V'], E0, bonds, A, device); r['seconds'] = round(time.time() - t1, 1); res['regions'][name] = r
        log(f'  all operators of {name:14s} spin-1 multiplets {r["spin1_multiplets"]:4d}  bound {r["bound"]:.6f} (gap + {r["bound"] - gap:.6f})  singlet check {r["singlet_check"]:.1e}  {r["seconds"]} s')
        if out: json.dump(res, open(out, 'w'), indent=1)
    if psi is not None and psi.ndim == 1:                             # operator lists translated over the whole torus (small tori)
        tv, _ = triangle_vector_ops(); Zm = Z1.astype(float); A2m = (np.kron(SP1, SM1) - np.kron(SM1, SP1)).astype(float)
        sets = {'V1: z_i on all sites': [(Zm, [i]) for i in range(N)]}
        sets['V2: V1 + A_ij on all bonds'] = sets['V1: z_i on all sites'] + [(A2m, [i, j]) for i, j in bonds]
        sets['V3: all spin-1 operators of every triangle'] = [(m.astype(float), list(x)) for x in tri for m in tv]
        sets['one triangle, listed operators (9)'] = [(m.astype(float), sorted([0, j0, k0])) for m in tv]
        for name, ops in sets.items():
            Phi = np.array([apply_local(psi, m, st, N) for m, st in ops]).T; G = Phi.T @ Phi; F = Phi.T @ eh.apply(Phi) - E0*G; lam, rk = gen_min(F, G)
            res['sets'][name] = dict(operators=len(ops), rank=rk, bound=lam); log(f'  {name:46s} operators {len(ops):4d} rank {rk:4d}  bound {lam:.6f} (gap + {lam - gap:.6f})')
        one = []
        for i in range(N):
            phi = apply_local(psi, Zm, [i], N); one.append(float(phi @ eh.apply(phi)[:, 0] - E0))
        res['one_site_per_site'] = dict(min=min(one), max=max(one), mean=float(np.mean(one)))
    res['seconds_total'] = round(time.time() - t0, 1)
    if out: json.dump(res, open(out, 'w'), indent=1)
    return res


def region_scan(vec, out=None, log=print, device='cpu', kmax=None, family='hexagon'):
    """Exploration: the best bound any spin-1 operator on a region A can give with the exact lowest singlet level,
    for a nested family of regions on one torus: hexagon + t of its six triangle tips (k = 6 + t), and the nine-site
    patch of the relaxation; k <= N/3 (kmax).  family='triangles': from a bowtie, add at each step the site that
    completes the most triangles (compact, triangle-rich shapes); 'both': both families.  Large regions matrix-free."""
    t0 = time.time(); TL = torus_level(vec, device); t, eh, E0, gap, nup = TL['t'], TL['eh'], TL['E0'], TL['gap'], TL['nup']
    N = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]; kmax = kmax or N//3
    nb = {i: set() for i in range(N)}
    for i, j in bonds:
        nb[i].add(j); nb[j].add(i)

    def hexagon():
        def grow(path):
            if len(path) == 6:
                ok = path[0] in nb[path[-1]] and all(path[a] not in nb[path[b]] for a in range(6) for b in range(a + 2, 6) if (a, b) != (0, 5))
                return path if ok else None
            for x in sorted(nb[path[-1]]):
                if x not in path and all(x not in nb[y] for y in path[:-1] if not (len(path) == 5 and y == path[0])):
                    got = grow(path + [x])
                    if got: return got
            return None
        return grow([0])
    hx = hexagon(); tips = [sorted((nb[hx[i]] & nb[hx[(i + 1) % 6]]) - set(hx))[0] for i in range(6)]
    regions = {f'hexagon + {m} tips ({6 + m})': hx + tips[:m] for m in range(0, 7) if 6 + m <= kmax}
    if family in ('triangles', 'both'):                                   # compact growth: from a bowtie, add the site completing most triangles
        tri = {tuple(sorted((i, j, l))) for i in range(N) for j in nb[i] for l in nb[i] & nb[j]}
        R = [0] + sorted(nb[0]); seq = {len(R): list(R)}
        while len(R) < kmax:
            cand = sorted({x for y in R for x in nb[y]} - set(R))
            score = lambda x: (sum(1 for t in tri if x in t and sum(v in R for v in t) == 2), sum(1 for y in nb[x] if y in R), -x)
            R = R + [max(cand, key=score)]; seq[len(R)] = list(R)
        if family == 'triangles': regions = {}
        regions.update({f'triangle growth ({k})': v for k, v in seq.items() if k >= 6})
    if 9 <= kmax:
        try:
            regions['nine-site patch (9)'] = torus_patch_sites(t)
        except AssertionError:
            pass
    res = dict(name=t['name'], N=N, E0=E0, gap=gap, device=device, state=STATE_INFO.get(t['name']), seconds_states=round(time.time() - t0, 1), regions={})
    log(f'{t["name"]}: E0 = {E0:.9f}  gap = {gap:.9f}  degeneracy {STATE_INFO[t["name"]]["degeneracy"]}  ({res["seconds_states"]} s)')
    for name, A in sorted(regions.items(), key=lambda kv: len(kv[1])):
        t1 = time.time(); r = region_bound_sector(eh, nup, TL['V'], E0, bonds, A, device); r['seconds'] = round(time.time() - t1, 1); res['regions'][name] = r
        log(f'  {name:26s} bound {r["bound"]:.6f} (gap + {r["bound"] - gap:.6f})  singlet check {r["singlet_check"]:.1e}  rank {r["schmidt_rank"]}  {r["seconds"]} s')
        if out: json.dump(res, open(out, 'w'), indent=1)
    return res


def scan(out=None, kinds=('C1', 'C2', 'C6', 'C6v'), levels=('site3', 'z3', 'pair', 'tri'), log=print, device='cpu'):
    """Threshold of every symmetry assumption x operator level; a passing state is checked just below each threshold."""
    if device == 'gpu':
        import cupy; Relaxation.xp = cupy
    pt = Patch(); res = dict(patch=dict(sites=SITES, bonds=BONDS, interior=U), solver='gapcert.ipm.solve_lmi', device=device, numpy=np.__version__, rows=[])
    for kind in kinds:
        for level in levels:
            for singlet in ((True, False) if level == 'tri' else (True,)):
                t0 = time.time(); rx = Relaxation(pt, kind, level, singlet=singlet); t1 = time.time(); lo, hi = rx.threshold(); t2 = time.time()
                if rx.undecided: log(f'{kind} {level}: bisection stopped at undecided points {rx.undecided}')
                below = rx.solve(lo - 1e-3); st = rx.residuals(below['rho'], lo - 1e-3)
                row = dict(symmetry=kind, level=level, operators=rx.k, singlet_condition=singlet, equalities=len(rx.eq), automorphisms=rx.n_aut, unknowns=len(rx.zidx) + len(rx.yidx) + len(rx.cE) + 2,
                           delta_passes=lo, delta_excluded=hi, undecided=rx.undecided, state_below=st, seconds_build=round(t1 - t0, 2), seconds_bisection=round(t2 - t1, 2))
                res['rows'].append(row); log(json.dumps(row))
                if out: json.dump(res, open(out, 'w'), indent=1)
    return res


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'validate': validate(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == 'ceilings':
        p, q, r, s = map(int, sys.argv[2].split(',')); ceilings(((p, q), (r, s)), sys.argv[3] if len(sys.argv) > 3 else None, device='gpu' if 'gpu' in sys.argv[4:] else 'cpu', seven='seven' in sys.argv[4:])
    elif cmd == 'scan': scan(sys.argv[2] if len(sys.argv) > 2 else None, device='gpu' if 'gpu' in sys.argv[3:] else 'cpu')
    elif cmd == 'regions':
        p, q, r, s_ = map(int, sys.argv[2].split(',')); region_scan(((p, q), (r, s_)), sys.argv[3] if len(sys.argv) > 3 else None, device='gpu' if 'gpu' in sys.argv[4:] else 'cpu',
                                                                  family=next((a.split('=')[1] for a in sys.argv[4:] if a.startswith('family=')), 'hexagon'))
    elif cmd == 'cert': write_certificate(sys.argv[2], sys.argv[3], Fraction(sys.argv[4]), sys.argv[5])
    else: print(__doc__)
