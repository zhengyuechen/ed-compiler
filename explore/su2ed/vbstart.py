#!/usr/bin/env python3
"""Nearest-neighbour valence-bond (NNVB) start vectors for su2ed Lanczos: what they save in full products.

Sector: momentum Gamma, total spin S = 0 (even N) or 1/2 (odd N: one free spin, like the 51-site target), and one parity
of the subgroup {E, C2} (C2 = R3, the 180-degree rotation): the sector layout of the 51-site plan.  Of the two parities
the one holding the lower ground state is used.

1. Coverings: every nearest-neighbour dimer covering (one monomer for odd N), one representative per translation orbit.
2. Each covering |V> = prod_dimers (|up_i dn_j> - |dn_i up_j>)/sqrt2 (x |up_m>) is converted into su2ed coordinates (adapted
   part bases, momentum Gamma, M = S highest weight): its S_z amplitudes per part-sector triple (u0, u1, u2) are
   transformed with the complete part bases of that S_z sector (all multiplets with t >= |m|, lowered to M = m) and
   recoupled with the Clebsch-Gordan tensor of every intermediate spin t12.  Every kagome bond joins two sublattices,
   so every dimer crosses two parts.  Then c = F x / |G| (the compact coordinates of the sector; F = |G| J^T).
   check: norm and energy of the projected covering against a brute-force S_z calculation (N <= 21).
3. VB space: Rayleigh-Ritz on span{c_r} -> psi0 (n_r products); expanded: span{c_r, H c_r, H^2 c_r} -> psi_exp
   (2 n_r more products).
4. Plain two-vector Lanczos (no reorthogonalisation, as in production) from a random start, psi0 and psi_exp: steps to
   energy errors 1e-4 ... 1e-12 and to residual estimates beta_n |s_n| 1e-2 ... 1e-10, against the exact sector ground
   state (Lanczos with stored vectors to 1e-14).

    python explore/su2ed/vbstart.py A1x A1y A2x A2y [maxsteps] [check] [noexp]"""
import sys, os, time, json
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symprod as SP

LOG = lambda *a: print(*a, flush=True)


def coverings(N, pairs, monomer):
    """All dimer coverings of the graph (pairs) with at most one monomer when monomer=True: list of (dimers, mono)."""
    nbr = [[] for _ in range(N)]
    for i, j in pairs:
        nbr[i].append(j); nbr[j].append(i)
    used = [False] * N; cur = []; out = []

    def rec(mono):
        try:
            i = used.index(False)
        except ValueError:
            if not monomer or mono is not None:
                out.append((tuple(cur), mono))
            return
        used[i] = True
        for j in nbr[i]:
            if not used[j]:
                used[j] = True; cur.append((i, j) if i < j else (j, i)); rec(mono); cur.pop(); used[j] = False
        if monomer and mono is None:
            rec(i)
        used[i] = False
    rec(None)
    return out


def translation_reps(covs, Nc, perm):
    """One covering per orbit of the translations (site a*Nc + x -> a*Nc + perm[c][x]); returns [(rep, orbit size)]."""
    seen = {}
    for dim, mono in covs:
        keys = []
        for c in range(Nc):
            m = lambda s: (s // Nc) * Nc + int(perm[c][s % Nc])
            d = tuple(sorted(tuple(sorted((m(i), m(j)))) for i, j in dim))
            keys.append((d, -1 if mono is None else m(mono)))
        k0 = min(keys)
        if k0 not in seen:
            seen[k0] = [(dim, mono), 0]
        seen[k0][1] += 1
    return [tuple(v) for v in seen.values()]


class Converter:
    """S_z amplitudes of a covering -> su2ed coordinates of the host (adapted part bases, momentum host.K)."""

    def __init__(self, H, AB):
        self.H, P = H, H.part
        self.P, self.n, self.tS = P, P.n, H.tS
        lowered = {t: P.lowered(t) for t in P.tS}
        # complete part bases of every S_z sector u (columns: t ascending with t >= |m|, inside t the adapted multiplets)
        self.U, self.toff = [{}, {}, {}], {}
        for u in range(P.n + 1):
            m = 2 * u - P.n
            ts = [t for t in P.tS if t >= abs(m) and P.m[t] > 0]
            off, o = {}, 0
            for t in ts:
                off[t] = o; o += P.m[t]
            self.toff[u] = off
            for a in range(3):
                cols = [lowered[t][m] @ AB.W[a][t] for t in ts]
                Ua = np.hstack(cols) if cols else np.zeros((len(P.sectors[u][0]), 0))
                assert Ua.shape[0] == Ua.shape[1] == len(P.sectors[u][0]), (u, Ua.shape)
                self.U[a][u] = np.ascontiguousarray(Ua.conj())
        self.cg = {}

    def coupled(self, t0, t1, t2, t12):
        key = (t0, t1, t2, t12)
        if key not in self.cg:
            self.cg[key] = S.coupled(t0, t1, t2, t12, self.tS)
        return self.cg[key]

    def __call__(self, dimers, mono):
        H, P, n = self.H, self.P, self.n
        nd = len(dimers)
        b = np.arange(1 << nd, dtype=np.int64)
        mask = np.zeros(1 << nd, np.int64); sign = np.ones(1 << nd)
        for d, (i, j) in enumerate(dimers):
            bit = (b >> d) & 1
            mask |= np.where(bit == 0, np.int64(1) << i, np.int64(1) << j)
            sign *= np.where(bit == 0, 1.0, -1.0)
        if mono is not None:
            mask |= np.int64(1) << mono
        sign /= 2.0 ** (nd / 2)
        full = (1 << n) - 1
        conf = [(mask >> (a * n)) & full for a in range(3)]
        u = [sum(((c >> x) & 1) for x in range(n)) for c in conf]
        key = (u[0] * (n + 1) + u[1]) * (n + 1) + u[2]
        Z = {}                                                     # (t0, t1, t2, t12) -> coefficient tensor over all k
        for kk in np.unique(key):
            sel = key == kk
            us = [int(u[a][sel][0]) for a in range(3)]
            idx = [np.searchsorted(P.sectors[us[a]][0], conf[a][sel]) for a in range(3)]
            D = [len(P.sectors[us[a]][0]) for a in range(3)]
            Psi = np.zeros(D)
            Psi[idx[0], idx[1], idx[2]] = sign[sel]
            X = np.einsum('ijk,ia,jb,kc->abc', Psi, self.U[0][us[0]], self.U[1][us[1]], self.U[2][us[2]], optimize=True)
            ms = [2 * us[a] - n for a in range(3)]
            offs = [self.toff[us[a]] for a in range(3)]
            for t0, o0 in offs[0].items():
                for t1, o1 in offs[1].items():
                    for t2, o2 in offs[2].items():
                        for t12 in S.couplings(t0, t1, t2, self.tS):
                            w = self.coupled(t0, t1, t2, t12)[(ms[0] + t0) // 2, (ms[1] + t1) // 2, (ms[2] + t2) // 2]
                            if abs(w) < 1e-15:
                                continue
                            blk = X[o0:o0 + P.m[t0], o1:o1 + P.m[t1], o2:o2 + P.m[t2]]
                            k_ = (t0, t1, t2, t12)
                            Z[k_] = Z[k_] + w * blk if k_ in Z else w * blk
        x = np.zeros(H.dim, complex)
        for lab, sh, o in H.blocks:
            (t0, k0), (t1, k1), (t2, k2), t12 = lab
            Zt = Z.get((t0, t1, t2, t12))
            if Zt is None:
                continue
            s0, s1, s2 = P.kslice[t0][k0], P.kslice[t1][k1], P.kslice[t2][k2]
            ph = np.exp(-1j * (H.phi[0][k0] + H.phi[1][k1] + H.phi[2][k2]))
            x[o:o + sh[0] * sh[1] * sh[2]] = (ph * Zt[s0, s1, s2]).ravel()
        # complex in general: the real (Theta-adapted) basis makes coefficients real only for inversion-symmetric states;
        # real and imaginary parts are both real vectors of the sector (the VB space is closed under cell inversion)
        return x


def sz_check(H, bonds, dimers, mono, tM):
    """Norm^2 and energy of the momentum-K projection of the covering, by brute force in the S_z sector tM (N <= 21)."""
    N, Nc = H.N, H.Nc
    nup = (N + tM) // 2
    import itertools as it
    confs = np.array([sum(1 << i for i in c) for c in it.combinations(range(N), nup)], np.int64)
    idx = {int(c): i for i, c in enumerate(confs)}
    rows, cols, vals = [], [], []
    for i, c in enumerate(confs):
        d = 0.0
        for (p, q) in bonds:
            bp, bq = (c >> p) & 1, (c >> q) & 1
            if bp == bq:
                d += 0.25
            else:
                d -= 0.25
                rows.append(idx[int(c ^ ((1 << p) | (1 << q)))]); cols.append(i); vals.append(0.5)
        rows.append(i); cols.append(i); vals.append(d)
    Hs = sps.csr_matrix((vals, (rows, cols)), shape=(len(confs),) * 2)
    v = np.zeros(len(confs))
    nd = len(dimers)
    for bb in range(1 << nd):
        m, s = 0, 1.0
        for d, (i, j) in enumerate(dimers):
            if (bb >> d) & 1:
                m |= 1 << j; s = -s
            else:
                m |= 1 << i
        if mono is not None:
            m |= 1 << mono
        v[idx[m]] += s / 2.0 ** (nd / 2)
    P = H.part
    k = P.ks[H.K]
    w = np.zeros(len(confs), complex)
    for c in range(Nc):
        perm = np.array([(s // Nc) * Nc + int(P.perm[c][s % Nc]) for s in range(N)])
        img = np.zeros(len(confs), np.int64)
        for s in range(N):
            img |= ((confs >> s) & 1) << int(perm[s])
        pos = np.array([idx[int(x)] for x in img])
        ph = np.exp(1j * (k[0] * P.cells[c][0] + k[1] * P.cells[c][1]))
        w[pos] += ph * v / Nc
    nrm = float(np.vdot(w, w).real)
    return nrm, float(np.vdot(w, Hs @ w).real / nrm)


def lanczos_trace(M, c0, steps):
    """Plain two-vector Lanczos from c0: lowest Ritz value and residual estimate after every step."""
    v = c0 / np.linalg.norm(c0); vp = None; b = 0.0
    al, be, th, rs = [], [], [], []
    for it in range(steps):
        w = M.matvec(v)
        a = float(v @ w); w = w - a * v
        if vp is not None:
            w = w - b * vp
        al.append(a); b = float(np.linalg.norm(w)); be.append(b)
        ev, U = sla.eigh_tridiagonal(np.array(al), np.array(be[:-1]), select='i', select_range=(0, 0))
        th.append(float(ev[0])); rs.append(float(b * abs(U[-1, 0])))
        if rs[-1] < 1e-11 or b < 1e-13:
            break
        vp, v = v, w / b
    return np.array(th), np.array(rs)


def first_below(a, thr):
    i = np.flatnonzero(a < thr)
    return int(i[0]) + 1 if len(i) else None


def ritz(M, C, tol=1e-12):
    """Lowest Ritz pair of H on span(columns of C) (C: n x r, Gram-orthonormalised with a relative cutoff)."""
    G = C.T @ C
    lam, U = np.linalg.eigh(G)
    keep = lam > tol * lam.max()
    Q = C @ (U[:, keep] / np.sqrt(lam[keep]))
    HQ = np.column_stack([M.matvec(np.ascontiguousarray(Q[:, j])) for j in range(Q.shape[1])])
    h = Q.T @ HQ; h = (h + h.T) / 2
    e, Y = np.linalg.eigh(h)
    psi = Q @ Y[:, 0]; psi /= np.linalg.norm(psi)
    return float(e[0]), psi, int(keep.sum())


def main():
    a = sys.argv[1:]
    A1, A2 = (int(a[0]), int(a[1])), (int(a[2]), int(a[3]))
    steps = int(a[4]) if len(a) > 4 and a[4].isdigit() else 600
    check, noexp = 'check' in a, 'noexp' in a
    t0 = time.time()
    E0 = S.KagomeSU2(A1, A2, Stot=0)
    N = E0.N; odd = N % 2 == 1; St = 0.5 if odd else 0
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    H = S.KagomeSU2(A1, A2, K=P.zero, Stot=St, part=P, Apart=AB.reduced())
    pairs = sorted({tuple(sorted(b)) for b in H.cl.bonds(1)})
    covs = coverings(N, pairs, odd)
    reps = translation_reps(covs, H.Nc, P.perm)
    LOG(f'kagome {N}: S = {St}, momentum-sector dim {H.dim:,}; {len(covs):,} coverings, {len(reps):,} translation representatives '
        f'({time.time() - t0:.1f} s)')
    conv = Converter(H, AB)
    Xc = np.empty((H.dim, len(reps)), complex)
    for r, ((dim, mono), sz) in enumerate(reps):
        Xc[:, r] = conv(dim, mono)
    X = np.hstack([Xc.real, Xc.imag])                    # real vectors spanning the projected VB space
    X = X[:, np.linalg.norm(X, axis=0) > 1e-12 * np.linalg.norm(X, axis=0).max()]
    LOG(f'converted ({time.time() - t0:.1f} s)')
    out = dict(cluster=[A1, A2], N=N, S=St, momentum_dim=int(H.dim), coverings=len(covs), reps=len(reps))
    if check:
        worst = 0.0
        for r in range(min(4, len(reps))):
            (dim, mono), sz = reps[r]
            nb, eb = sz_check(H, H.cl.bonds(1), dim, mono, H.tS)
            x = Xc[:, r]; nx = float(np.vdot(x, x).real)
            ex = float((x.real @ H.matvec(x.real) + x.imag @ H.matvec(x.imag))) / nx
            LOG(f'  check covering {r}: norm^2 {nx:.12f} vs S_z {nb:.12f}, energy {ex:.12f} vs S_z {eb:.12f}')
            worst = max(worst, abs(nx - nb) / nb, abs(ex - eb) / max(1.0, abs(eb)))
        assert worst < 1e-10, worst
        out['check_worst'] = worst
    # the two C2 parities: compact coordinates c = F x / |G| of the coverings; the two parities must hold all of x
    Ms = {}
    for irr in ('X0', 'X1'):
        M = SP.SU2Sym(A1, A2, P.zero, St, irr, backend='cpu', part=P, AB=AB, log=lambda *x: None, ops=['E', 'R3'])
        if M.n:
            Ms[irr] = M
    Cs = {irr: np.column_stack([M.Fm @ X[:, r] for r in range(X.shape[1])]) / len(M.little) for irr, M in Ms.items()}
    worst = 0.0
    for r in range(min(6, X.shape[1])):
        x = X[:, r]; nx = float(x @ x); ex = float(x @ H.matvec(x))
        n2 = sum(float(Cs[i][:, r] @ Cs[i][:, r]) for i in Ms)
        e2 = sum(float(Cs[i][:, r] @ Ms[i].matvec(np.ascontiguousarray(Cs[i][:, r]))) for i in Ms)
        worst = max(worst, abs(n2 - nx) / nx, abs(e2 - ex) / max(1.0, abs(ex)))
    LOG(f'  parity split of the coverings: norm and energy reproduced to {worst:.1e}')
    assert worst < 1e-10, worst
    out['parity_split_worst'] = worst
    best = None
    for irr, M in Ms.items():
        e, g, res, it = M.ground_state(steps=1500, tol=1e-14, seed=3)
        LOG(f'  parity {irr}: compact dim {M.n:,}, ground state {e:.14f} (residual {res:.1e}, {it} steps)')
        out[f'E0_{irr}'] = e
        if best is None or e < best[1]:
            best = (M, e, g, irr, res)
    M, E0v, gs, irr, res0 = best
    C = Cs[irr]
    keepc = np.linalg.norm(C, axis=0) > 1e-12
    C = C[:, keepc]
    out.update(irrep=irr, compact_dim=int(M.n), E0=E0v, gs_residual=res0, vb_vectors=int(C.shape[1]))
    starts = {}
    e_vb, psi0, rk = ritz(M, C)
    starts['vb'] = (psi0, e_vb, int(C.shape[1]))
    out['vb_rank'] = rk
    if not noexp:
        HC = np.column_stack([M.matvec(np.ascontiguousarray(C[:, j])) for j in range(C.shape[1])])
        H2C = np.column_stack([M.matvec(np.ascontiguousarray(HC[:, j])) for j in range(C.shape[1])])
        e_x, psix, rkx = ritz(M, np.hstack([C, HC, H2C]))
        starts['vb_expanded'] = (psix, e_x, 3 * int(C.shape[1]))
        out['vb_expanded_rank'] = rkx
    rnd = np.random.default_rng(11).standard_normal(M.n)
    starts['random'] = (rnd / np.linalg.norm(rnd), None, 0)
    Ethr = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12); Rthr = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)
    res = {}
    # the lowest levels and their vectors (dense for small sectors, else eigsh), to measure the weight of every start in
    # the whole ground space (the sector ground state can be degenerate: 21 sites, a doublet)
    if M.n <= 6000:
        Hd = np.column_stack([M.matvec(np.ascontiguousarray(np.eye(M.n)[:, j])) for j in range(M.n)])
        assert np.abs(Hd - Hd.T).max() < 1e-10 * np.abs(Hd).max()
        ed, Vd = np.linalg.eigh((Hd + Hd.T) / 2); ed, Vd = ed[:6], Vd[:, :6]
    else:
        import scipy.sparse.linalg as spl
        op = spl.LinearOperator((M.n, M.n), matvec=lambda v: M.matvec(np.ascontiguousarray(v, dtype=np.float64)), dtype=float)
        ed, Vd = spl.eigsh(op, k=6, which='SA', tol=1e-12, v0=np.random.default_rng(1).standard_normal(M.n), ncv=60)
        o = np.argsort(ed); ed, Vd = ed[o], Vd[:, o]
    gsp = np.flatnonzero(np.abs(ed - ed[0]) < 1e-8)
    out['lowest_levels'] = [float(v) for v in ed]; out['ground_degeneracy'] = int(len(gsp))
    for name, (c0, _, _) in starts.items():
        cn = c0 / np.linalg.norm(c0)
        out.setdefault('overlap2_lowest', {})[name] = [round(float((Vd[:, j] @ cn) ** 2), 6) for j in range(len(ed))]
        out.setdefault('ground_space_weight', {})[name] = float(sum((Vd[:, j] @ cn) ** 2 for j in gsp))
    LOG(f'  lowest levels {out["lowest_levels"]}; ground-space weights {out["ground_space_weight"]}')
    for name, (c0, e_start, cost) in starts.items():
        cn = c0 / np.linalg.norm(c0)
        rq = float(cn @ M.matvec(np.ascontiguousarray(cn)))
        LOG(f'  start {name}: Rayleigh quotient error {rq - E0v:.3e} (Ritz value error {None if e_start is None else e_start - E0v}), '
            f'|gs| {np.linalg.norm(gs):.6f}')
        e_start = rq if e_start is not None else None
        ov = float((gs @ cn) ** 2) / float(gs @ gs)
        th, rs = lanczos_trace(M, c0, steps)
        err = th - E0v
        res[name] = dict(start_energy_error=None if e_start is None else e_start - E0v, overlap2=ov, products_to_build=cost,
                         steps_run=int(len(th)), final_error=float(err[-1]), final_residual=float(rs[-1]),
                         steps_to_energy={f'{t:.0e}': first_below(err, t) for t in Ethr},
                         steps_to_residual={f'{t:.0e}': first_below(rs, t) for t in Rthr},
                         error_after_30=float(err[29]) if len(err) >= 30 else None,
                         residual_after_30=float(rs[29]) if len(rs) >= 30 else None)
        LOG(f'  start {name}: overlap^2 {ov:.6f}, start error {res[name]["start_energy_error"]}, energy steps '
            f'{res[name]["steps_to_energy"]}, residual steps {res[name]["steps_to_residual"]}')
    out['starts'] = res
    out['seconds'] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
