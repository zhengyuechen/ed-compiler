#!/usr/bin/env python3
"""edc.qcdmrg.lattice (real-space fermion cylinders, milestone M1) on the CPU engine against exact references.

Gate r0, free fermions: U = t_n = V = V_updn = t_c = 0, t, t', t'' random, open-x cylinders (theta_y 0 and pi): the DMRG
energy against the sum of the lowest single-particle levels of a hopping matrix built here from the lattice vectors
(not from edc.qcdmrg.lattice): < 1e-11.
Gate r1, the MPO: contracted on a whole (N_up, N_dn) sector and compared element by element with edc.hubbard.kron (the
same bond tables; kron builds every term operator by operator in its own basis, the up-then-down order): 2x4 and 3x4,
orders col and snake, open x and pbc_x, all ten terms on (t_c != V_updn with allow_su2_breaking); the three-band Emery
2x2 cylinder.  < 1e-12.  The Emery torus 2x2 (pbc_x) against edc.hubbard.emery.emery_model on the cuo2 cluster
(LatticeCluster), whole spectra of two sectors: < 1e-11 (gauge and bond conventions of emery.py).
Gate r2, DMRG against ED: 2x4 (4,4), (4,3) in col and snake, open and pbc_x; 3x4 (2,2), (2,1) open col and pbc_x snake
(--big: the other two of 3x4, with (3,2), (4,3)), the bond dimension at the
exact Schmidt rank, a random on-site potential (no degenerate ground state): |E - E_ED| < 1e-10, |<H> - E| < 1e-10, and
the one-body density matrix, <S_i . S_j>, <n_i n_j> and singlet pair-pair correlations of every nearest-neighbour bond
against the ED ground state (edc.qcdmrg.obs; ED observables by bit-string operators written here): < 1e-9 (the state
converges more slowly than the energy: 3x4 pbc_x snake (2,1) stays at 8.5e-11 after 20 extra sweeps; an error of the
contraction or of the MPO is many orders larger).  The Davidson residual is 1e-13, the SVD floor 1e-13, and ED is
converged to machine precision: the error of an eigenvector is about residual / gap, and the gap is 3e-3 on 2x4 (4,3) open.
Every run starts from init_determinants (a Neel product state with holes, model.neel).
Gate r3, the torus against edc.hubbard.sym (the image convention of vector_bonds): 3x4 torus (pbc_x, pbc_y; (2,2), (2,1),
--big also (3,3), (3,2)), all ten
terms with t'' and t''_n (on L_x = 3 the (2, 0) bond falls on a nearest-neighbour pair, on L_y = 4 (0, 2) and (0, -2)
fall on one pair), the lowest energy over all symmetry blocks: < 1e-10.  --big: the 4x4 torus, model L5e, N = 16, a
ladder of M: E(M) >= E_ED - 1e-10, decreasing towards E_ED = -9.533349227901352.
Gate r4, the open-x particle-hole identity, DMRG end to end: E_e(L + k) = E_h(L - k) + (U + 4 V_updn + 8 V) k
- 2 L_y (V_updn + 2 V), H_h the particle-hole image (t -> t + 2 t_n, t_n -> -t_n; t' -> -t' - 2 t'_n; t'' -> -t'' -
2 t''_n) with delta eps = V_updn + 2 V on the two edge columns: < 1e-10 for k = 0, 1, 2; without delta eps the error
has to exceed 0.05 t.  4x2 (--big: 2x4).
Gate r5, S^2: t_c = V_updn: <S^2> < 1e-6 at N = L, |<S^2> - 3/4| < 1e-6 at N = L -+ 1; V_updn without t_c raises
ValueError unless allow_su2_breaking.
Gate r6, the native momentum-space model (edc.qcdmrg.model.Model) on the 2x4 torus, plain t-U: the lowest energy over
the momenta against the lattice model: < 1e-11.
Gate fold, the Hermitian folding law of the lattice MPO (the tables mpo.adj, mpo.eta): L[adj(a)] = eta_a L[a]^T and the
same for R on a random MPS, every channel paired: < 1e-14 relative; channel tags only I, H, T+, T-, L, R; build_mpo(rdm=
True) raises NotImplementedError.
Gate branch, the pulse branch observable: pulse(measure=True) on 2x4 (4,4) (--big: 3x4 (3,3)) at two truncated M and at
the exact rank; dnf
= sum_x |n(x) after - n(x) before| (rung density) is reported for the calibration of model.branch_tol; at the exact rank
it has to be < 1e-8, and verdict3 CONVERGED (eps is floored at the closing tolerance).

    python tests/test_qcdmrg_lattice.py [--gate r0|r1|r2|r3|r4|r5|r6|fold|branch|all] [--big] [--json FILE]
"""
import argparse
import itertools
import json
import math
import sys
import time

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from edc.qcdmrg.lattice import RealSpaceHubbardModel, EmeryCylinderModel
from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg.model import Model
from edc.qcdmrg import obs
import edc.hubbard.kron as hk

FAIL = []
RESULTS = []
ALL10 = dict(t=1.0, tp=-0.27, tpp=0.11, tn=0.31, tnp=0.07, tnpp=-0.05, U=5.3, V=0.29, Vud=0.17, tc=0.23,
             allow_su2_breaking=True)
SU2 = dict(t=1.0, tp=0.07, tpp=-0.05, tn=0.54, tnp=0.05, tnpp=-0.07, U=12.93, V=0.11, Vud=0.09, tc=0.09)
L5E = dict(t=1.0, tp=0.07, tn=0.54, tnp=0.05, U=12.93, Vud=0.09, tc=0.09)
E_L5E_16 = -9.533349227901352                 # 4x4 torus, N = 16, edc.hubbard.sym, lowest over all symmetry blocks
FORBIDDEN = {'F', 'Fd', 'A', 'Ad', 'Cd', 'D', 'P', 'Pd', 'G', 'N'}


def check(name, value, tol, **extra):
    ok = bool(np.isfinite(value) and value < tol)
    print(f'  {"PASS" if ok else "FAIL"} {name}: {value:.3e} (< {tol:.0e})', flush=True)
    RESULTS.append(dict(name=name, value=float(value), tol=tol, ok=ok, **extra))
    if not ok:
        FAIL.append((name, float(value)))
    return ok


def note(name, **kw):
    print(f'  {name}: ' + ', '.join(f'{k} {v}' for k, v in kw.items()), flush=True)
    RESULTS.append(dict(name=name, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in kw.items()}))


# ------------------------------------------------------------------ references in the basis of edc.hubbard.kron
def kron_model(m):
    km = hk.HubbardModel(m.K)
    for (a, b), t in sorted(m.hop.items()):
        km.hop(a, b, t)
    if not km.hops:
        km.hop(0, 1, 0.0)
    km.U = 0.0
    for a in range(m.K):
        if m.U[a]:
            km.site_U(a, m.U[a])
        if m.eps[a]:
            km.site_eps(a, m.eps[a])
    for (a, b), v in sorted(m.tn.items()):
        km.corr_hop(a, b, v)
    for (a, b), v in sorted(m.V.items()):
        km.density(a, b, v)
    for (a, b), v in sorted(m.Vud.items()):
        km.density_ud(a, b, v)
    for (a, b), v in sorted(m.tc.items()):
        km.pair_hop(a, b, v)
    return km


def kron_sparse(km, nu, nd):
    """H of edc.hubbard.kron as a sparse matrix (index iu * len(dn) + id), checked against its own matvec."""
    e = hk.HubbardEngine(km, nu, nd)
    du, dd = e.du, e.dd
    Tu = sps.csr_matrix((e.tu[2], e.tu[1].astype(np.int64), e.tu[0]), shape=(du, du))
    Td = sps.csr_matrix((e.td[2], e.td[1].astype(np.int64), e.td[0]), shape=(dd, dd))
    H = sps.kron(Tu, sps.identity(dd), format='csr') + sps.kron(sps.identity(du), Td, format='csr')
    if hasattr(e, 'dg'):
        H = H + sps.diags(e.dg)
        if hasattr(e, '_x'):
            H = H + sps.csr_matrix((e._x[2], e._x[1], e._x[0]), shape=(e.dim, e.dim))
    else:
        cnt = np.bitwise_count(np.repeat(e.up, dd) & np.tile(e.dn, du)).astype(np.float64)
        H = H + sps.diags(km.U*cnt)
    H = H.tocsr()
    rng = np.random.default_rng(1)
    for _ in range(2):
        x = rng.standard_normal(e.dim); y = np.zeros(e.dim)
        e.matvec(x, y)
        assert np.max(np.abs(H @ x - y)) < 1e-11*max(1.0, np.max(np.abs(y))), 'kron sparse assembly'
    return H, e.up, e.dn


def kron_to_chain_sign(U, D, order, K):
    """Sign s with |u, d>_kron = s |chain configuration> (kron: all up operators by site, then all down; chain: site by
    site in chain order, up before down)."""
    pos = np.empty(K, dtype=np.int64); pos[order] = np.arange(K)
    O = np.zeros((len(U), 2*K))
    for a in range(K):
        O[:, a] = (U >> a) & 1
        O[:, K+a] = (D >> a) & 1
    m = np.arange(2*K)
    ck = 2*pos[m % K] + m // K                                        # chain key of kron mode m (site m % K, spin m // K)
    mask = (m[:, None] < m[None, :]) & (ck[:, None] > ck[None, :])
    inv = np.rint(np.sum((O @ mask)*O, axis=1)).astype(np.int64)
    return np.where(inv % 2, -1.0, 1.0)


def mpo_sparse(mpo, order, up, dn, K):
    """The MPO (output H) on the kron basis of one sector, by propagating every basis state through the site tensors."""
    du, dd = len(up), len(dn)
    U = np.repeat(up, dd); D = np.tile(dn, du); n = len(U)
    S = (((U[:, None] >> order[None, :]) & 1) + 2*((D[:, None] >> order[None, :]) & 1)).astype(np.int64)
    sign = kron_to_chain_sign(U, D, order, K)
    st = np.arange(n); ch = np.zeros(n, dtype=np.int64); oc = np.zeros(n, dtype=np.int64); val = np.ones(n)
    for p in range(K):
        W = mpo.W[p]
        wk = W.a.astype(np.int64)*4 + W.si
        ow = np.argsort(wk, kind='stable')
        cnt_all = np.bincount(wk, minlength=4*W.na)
        start_all = np.concatenate([[0], np.cumsum(cnt_all)[:-1]])
        rk = ch*4 + S[st, p]
        cnt = cnt_all[rk]
        rep = np.repeat(np.arange(len(st)), cnt)
        within = np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        widx = ow[np.repeat(start_all[rk], cnt) + within]
        st, ch = st[rep], W.b[widx].astype(np.int64)
        oc, val = oc[rep]*4 + W.so[widx], val[rep]*W.val[widx]
        key = (st*W.nb + ch)*(4**(p+1)) + oc
        uk, inv = np.unique(key, return_inverse=True)
        val = np.bincount(inv.ravel(), weights=val, minlength=len(uk))
        st = uk // (W.nb*4**(p+1)); ch = (uk // 4**(p+1)) % W.nb; oc = uk % 4**(p+1)
        keep = val != 0.0
        st, ch, oc, val = st[keep], ch[keep], oc[keep], val[keep]
    out = mpo.keys[K].index(('H',))
    keep = ch == out
    st, oc, val = st[keep], oc[keep], val[keep]
    u = np.zeros(len(oc), dtype=np.int64); d = np.zeros(len(oc), dtype=np.int64)
    for p in range(K):
        s = (oc >> (2*(K-1-p))) & 3
        u |= (s & 1) << order[p]; d |= ((s >> 1) & 1) << order[p]
    iu, id_ = np.searchsorted(up, u), np.searchsorted(dn, d)
    assert np.all(up[np.minimum(iu, du-1)] == u) and np.all(dn[np.minimum(id_, dd-1)] == d), 'MPO left the sector'
    row = iu*dd + id_
    return sps.csr_matrix((val*sign[row]*sign[st], (row, st)), shape=(n, n))


class EDObs:
    """<psi| prod(ops) |psi> for single-mode operators (site, spin, dagger) in written order, on the kron basis
    (modes: up by site, then down by site)."""

    def __init__(self, up, dn, K, psi):
        self.up, self.dn, self.K, self.psi = up, dn, K, psi
        du, dd = len(up), len(dn)
        self.bits = np.repeat(up, dd) | (np.tile(dn, du) << K)

    def __call__(self, ops):
        K = self.K
        b = self.bits.copy(); sg = np.ones(len(b)); ok = np.ones(len(b), dtype=bool)
        for site, spin, dag in reversed(ops):
            m = spin*K + site
            occ = (b >> m) & 1
            ok &= occ == (0 if dag else 1)
            sg *= 1.0 - 2.0*(np.bitwise_count(b & ((1 << m) - 1)) & 1)
            b = b ^ (1 << m)
        u, d = b[ok] & ((1 << K) - 1), b[ok] >> K
        row = np.searchsorted(self.up, u)*len(self.dn) + np.searchsorted(self.dn, d)
        return float(np.dot(self.psi[row], sg[ok]*self.psi[ok]))

    def matrix(self, fn, n1, n2):
        return np.array([[fn(i, j) for j in range(n2)] for i in range(n1)])


def ed_ground(H, k=2):
    # a fixed start vector: ARPACK's random one makes the reference differ at 1e-14 from run to run
    v0 = np.random.default_rng(0).standard_normal(H.shape[0])
    w, V = spla.eigsh(H, k=k, which='SA', tol=0, ncv=max(20, 2*k+1), v0=v0) if H.shape[0] > 400 else np.linalg.eigh(H.toarray())
    o = np.argsort(w)
    return w[o], V[:, o]


# ------------------------------------------------------------------ DMRG
def run_dmrg(m, nu, nd, order='col', M=4096, penalty=0.0, sweeps=12):
    # svd_floor 1e-13 (default 1e-11 relative to the largest singular value of a label): the dropped singular values
    # are the error of the state, and the correlations are first order in it (the energy is second order)
    eng = QCDMRG(m, nu, nd, 0, order=order, penalty=penalty, seed=3, svd_floor=1e-13)
    eng.init_determinants(m.neel(nu, nd), mix=1e-2, M=4)
    E = eng.run([(M, 2, 1e-5), (M, sweeps, 0.0)], etol=1e-13, tol=1e-13)
    return eng, E


def bonds_nn(m):
    """Nearest-neighbour bonds (a, b) of the single-band lattice (x and y), each pair once."""
    out = set()
    for x in range(m.Lx):
        for y in range(m.Ly):
            for dx, dy in ((1, 0), (0, 1)):
                nx, ny = x + dx, y + dy
                if nx >= m.Lx:
                    if not m.pbc_x:
                        continue
                    nx %= m.Lx
                if ny >= m.Ly:
                    if not m.pbc_y:
                        continue
                    ny %= m.Ly
                a, b = m.site(x, y), m.site(nx, ny)
                if a != b:
                    out.add((a, b))
    return sorted(out)


def converge_state(eng, M=4096, tol=1e-13, most=20):
    """Further alpha = 0 sweeps (two at a time, no stop on the energy) until the one-body density matrix changes by
    less than tol.  The energy stops changing long before the state (its error is second order in the state's, times
    the gap), so the energy criterion of run() can end the sweeps while the correlations still move at 1e-10."""
    G0 = obs.green(eng)
    n, d = 0, float('inf')
    while n < most:
        E = eng.run([(M, 2, 0.0)], etol=0.0, tol=1e-13)
        n += 2
        G1 = obs.green(eng)
        d = float(np.max(np.abs(G1 - G0)))
        G0 = G1
        if d < tol:
            break
    return E, n, d


def obs_case(name, eng, m, H, up, dn, tol=1e-9):
    """One-body density matrix, S_i.S_j, n_i n_j, pair-pair correlations of the DMRG state against ED."""
    w, V = ed_ground(H, 2)
    gap = float(w[1] - w[0])
    ed = EDObs(up, dn, m.K, V[:, 0])
    K = m.K
    t0 = time.time()
    envs = obs.norm_envs(eng)
    G = obs.green(eng, envs=envs); S = obs.spin_corr(eng, envs=envs); D = obs.dens_corr(eng, envs=envs)
    bl = bonds_nn(m)
    ref = [bl[0], next(b for b in bl if b[1] - b[0] != bl[0][1] - bl[0][0])] if len(bl) > 1 else bl
    P = obs.pair_corr(eng, ref, bl, envs=envs)
    nx = obs.rung_density(eng, envs=envs)
    tm = time.time() - t0
    Ge = np.array([[[ed(((i, s, True), (j, s, False))) for j in range(K)] for i in range(K)] for s in (0, 1)])
    def sdot(i, j):
        z = 0.0
        for s in (0, 1):
            for r in (0, 1):
                z += 0.25*(1 - 2*s)*(1 - 2*r)*ed(((i, s, True), (i, s, False), (j, r, True), (j, r, False)))
        z += 0.5*ed(((i, 0, True), (i, 1, False), (j, 1, True), (j, 0, False)))
        z += 0.5*ed(((i, 1, True), (i, 0, False), (j, 0, True), (j, 1, False)))
        return z
    def ndot(i, j):
        return sum(ed(((i, s, True), (i, s, False), (j, r, True), (j, r, False))) for s in (0, 1) for r in (0, 1))
    Se = ed.matrix(sdot, K, K); De = ed.matrix(ndot, K, K)
    def pp(a, b):
        z = 0.0
        for ca, oa in obs.singlet(*a):
            for cb, ob in obs.singlet(*b):
                z += ca*cb*ed(oa + tuple((s, sp, not d) for (s, sp, d) in reversed(ob)))
        return z
    Pe = np.array([[pp(a, b) for b in bl] for a in ref])
    ne = np.array([sum(Ge[s, i, i] for s in (0, 1) for i in range(K) if m.column_of[i] == x) for x in range(m.Lx)])/m.Ly
    sign = 1.0                                                        # the ED and DMRG vectors are unit vectors up to sign
    note(f'{name} ED gap', gap=gap, obs_seconds=round(tm, 2))
    check(f'{name} 1-RDM <c+_i c_j> vs ED', float(np.max(np.abs(G - Ge))), tol)
    check(f'{name} <S_i.S_j> vs ED', float(np.max(np.abs(S - Se))), tol)
    check(f'{name} <n_i n_j> vs ED', float(np.max(np.abs(D - De))), tol)
    check(f'{name} singlet pair-pair vs ED', float(np.max(np.abs(sign*P - Pe))), tol)
    check(f'{name} rung density n(x) vs ED', float(np.max(np.abs(nx - ne))), tol)
    return gap


# ------------------------------------------------------------------ gates
def gate_r0(big):
    rng = np.random.default_rng(10)
    cases = [(2, 4, 0.0, (2, 2)), (3, 4, math.pi, (2, 2))]
    if big:
        cases += [(3, 4, 0.0, (3, 2)), (3, 4, math.pi, (3, 3)), (3, 4, math.pi, (6, 5))]
    for Lx, Ly, th, (nu, nd) in cases:
        t, tp, tpp = 1.0, float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.2, 0.2))
        m = RealSpaceHubbardModel(Lx, Ly, t=t, tp=tp, tpp=tpp, theta_y=th)
        K = Lx*Ly
        h = np.zeros((K, K))
        for x in range(Lx):
            for y in range(Ly):
                for vecs, val in ((((1, 0), (0, 1)), t), (((1, 1), (1, -1)), tp), (((2, 0), (0, 2)), tpp)):
                    for dx, dy in vecs:
                        nx, ny = x + dx, y + dy
                        if not 0 <= nx < Lx:
                            continue
                        wrap = math.floor(ny/Ly)
                        sg = math.cos(th*wrap)
                        a, b = x*Ly + y, nx*Ly + ny % Ly
                        h[a, b] -= sg*val; h[b, a] -= sg*val
        e = np.linalg.eigvalsh(h)
        Eex = float(e[:nu].sum() + e[:nd].sum())
        for order in ('col', 'snake'):
            eng, E = run_dmrg(m, nu, nd, order)
            check(f'R0 free {Lx}x{Ly} theta_y {th:.3f} ({nu},{nd}) {order}: |E - sum eps|', abs(E - Eex), 1e-11, E=E,
                  E_exact=Eex)


def gate_r1(big):
    cases = []
    for Lx, sec in ((2, ((4, 4), (4, 3))), (3, ((2, 2), (3, 2)))):
        for pbc_x in (False, True):
            P = dict(ALL10)
            if pbc_x and Lx == 2:
                P.update(tpp=0.0, tnpp=0.0)                           # (2, 0) maps a site of L_x = 2 to itself
            for order in ('col', 'snake'):
                cases.append((f'{Lx}x4 {"pbc_x" if pbc_x else "open"} {order}', RealSpaceHubbardModel(Lx, 4, pbc_x=pbc_x, **P),
                              order, sec))
    em = EmeryCylinderModel(2, 2, tpd=1.3, tpp=0.65, tpp2=0.12, Ud=8.5, Up=4.1, Delta_pd=3.6, Vpd=0.6)
    for order in ('col', 'snake'):
        cases.append((f'Emery 2x2 {order}', em, order, ((2, 1), (2, 2))))
    try:
        RealSpaceHubbardModel(2, 4, pbc_x=True, tpp=0.1)
        check('R1 (2, 0) on L_x = 2 with pbc_x raises', 1.0, 0.5)
    except ValueError:
        check('R1 (2, 0) on L_x = 2 with pbc_x raises', 0.0, 0.5)
    for name, m, order, sectors in cases:
        km = kron_model(m)
        o = m.orbital_order(order)
        mpo = m.build_mpo(o)
        note(f'R1 {name} MPO', DW_max=max(mpo.DW), DW=mpo.DW)
        for nu, nd in sectors:
            Hk, up, dn = kron_sparse(km, nu, nd)
            Hm = mpo_sparse(mpo, o, up, dn, m.K)
            d = abs(Hm - Hk)
            check(f'R1 {name} ({nu},{nd}) max |H_MPO - H_kron|', float(d.max()) if d.nnz else 0.0, 1e-12, dim=Hk.shape[0])
    # Emery torus against emery.py on the cuo2 cluster: whole spectra
    import edc.lattice.clusters as LC
    import edc.hubbard.emery as hem
    PE = dict(tpd=1.3, tpp=0.65, tpp2=0.12, Ud=8.5, Up=4.1, Delta_pd=3.6, Vpd=0.6)
    cl = LC.LatticeCluster('cuo2', (2, 0), (0, 2))
    kw = hem.emery_model(cl, **PE)
    km = hk.HubbardModel(cl.N)
    for d in kw['bonds'].values():
        for (a, b), t in d.items():
            km.hop(a, b, t)
    for sites, val in kw['U_site'].values():
        for a in sites:
            km.site_U(a, val)
    for sites, val in kw['eps_site'].values():
        for a in sites:
            km.site_eps(a, val)
    for d in kw.get('V_pairs', {}).values():
        for (a, b), v in d.items():
            km.density(a, b, v)
    mt = EmeryCylinderModel(2, 2, pbc_x=True, **PE)
    for nu, nd in ((2, 1), (2, 2)):
        Hk, up, dn = kron_sparse(km, nu, nd)
        Hm = mpo_sparse(mt.build_mpo('col'), mt.orbital_order('col'), *kron_sparse(kron_model(mt), nu, nd)[1:], mt.K)
        wk = np.linalg.eigvalsh(Hk.toarray()); wm = np.linalg.eigvalsh(Hm.toarray())
        check(f'R1 Emery torus 2x2 ({nu},{nd}) spectrum vs edc.hubbard.emery on cuo2', float(np.max(np.abs(wk - wm))), 1e-11)


def r2_cases(big):
    out = []
    for pbc_x in (False, True):
        for order in ('col', 'snake'):
            out.append((2, pbc_x, order, ((4, 4), (4, 3))))
    out += [(3, False, 'col', ((2, 2), (2, 1))), (3, True, 'snake', ((2, 2), (2, 1)))]
    if big:
        out += [(3, False, 'snake', ((2, 2), (2, 1), (3, 2), (4, 3))), (3, True, 'col', ((2, 2), (2, 1), (3, 2)))]
    return out


def gate_r2(big):
    rng = np.random.default_rng(20)
    for Lx, pbc_x, order, secs in r2_cases(big):
        P = dict(ALL10)
        if pbc_x and Lx == 2:
            P.update(tpp=0.0, tnpp=0.0)
        eps = rng.uniform(-0.15, 0.15, Lx*4)
        m = RealSpaceHubbardModel(Lx, 4, pbc_x=pbc_x, eps=eps, **P)
        km = kron_model(m)
        for nu, nd in secs:
            name = f'R2 {Lx}x4 {"pbc_x" if pbc_x else "open"} {order} ({nu},{nd})'
            t0 = time.time()
            H, up, dn = kron_sparse(km, nu, nd)
            w, _ = ed_ground(H, 2)
            eng, E = run_dmrg(m, nu, nd, order)
            E, nsw, dG = converge_state(eng)
            tdm = time.time() - t0
            note(f'{name} state convergence', extra_sweeps=nsw, last_change_1rdm=dG)
            check(f'{name} |E_DMRG - E_ED|', abs(E - w[0]), 1e-10, E=E, E_ED=float(w[0]), seconds=round(tdm, 1),
                  bond=int(max(b.dims.sum() for b in eng.bonds)))
            check(f'{name} |<H> - E_DMRG|', abs(eng.energy() - E), 1e-10)
            obs_case(name, eng, m, H, up, dn)


def sym_kwargs(cl, P):
    """edc.hubbard.sym keyword arguments of the single-band model with t'' and t''_n (hubbard_model of b00c3cf; built
    from vector_bonds here when the installed hubbard_model has no tpp)."""
    import edc.hubbard.sym as hs
    try:
        return hs.hubbard_model(cl, **P)
    except TypeError:
        Q = {k: v for k, v in P.items() if k not in ('tpp', 'tnpp')}
        kw = hs.hubbard_model(cl, **Q)
        th = ((2, 0), (0, 2))
        if P.get('tpp'):
            kw['bonds']["T_t''"] = hs.vector_bonds(cl, th, P['tpp'])
        if P.get('tnpp'):
            kw.setdefault('tn_bonds', {})["T_tn''"] = hs.vector_bonds(cl, th, P['tnpp'])
        return kw


def sym_ground(cl, P, nu, nd):
    import edc.hubbard.sym as hs
    kw = sym_kwargs(cl, P)
    best = None
    for k, ir, fl, pops, mult in hs.sectors(cl, nu, nd):
        e = hs.HubbardSym(cl, nup=nu, ndn=nd, k=k, irrep=ir, flip=fl, point_ops=pops, stored=False, **kw)
        if e.dim:
            E = e.ground_energy(tol=1e-13)[0]
            best = E if best is None else min(best, E)
    return best


def gate_r3(big):
    import edc.lattice.square as el
    cl = el.Cluster((3, 0), (0, 4))
    P = dict(SU2)
    m = RealSpaceHubbardModel(3, 4, pbc_x=True, **P)
    for nu, nd in ((2, 2), (2, 1)) + (((3, 3), (3, 2)) if big else ()):
        Es = sym_ground(cl, P, nu, nd)
        for order in ('col', 'snake'):
            eng, E = run_dmrg(m, nu, nd, order)
            check(f'R3 torus 3x4 ({nu},{nd}) {order} |E_DMRG - E_sym|', abs(E - Es), 1e-10, E=E, E_sym=Es)
    if big:
        m = RealSpaceHubbardModel(4, 4, pbc_x=True, **L5E)
        eng = QCDMRG(m, 8, 8, 0, order='snake', seed=3)
        eng.init_determinants(m.neel(8, 8), mix=1e-2, M=4)
        prev = None
        for M in (256, 512, 1024, 2048):
            t0 = time.time()
            E = eng.run([(M, 2, 1e-5), (M, 4, 0.0)], etol=1e-10, tol=1e-9)
            note(f'R3 4x4 torus L5e N=16 M={M}', E=E, dE_ED=E - E_L5E_16, disc=eng.log[-1]['disc'],
                 seconds=round(time.time() - t0, 1))
            check(f'R3 4x4 L5e M={M} variational E - E_ED >= -1e-10', -(E - E_L5E_16), 1e-10)
            if prev is not None:
                check(f'R3 4x4 L5e M={M} E decreasing', E - prev, 1e-10)
            prev = E


def ph_models(Lx, Ly, P):
    e = RealSpaceHubbardModel(Lx, Ly, **P)
    w = P.get('Vud', 0.0) + 2*P.get('V', 0.0)
    Q = dict(P)
    Q.update(t=P['t'] + 2*P.get('tn', 0.0), tn=-P.get('tn', 0.0), tp=-P.get('tp', 0.0) - 2*P.get('tnp', 0.0),
             tnp=P.get('tnp', 0.0), tpp=-P.get('tpp', 0.0) - 2*P.get('tnpp', 0.0), tnpp=P.get('tnpp', 0.0))
    edge = np.array([w if x in (0, Lx-1) else 0.0 for x in range(Lx) for y in range(Ly)])
    return e, RealSpaceHubbardModel(Lx, Ly, eps=edge, **Q), RealSpaceHubbardModel(Lx, Ly, **Q), w


def gate_r4(big):
    geos = [(4, 2)] + ([(2, 4)] if big else [])
    for Lx, Ly in geos:
        P = dict(SU2)
        if Ly == 2:
            P.update(tpp=0.0, tnpp=0.0)                               # (0, 2) maps a site of L_y = 2 to itself
        e, h, h0, w = ph_models(Lx, Ly, P)
        L = Lx*Ly
        # the constant from the bond tables: H_e = H_h' + C - sum_a w_a n_a (hole side), w_a = U + sum_b (2 V + V_ud)
        wa = np.array(e.U, dtype=float)
        C = float(np.sum(e.U))
        for d, f in ((e.V, 2.0), (e.Vud, 1.0)):
            for (a, b), v in d.items():
                wa[a] += f*v; wa[b] += f*v
                C += 2*f*v
        wbulk = float(P['U']) + 4*(2*P['V'] + P['Vud'])                # coordination 4 (on L_x = 2 every column is an edge)
        assert np.allclose(wbulk - wa, h.eps), 'the edge potential of the tables differs from V_updn + 2 V'
        worst_no_edge = 0.0
        for k in (0, 1, 2):
            nu_e, nd_e = (L + k + 1)//2, (L + k)//2
            nu_h, nd_h = L - nu_e, L - nd_e
            Ee = run_dmrg(e, nu_e, nd_e, 'snake')[1]
            Eh = run_dmrg(h, nu_h, nd_h, 'snake')[1]
            Eh0 = run_dmrg(h0, nu_h, nd_h, 'snake')[1]
            const = C - wbulk*(nu_h + nd_h)
            design = (P['U'] + 4*P['Vud'] + 8*P['V'])*k - 2*Ly*(P['Vud'] + 2*P['V'])
            check(f'R4 {Lx}x{Ly} k={k} constant (tables) vs (U+4Vud+8V)k - 2Ly(Vud+2V)', abs(const - design), 1e-12)
            check(f'R4 {Lx}x{Ly} k={k} |E_e(L+k) - E_h+edge(L-k) - const|', abs(Ee - Eh - const), 1e-10, Ee=Ee, Eh=Eh)
            worst_no_edge = max(worst_no_edge, abs(Ee - Eh0 - const))
            note(f'R4 {Lx}x{Ly} k={k} without delta eps_edge', err=abs(Ee - Eh0 - const))
        check(f'R4 {Lx}x{Ly} negative: without delta eps_edge max error > 0.05 (value: 0.05 / error)', 0.05/worst_no_edge, 1.0)


def gate_r5(big):
    geos = [(2, 4)] + ([(3, 4)] if big else [])
    for Lx, Ly in geos:
        m = RealSpaceHubbardModel(Lx, Ly, **SU2)
        L = Lx*Ly
        for nu, nd, S in ((L//2, L//2, 0.0), (L//2, L//2 - 1, 0.5), (L//2 + 1, L//2, 0.5)):
            eng, E = run_dmrg(m, nu, nd, 'snake')
            s2 = eng.s2()
            check(f'R5 {Lx}x{Ly} ({nu},{nd}) tc = Vud |<S^2> - S(S+1)| (S = {S})', abs(s2 - S*(S+1)), 1e-6, S2=s2, E=E)
    P = dict(SU2); P['tc'] = 0.0
    try:
        RealSpaceHubbardModel(2, 4, **P)
        check('R5 Vud without tc raises ValueError', 1.0, 0.5)
    except ValueError:
        check('R5 Vud without tc raises ValueError', 0.0, 0.5)
    m = RealSpaceHubbardModel(2, 4, allow_su2_breaking=True, **P)
    eng, E = run_dmrg(m, 4, 4, 'snake')
    note('R5 2x4 tc = 0 (allow_su2_breaking) <S^2>', S2=eng.s2())


def gate_r6(big):
    Lx, Ly, t, U = 2, 4, 1.0, 4.0
    kx, ky = np.meshgrid(np.arange(Lx), np.arange(Ly), indexing='ij')
    mom = np.ravel_multi_index((kx.ravel(), ky.ravel()), (Lx, Ly))
    eps = -2*t*(np.cos(2*np.pi*kx.ravel()/Lx) + np.cos(2*np.pi*ky.ravel()/Ly))
    nat = Model(eps, np.ones(Lx*Ly), mom, (Lx, Ly), U, cells=Lx*Ly)
    lat = RealSpaceHubbardModel(Lx, Ly, t=t, U=U, pbc_x=True)
    for nu, nd in ((4, 4), (4, 3)):
        En = None
        for q in range(Lx*Ly):
            try:
                eng = QCDMRG(nat, nu, nd, q, seed=4)
            except ValueError:
                continue
            eng.init_random(M=8)
            E = eng.run([(4096, 3, 1e-4), (4096, 3, 1e-6), (4096, 12, 0.0)], etol=1e-13, tol=1e-11)
            En = E if En is None else min(En, E)
        El = run_dmrg(lat, nu, nd, 'snake')[1]
        check(f'R6 2x4 torus t-U ({nu},{nd}) |E_lattice - min_q E_native|', abs(El - En), 1e-11, E_lattice=El, E_native=En)


def gate_fold(big):
    for Lx, pbc_x in ((3, False), (3, True)):
        for order in ('col', 'snake'):
            m = RealSpaceHubbardModel(Lx, 4, pbc_x=pbc_x, **ALL10)
            for penalty in (0.0, 0.3):
                eng = QCDMRG(m, 3, 3, 0, order=order, penalty=penalty, seed=5)
                eng.init_random(M=6)
                mpo, K = eng.mpo, eng.K
                tags = {k[0] for ks in mpo.keys for k in ks}
                check(f'fold {Lx}x4 {"pbc_x" if pbc_x else "open"} {order} pen {penalty}: tags outside I H T+ T- L R',
                      float(len(tags - {'I', 'H', 'T+', 'T-', 'L', 'R'}) + len(tags & FORBIDDEN)), 0.5)
                unpaired = sum(int(np.sum(a < 0)) for a in mpo.adj)
                check(f'fold {Lx}x4 {"pbc_x" if pbc_x else "open"} {order} pen {penalty}: channels without adjoint',
                      float(unpaired), 0.5)
                L = [eng._left0()]
                for p in range(K):
                    L.append(eng.grow_left(L[-1], p))
                eng._build_right()
                err, scale = 0.0, 0.0
                for side, c, env in [('L', c, L[c]) for c in range(K+1)] + [('R', c, eng.R[c]) for c in range(1, K+1)]:
                    dims, n = env.lay.bond.dims, env.lay.bond.n
                    scale = max(scale, float(np.max(np.abs(env.data))) if env.data.size else 0.0)
                    for a in range(len(mpo.keys[c])):
                        b, eta = int(mpo.adj[c][a]), float(mpo.eta[c][a])
                        if b < 0:
                            continue
                        for l in range(n):
                            off = env.lay.off[a*n + l]
                            if off < 0:
                                continue
                            lp = int(env.lay.bra[a*n + l])
                            X = env.data[off:off+dims[lp]*dims[l]].reshape(dims[lp], dims[l])
                            off2 = env.lay.off[b*n + lp]
                            if off2 < 0 or int(env.lay.bra[b*n + lp]) != l:
                                err = max(err, float(np.max(np.abs(X))))
                                continue
                            Y = env.data[off2:off2+dims[l]*dims[lp]].reshape(dims[l], dims[lp])
                            err = max(err, float(np.max(np.abs(Y - eta*X.T))))
                check(f'fold {Lx}x4 {"pbc_x" if pbc_x else "open"} {order} pen {penalty}: L/R[adj(a)] = eta L/R[a]^T '
                      '(relative)', err/max(scale, 1e-300), 1e-14, DW_max=max(mpo.DW))
    m = RealSpaceHubbardModel(2, 4, **SU2)
    try:
        m.build_mpo(rdm=True)
        check('fold build_mpo(rdm=True) raises NotImplementedError', 1.0, 0.5)
    except NotImplementedError:
        check('fold build_mpo(rdm=True) raises NotImplementedError', 0.0, 0.5)
    for Ly in (4, 6, 8):                                              # channel counts (reported)
        for P, tag in ((dict(SU2, tpp=0.0, tnpp=0.0), 'no t\'\''), (SU2, 'with t\'\'')):
            m = RealSpaceHubbardModel(4, Ly, **P)
            note(f'D_W 4x{Ly} col {tag}', DW_max=max(m.build_mpo('col').DW), DW_max_snake=max(m.build_mpo('snake').DW))
    em = EmeryCylinderModel(3, 4)
    note('D_W Emery 3x4 col', DW_max=max(em.build_mpo('col').DW))


def gate_branch(big):
    Lx, Ly, nu, nd = (3, 4, 3, 3) if big else (2, 4, 4, 4)
    m = RealSpaceHubbardModel(Lx, Ly, eps=np.linspace(-0.05, 0.05, Lx*Ly), **SU2)
    for M in (16, 48, 4096):
        eng, E = run_dmrg(m, nu, nd, 'snake', M=M)
        r = eng.pulse(M, alpha=1e-4, measure=True, kappa=1.0)
        note(f'branch {Lx}x{Ly} ({nu},{nd}) M={M} pulse', dnf=r['dnf'], dS2=r['dS2'], drop=r['drop'], verdict3=r['verdict3'],
             branch_tol=m.branch_tol)
        if M == 4096:
            check('branch exact rank: dnf (rung density) after a pulse', r['dnf'], 1e-8)
            check('branch exact rank: verdict3 CONVERGED (eps floor etol)', 0.0 if r['verdict3'] == 'CONVERGED' else 1.0, 0.5)


GATES = dict(r0=gate_r0, r1=gate_r1, r2=gate_r2, r3=gate_r3, r4=gate_r4, r5=gate_r5, r6=gate_r6, fold=gate_fold,
             branch=gate_branch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', default='all', choices=list(GATES) + ['all'])
    ap.add_argument('--big', action='store_true', help='also the large cases (3x4 at half filling, 4x4 torus L5e)')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    t0 = time.time()
    for name, fn in GATES.items():
        if a.gate in (name, 'all'):
            print(f'gate {name}', flush=True)
            t1 = time.time()
            fn(a.big)
            print(f'gate {name}: {time.time() - t1:.1f} s', flush=True)
    print(f'{len(FAIL)} failures, {time.time() - t0:.1f} s', flush=True)
    for f in FAIL:
        print('  FAIL', f)
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(dict(gate=a.gate, big=a.big, failures=len(FAIL), results=RESULTS), fh, indent=1)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
