#!/usr/bin/env python3
"""edc.ed.star checked against an independent route: geometry and C6v from positions written out here, the isolated
star from a dense 4096 x 4096 Hamiltonian built here, reduced density matrices from full-space vectors traced here.
Needs the compiled engine (EngineH, torus_level); run from the repository root with PYTHONPATH=src:. on a compute node."""
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (ROOT, os.path.join(ROOT, 'src')):
    if d not in sys.path:
        sys.path.insert(0, d)

import edc.ed.star as st                                                    # noqa: E402
from gapcert.local import CENTRE, EngineH, position, torus_level           # noqa: E402

K = 12
A1 = np.array([1.0, 0.0]); A2 = np.array([0.5, math.sqrt(3)/2]); OFF = [np.zeros(2), A1/2, A2/2]
# character table written out here (B1 even under sigma_v), columns E, C6, C3, C2, sigma_v, sigma_d
TABLE = {'A1': (1, 1, 1, 1, 1, 1), 'A2': (1, 1, 1, 1, -1, -1), 'B1': (1, -1, 1, -1, 1, -1), 'B2': (1, -1, 1, -1, -1, 1),
         'E1': (2, 1, -1, -2, 0, 0), 'E2': (2, -1, -1, 2, 0, 0)}
CLASS_OF = [0, 1, 2, 3, 2, 1, 4, 5, 4, 5, 4, 5]                             # element g -> column of TABLE


# ---------------------------------------------------------------------------------------------------------------------
# reference constructions (no edc.ed.star code)
def ref_positions():
    """Star sites relative to the hexagon centre: hexagon site k at 60k degrees (radius 1/2), tip k at 60k + 30 (sqrt 3/2)."""
    u = lambda deg: np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    return np.array([0.5*u(60*k) for k in range(6)] + [math.sqrt(3)/2*u(60*k + 30) for k in range(6)])


def ref_bonds():
    return sorted({tuple(sorted(b)) for k in range(6) for b in ((k, (k + 1) % 6), (k, 6 + k), ((k + 1) % 6, 6 + k))})


def ref_c6v():
    """perm[g][i]: g = 0..5 rotation by 60g, g = 6 + k reflection in the line at 30k degrees."""
    pos = ref_positions(); out = []
    for g in range(12):
        if g < 6:
            c, s = math.cos(math.pi*g/3), math.sin(math.pi*g/3); M = np.array([[c, -s], [s, c]])
        else:
            t = 2*math.radians(30*(g - 6)); M = np.array([[math.cos(t), math.sin(t)], [math.sin(t), -math.cos(t)]])
        d = np.linalg.norm((pos @ M.T)[:, None, :] - pos[None, :, :], axis=2); assert (d.min(axis=1) < 1e-12).all()
        out.append(d.argmin(axis=1).tolist())
    return out


def bits(a, n, i):
    return (a >> (n - 1 - i)) & 1                                            # site 0 = high bit


def perm_codes(perm, n=K):
    """Code of U_g|a>: the spin of site i moves to site perm[i]."""
    a = np.arange(1 << n); img = np.zeros_like(a)
    for i in range(n):
        img += bits(a, n, i) << (n - 1 - perm[i])
    return img


def dense_heisenberg(n, bonds, weights=None):
    """sum_b w_b S_i.S_j = sum_b w_b (P_ij/2 - 1/4) on the full 2^n space."""
    a = np.arange(1 << n); H = np.zeros((1 << n, 1 << n))
    for c, (i, j) in enumerate(bonds):
        w = 1.0 if weights is None else weights[c]; d = bits(a, n, i) ^ bits(a, n, j)
        sw = a ^ ((d << (n - 1 - i)) | (d << (n - 1 - j))); H[sw, a] += 0.5*w; H[a, a] -= 0.25*w
    return H


def dense_s2(n):
    """S_tot^2 = 3n/4 + sum_{i<j} (P_ij - 1/2)."""
    return dense_heisenberg(n, [(i, j) for i in range(n) for j in range(i + 1, n)])*2 + 0.75*n*np.eye(1 << n)


def sz_blocks(n=K):
    pc = sum(bits(np.arange(1 << n), n, i) for i in range(n))
    return {p: np.nonzero(pc == p)[0] for p in range(n + 1)}


def singlets(pairs, n=K):
    a = np.arange(1 << n); v = np.ones(1 << n)
    for i, j in pairs:
        bi, bj = bits(a, n, i), bits(a, n, j); v *= np.where(bi == bj, 0.0, np.where(bi == 1, 1.0, -1.0))/math.sqrt(2)
    return v


def partial_trace(vecs, A, n):
    """Uniform mixture of the full-space columns, reduced to the ordered sites A (A[0] = high bit)."""
    rest = [s for s in range(n) if s not in A]; rho = 0
    for c in range(vecs.shape[1]):
        M = vecs[:, c].reshape((2,)*n).transpose(list(A) + rest).reshape(1 << len(A), -1); rho = rho + M @ M.T
    return rho/vecs.shape[1]


def engine_to_full(eh, nup, V):
    """Sector vectors of the engine (bit i of eh.st = site i) as full-space vectors with site 0 = high bit."""
    s = np.asarray(eh.st[nup]); idx = np.zeros(len(s), dtype=np.int64)
    for i in range(eh.n):
        idx |= ((s >> i) & 1) << (eh.n - 1 - i)
    V = V.get() if hasattr(V, 'get') else np.asarray(V); out = np.zeros((1 << eh.n, V.shape[1])); out[idx] = V
    return out


def blocks_to_full(rho, k):
    blk = sz_blocks(k); out = np.zeros((1 << k, 1 << k))
    for p, R in rho.items():
        out[np.ix_(blk[p], blk[p])] = R
    return out


def check_density_matrix(rho, k, tol=1e-12):
    full = blocks_to_full(rho, k)
    assert abs(np.trace(full) - 1) < tol, np.trace(full)
    assert np.abs(full - full.T).max() < tol
    assert np.linalg.eigvalsh(full).min() > -tol


_ISO = {}


def iso_spectrum():
    """Dense Hamiltonian of the isolated star (reference bonds), its blocks and the full spectrum, cached."""
    if not _ISO:
        H = dense_heisenberg(K, ref_bonds()); blk = sz_blocks(); eig = {p: np.linalg.eigh(H[np.ix_(c, c)]) for p, c in blk.items()}
        _ISO.update(H=H, blocks=blk, eig=eig, w=np.sort(np.concatenate([e[0] for e in eig.values()])))
    return _ISO


# ---------------------------------------------------------------------------------------------------------------------
# geometry and C6v
def test_star_geometry():
    sites, bonds = st.star(); pos = ref_positions()
    assert len(sites) == 12 and len(set(sites)) == 12
    for i, (x, y, a) in enumerate(sites):
        r = x*A1 + y*A2 + OFF[a]
        assert np.abs(r - CENTRE - pos[i]).max() < 1e-12, (i, sites[i])
        assert np.abs(position(sites[i]) - r).max() < 1e-12
    near = sorted((i, j) for i in range(12) for j in range(i + 1, 12) if abs(np.linalg.norm(pos[i] - pos[j]) - 0.5) < 1e-9)
    assert near == ref_bonds() and len(near) == 18
    assert bonds == ref_bonds()
    assert sum(1 for i, j in bonds if i < 6 and j < 6) == 6 and sum(1 for i, j in bonds if j >= 6) == 12


def test_c6v_order_and_group():
    P = st.c6v(); assert P == ref_c6v()
    comp = lambda g, h: [P[g][P[h][i]] for i in range(12)]                     # g after h
    assert P[0] == list(range(12))
    for g in range(12):
        for h in range(12):
            assert comp(g, h) in P
    order = []
    for g in range(12):
        x, n = P[g], 1
        while x != P[0]:
            x = [P[g][i] for i in x]; n += 1
        order.append(n)
    assert order == [1, 6, 3, 2, 3, 6] + [2]*6
    inv = [next(h for h in range(12) if comp(g, h) == P[0]) for g in range(12)]
    classes = sorted({tuple(sorted({P.index(comp(P.index(comp(h, g)), inv[h])) for h in range(12)})) for g in range(12)})
    assert classes == sorted(tuple(c) for c in st.CLASSES)
    for k in range(6):
        fixed = [i for i in range(12) if P[6 + k][i] == i]
        assert len(fixed) == 2 and all((i < 6) == (k % 2 == 0) for i in fixed), (k, fixed)


# ---------------------------------------------------------------------------------------------------------------------
# isolated star
def test_isolated_spectrum_reference():
    S = iso_spectrum(); w = S['w']
    assert len(w) == 4096 and abs(w.sum()) < 1e-9 and abs(np.trace(S['H'])) < 1e-12
    assert abs(w[0] + 4.5) < 1e-10 and int((np.abs(w + 4.5) < 1e-9).sum()) == 2
    phi = np.stack([singlets([(k, 6 + k) for k in range(6)]), singlets([((k + 1) % 6, 6 + k) for k in range(6)])], axis=1)
    assert np.abs(phi - st.pinwheels()).max() < 1e-15
    assert np.abs(S['H'] @ phi + 4.5*phi).max() < 1e-12
    ov = float(phi[:, 0] @ phi[:, 1]); assert abs(abs(ov) - 1/32) < 1e-14, ov
    G = np.zeros((4096, 2)); c = 0
    for p, (e, v) in S['eig'].items():
        for j in np.nonzero(np.abs(e + 4.5) < 1e-9)[0]:
            G[S['blocks'][p], c] = v[:, j]; c += 1
    Q, _ = np.linalg.qr(phi); assert np.abs(G @ G.T - Q @ Q.T).max() < 1e-10          # level = span of the pinwheels
    s2 = np.linalg.eigvalsh(G.T @ dense_s2(K) @ G); assert np.abs(s2).max() < 1e-10
    print(f'  isolated: E0 {w[0]:.15f}  sum {w.sum():.2e}  pinwheel overlap {ov:+.10f}')


def test_isolated_module():
    rec, blocks = st.isolated(); w = np.sort(np.concatenate([b[1] for b in blocks.values()]))
    assert abs(rec['E0'] + 4.5) < 1e-10 and abs(w.sum()) < 1e-9
    assert np.abs(w - iso_spectrum()['w']).max() < 1e-10, np.abs(w - iso_spectrum()['w']).max()
    g = rec['ground_level']; assert g['dimension'] == 2 and g['dims_by_p'] == {6: 2} and g['spin'] == {'0.0': 2}
    assert g['c6v'] == {'0.0': {'A1': 1, 'A2': 1}}, g['c6v']                      # rotations fix each pinwheel, mirrors swap them
    pw = rec['pinwheel']; assert abs(abs(pw['overlap']) - 1/32) < 1e-14 and max(pw['residual_H_plus_4_5']) < 1e-10
    assert min(pw['weight_in_ground_level']) > 1 - 1e-10 and rec['lower_bound']['satisfied']
    assert sum(L['dimension'] for L in rec['levels']) == 4096
    print(f"  isolated(): {len(rec['levels'])} levels, max |E - dense| {np.abs(w - iso_spectrum()['w']).max():.1e}")


# ---------------------------------------------------------------------------------------------------------------------
# multiplets
def _check_groups(groups, blocks, eig):
    """Spin content from S^2 and C6v content from traces of U_g, both on the full-space vectors of every group."""
    S2 = dense_s2(K); U = [perm_codes(p) for p in ref_c6v()]; total = 0
    for G in groups:
        V = np.zeros((4096, G['dimension']))
        for c, (p, j) in enumerate(G['members']):
            V[blocks[p], c] = eig[p][1][:, j]
        s = np.linalg.eigvalsh(V.T @ S2 @ V); twoS = np.rint(np.sqrt(1 + 4*s) - 1).astype(int)
        assert np.abs(twoS*(twoS + 2)/4 - s).max() < 1e-8
        spin = {str(t/2): int((twoS == t).sum())//(t + 1) for t in np.unique(twoS)}
        assert G['spin'] == spin, (G['value'], G['spin'], spin)
        for g in range(12):
            tr = float(np.trace(V[U[g]].T @ V))                                  # tr(V^T U_g V)
            want = sum((float(S) * 2 + 1)*n*TABLE[r][CLASS_OF[g]] for S, irr in G['c6v'].items() for r, n in irr.items())
            assert abs(tr - want) < 1e-8, (G['value'], g, tr, want)
        for S, irr in G['c6v'].items():
            assert sum(n*TABLE[r][0] for r, n in irr.items()) == G['spin'][S]
        total += G['dimension']
    assert total == 4096


def test_multiplets_isolated_H():
    S = iso_spectrum(); groups = st.multiplets(S['eig'], 1e-9)
    assert abs(groups[0]['value'] + 4.5) < 1e-10 and groups[0]['dimension'] == 2
    assert groups[0]['spin'] == {'0.0': 2} and groups[0]['c6v'] == {'0.0': {'A1': 1, 'A2': 1}}
    _check_groups(groups, S['blocks'], S['eig'])
    # summed over the levels: the SU(2) x C6v content of the 12 spins, from fixed points of the permutations
    a = np.arange(4096); pc = sum(bits(a, K, i) for i in range(K)); U = [perm_codes(p) for p in ref_c6v()]
    for twoS in range(0, K + 1, 2):
        p = (K + twoS)//2
        chi = [int(((U[g] == a) & (pc == p)).sum()) - int(((U[g] == a) & (pc == p + 1)).sum()) for g in range(12)]
        want = {r: sum(TABLE[r][CLASS_OF[g]]*chi[g] for g in range(12))//12 for r in TABLE}
        got = {r: 0 for r in TABLE}
        for G in groups:
            for r, n in G['c6v'].get(str(twoS/2), {}).items():
                got[r] += n
        assert got == want, (twoS, got, want)
    print(f'  multiplets(H): {len(groups)} levels')


def test_multiplets_generic_operator():
    """H + 0.37 (hexagon bonds) - 0.21 (tip bonds of one chirality): SU(2) and C6v invariant, fewer accidental degeneracies."""
    bonds = ref_bonds(); wts = [1.37 if j < 6 else (0.79 if (j - 6) == i else 1.0) for i, j in bonds]
    O = dense_heisenberg(K, bonds, wts); blk = sz_blocks(); eig = {p: np.linalg.eigh(O[np.ix_(c, c)]) for p, c in blk.items()}
    for g in ref_c6v()[:6]:
        u = perm_codes(g); assert np.abs(O[np.ix_(u, u)] - O).max() < 1e-12          # rotations only: chirality breaks mirrors
    groups = st.multiplets(eig, 1e-9)
    # mirrors are not symmetries here: check only the spin content and dimensions
    S2 = dense_s2(K); total = 0
    for G in groups:
        V = np.zeros((4096, G['dimension']))
        for c, (p, j) in enumerate(G['members']):
            V[blk[p], c] = eig[p][1][:, j]
        s = np.linalg.eigvalsh(V.T @ S2 @ V); twoS = np.rint(np.sqrt(1 + 4*s) - 1).astype(int)
        assert G['spin'] == {str(t/2): int((twoS == t).sum())//(t + 1) for t in np.unique(twoS)}
        total += G['dimension']
    assert total == 4096
    # C6v-invariant perturbation: hexagon bonds only
    wts = [1.37 if j < 6 else 1.0 for i, j in bonds]; O = dense_heisenberg(K, bonds, wts)
    eig = {p: np.linalg.eigh(O[np.ix_(c, c)]) for p, c in blk.items()}; groups = st.multiplets(eig, 1e-9)
    _check_groups(groups, blk, eig)
    print(f'  multiplets(generic): {len(groups)} levels')


# ---------------------------------------------------------------------------------------------------------------------
# c6v_average, bond_energies, top_cuts
def random_blocks(seed=0):
    rng = np.random.default_rng(seed); out = {}
    for p, c in sz_blocks().items():
        X = rng.standard_normal((len(c), len(c))); out[p] = X @ X.T
    tr = sum(np.trace(R) for R in out.values())
    return {p: R/tr for p, R in out.items()}


def test_c6v_average():
    rho = random_blocks(); avg, worst = st.c6v_average(rho); full = blocks_to_full(avg, K)
    assert worst > 1e-3
    for g in ref_c6v():
        u = perm_codes(g); Rg = np.empty_like(full); Rg[np.ix_(u, u)] = full          # U_g rho U_g^T
        assert np.abs(Rg - full).max() < 1e-14
    assert abs(np.trace(full) - 1) < 1e-12
    again, w2 = st.c6v_average(avg)
    assert w2 < 1e-12 and max(np.abs(again[p] - avg[p]).max() for p in avg) < 1e-15
    # projection: the average equals (1/12) sum_g U_g rho U_g^T built here
    raw = blocks_to_full(rho, K); ref = 0
    for g in ref_c6v():
        u = perm_codes(g); Rg = np.empty_like(raw); Rg[np.ix_(u, u)] = raw; ref = ref + Rg/12
    assert np.abs(ref - full).max() < 1e-15


def test_bond_energies_pinwheel():
    phi = st.pinwheels()[:, 0]; blk = sz_blocks(); rho = {p: np.outer(phi[c], phi[c]) for p, c in blk.items()}
    bonds = ref_bonds(); e = st.bond_energies(rho, bonds)
    for (i, j), x in zip(bonds, e):
        want = -0.75 if (j == i + 6) else 0.0                                      # singlet (k, 6 + k); other bonds join two singlets
        assert abs(x - want) < 1e-14, (i, j, x)
    # generic state: sum over bonds equals tr(rho H) with the dense H
    rho = random_blocks(3); e = st.bond_energies(rho, bonds)
    assert abs(sum(e) - np.trace(blocks_to_full(rho, K) @ iso_spectrum()['H'])) < 1e-12
    for b in ((0, 7), (6, 9), (2, 11)):                                            # pairs that are not bonds, any order of sites
        x = st.bond_energies(rho, [b])[0]; Hb = dense_heisenberg(K, [b])
        assert abs(x - np.trace(blocks_to_full(rho, K) @ Hb)) < 1e-13


def test_top_cuts():
    groups = [dict(dimension=d, value=v) for d, v in zip((1, 3, 2, 5), (0.5, 0.3, 0.2, 0.1))]
    c = st.top_cuts(groups, (1, 2, 4, 5, 11, 12))
    assert c['1'] == dict(K_kept=1, last_value=0.5, gap_to_next=0.5 - 0.3)
    assert c['2'] == dict(K_kept=4, last_value=0.3, gap_to_next=0.3 - 0.2)
    assert c['4']['K_kept'] == 4 and c['5']['K_kept'] == 6 and abs(c['5']['gap_to_next'] - 0.1) < 1e-15
    assert c['11'] == dict(K_kept=11, last_value=0.1, gap_to_next=None)
    assert c['12'] == dict(K_kept=11, last_value=0.1, gap_to_next=None)


# ---------------------------------------------------------------------------------------------------------------------
# region_rdm
def test_region_rdm_mixture_small():
    """Hand-made orthonormal columns in one sector of a 10-site ring: uniform mixture, any region order."""
    n = 10; eh = EngineH(n, [(i, (i + 1) % n) for i in range(n)] + [(0, 5), (2, 7)]); nup = 4; eh.sector(nup)
    rng = np.random.default_rng(1); dim = len(eh.st[nup])
    for da in (1, 3):
        V, _ = np.linalg.qr(rng.standard_normal((dim, da)))
        for A in ([7, 2, 9, 0, 4], [3, 8, 1, 6, 0, 5, 9]):
            rho = st.region_rdm(eh, nup, V, A); ref = partial_trace(engine_to_full(eh, nup, V), A, n)
            assert np.abs(blocks_to_full(rho, len(A)) - ref).max() < 1e-14, (da, A)
            check_density_matrix(rho, len(A))


def test_region_rdm_torus12():
    """12-site torus (2,0),(0,2): own dense H, own lowest S_z = 0 level, own partial trace."""
    TL = torus_level(((2, 0), (0, 2)), 'cpu'); t = TL['t']; n = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]
    H = dense_heisenberg(n, bonds); blk = sz_blocks(n)
    w0, v0 = np.linalg.eigh(H[np.ix_(blk[6], blk[6])]); w1 = np.linalg.eigvalsh(H[np.ix_(blk[7], blk[7])])
    E0 = w0[0]; lev = np.nonzero(np.abs(w0 - E0) < 1e-8)[0]
    assert np.abs(w1 - E0).min() > 1e-6                                           # lowest S_z = 0 level has no S_z = 1 partner: singlets
    assert abs(TL['E0'] - E0) < 1e-9 and TL['V'].shape[1] == len(lev), (TL['E0'], E0, TL['V'].shape, len(lev))
    mine = np.zeros((1 << n, len(lev))); mine[blk[6]] = v0[:, lev]
    theirs = engine_to_full(TL['eh'], TL['nup'], TL['V']); assert np.abs(mine @ mine.T - theirs @ theirs.T).max() < 1e-8
    for A in ([7, 2, 10, 0, 5, 11, 3], [11, 4, 0, 9, 1, 6, 2, 8, 10, 3, 7, 5]):
        rho = st.region_rdm(TL['eh'], TL['nup'], TL['V'], A); ref = partial_trace(mine, A, n)
        err = np.abs(blocks_to_full(rho, len(A)) - ref).max(); assert err < 1e-9, (A, err)
        check_density_matrix(rho, len(A), 1e-10)
    print(f"  torus 12: E0 {E0:.12f}, level dimension {len(lev)}, max |rho - own| {err:.1e}")


def test_region_rdm_torus18():
    """18-site torus (2,-2),(-2,-1): the engine's level, own index map and own partial trace."""
    TL = torus_level(((2, -2), (-2, -1)), 'cpu'); n = TL['t']['N']; full = engine_to_full(TL['eh'], TL['nup'], TL['V'])
    assert np.abs(full.T @ full - np.eye(full.shape[1])).max() < 1e-10
    worst = 0.0
    for A in ([13, 4, 17, 0, 8, 2, 11, 6, 15, 1, 9, 3], [5, 0, 7, 3, 11, 2, 9, 14, 1, 16]):
        rho = st.region_rdm(TL['eh'], TL['nup'], TL['V'], A); ref = partial_trace(full, A, n)
        err = np.abs(blocks_to_full(rho, len(A)) - ref).max(); worst = max(worst, err); assert err < 1e-12, (A, err)
        check_density_matrix(rho, len(A), 1e-10)
    print(f"  torus 18b: E0 {TL['E0']:.12f}, level dimension {full.shape[1]}, max |rho - own| {worst:.1e}")


# ---------------------------------------------------------------------------------------------------------------------
# torus_star
def _own_torus_checks(t, on):
    (p, q), (r, s) = t['T1'], t['T2']; T = np.array([[p, r], [q, s]], float); pos = ref_positions()
    for i, ts in enumerate(on):                                                    # torus site = star site modulo the torus vectors
        x, y = t['cell'][ts]; a = t['sublattice'][ts]; star_r = pos[i] + CENTRE
        d = np.linalg.solve(np.array([A1, A2]).T, x*A1 + y*A2 + OFF[a] - star_r); m = np.linalg.solve(T, d)
        assert np.abs(d - np.round(d)).max() < 1e-9 and np.abs(m - np.round(m)).max() < 1e-9, (i, ts)
    tb = {(min(i, j), max(i, j)) for i, j, _ in t['bonds']}; S = set(on)
    img = {(min(on[i], on[j]), max(on[i], on[j])) for i, j in ref_bonds()}
    inside = {b for b in tb if b[0] in S and b[1] in S}
    outside = {b for a, b in list(tb) + [(j, i) for i, j in tb] if a in S and b not in S}
    return len(S) == 12, img <= tb and len(img) == 18, inside == img, len(outside)


def test_torus_star():
    from torus_geom import torus as make_torus
    for vec in (((4, 0), (0, 4)), ((6, 0), (0, 6))):
        t = make_torus(*vec); on, chk = st.torus_star(t)
        distinct, present, exact, ext = _own_torus_checks(t, on)
        assert distinct and present and exact and ext == 12, (vec, distinct, present, exact, ext)
        assert chk['passed'] and chk['external_neighbours'] == 12 and chk['extra_bonds_among_star_sites'] == []
    t = make_torus((2, 0), (0, 2)); on, chk = st.torus_star(t)
    distinct, present, exact, ext = _own_torus_checks(t, on)
    assert not (distinct and present and exact) and not chk['passed'], chk
    for name, vec in st.TORI.items():                                              # record only: geometry on every listed torus
        try:
            t = make_torus(*vec); on, chk = st.torus_star(t); own = _own_torus_checks(t, on)
            print(f"  torus_star {name:4s}: passed {chk['passed']!s:5s} external {chk['external_neighbours']:2d}  own {own}")
        except AssertionError as e:
            print(f'  torus_star {name:4s}: torus_geom refused ({e})')


# ---------------------------------------------------------------------------------------------------------------------
# changes of 2026-12-09 (E-series review): inconsistent multiplets, npz keys, rho[a, flip(a)], K <= 0, environment_bulk
def test_multiplets_inconsistent():
    """dims_p - dims_{p+1} < 0 must be flagged with its value, not skipped."""
    from edc.ed.star import _rank
    codes, _ = _rank(); e6 = np.zeros((len(codes[6]), 1)); e6[0, 0] = 1; e7 = np.zeros((len(codes[7]), 2)); e7[0, 0] = e7[1, 1] = 1
    groups = st.multiplets({6: (np.array([0.0]), e6), 7: (np.array([0.0, 0.0]), e7)}, 1e-9)
    assert len(groups) == 1 and groups[0]['dims_by_p'] == {6: 1, 7: 2}, groups
    assert groups[0]['inconsistent'] is True and groups[0]['negative_multiplicities'] == {'0.0': -1}, groups[0]
    good = st.multiplets(iso_spectrum()['eig'], 1e-9)
    assert not any(G['inconsistent'] for G in good) and all(G['negative_multiplicities'] == {} for G in good)


def test_isolated_npz_keys():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        st.main(['isolated', d]); z = np.load(os.path.join(d, 'isolated_star.npz'))
        want = {f'{x}_{p}' for p in range(K + 1) for x in ('codes', 'E', 'V')}
        assert set(z.files) == want, sorted(set(z.files) ^ want)
        S = iso_spectrum()
        for p in range(K + 1):
            assert np.array_equal(z[f'codes_{p}'], S['blocks'][p]) and np.abs(z[f'E_{p}'] - S['eig'][p][0]).max() < 1e-10
            assert z[f'V_{p}'].shape == (len(S['blocks'][p]),)*2


def test_bond_energies_nonsymmetric():
    """tr(rho S_i.S_j) for a rho that is not symmetric: the formula must hold for any matrix."""
    rng = np.random.default_rng(7); blk = sz_blocks(); rho = {p: rng.standard_normal((len(c), len(c))) for p, c in blk.items()}
    full = blocks_to_full(rho, K)
    for b in ref_bonds() + [(0, 7), (6, 9), (2, 11)]:
        x = st.bond_energies(rho, [b])[0]; Hb = dense_heisenberg(K, [b])
        assert abs(x - np.trace(full @ Hb)) < 1e-11, (b, x, np.trace(full @ Hb))


def test_top_cuts_nonpositive():
    groups = [dict(dimension=d, value=v) for d, v in zip((1, 3), (0.5, 0.3))]
    c = st.top_cuts(groups, (0, -2, 1))
    assert c['0'] == dict(K_kept=0, last_value=None, gap_to_next=None) and c['-2']['K_kept'] == 0 and c['1']['K_kept'] == 1


def test_environment_bulk():
    from torus_geom import torus as make_torus
    want = {'24': False, '30': False, '36d': True, '48': True, '108': True}
    for name, bulk in want.items():
        t = make_torus(*st.TORI[name]); on, chk = st.torus_star(t); own = _own_torus_checks(t, on)[3]
        assert chk['environment_bulk'] is bulk and chk['external_neighbours'] == own, (name, chk)
        print(f"  {name:4s}: passed {chk['passed']!s:5s} external {chk['external_neighbours']:2d} environment_bulk {chk['environment_bulk']}")


TESTS = [test_star_geometry, test_c6v_order_and_group, test_isolated_spectrum_reference, test_isolated_module,
         test_multiplets_isolated_H, test_multiplets_generic_operator, test_c6v_average, test_bond_energies_pinwheel, test_top_cuts,
         test_torus_star, test_region_rdm_mixture_small, test_region_rdm_torus12, test_region_rdm_torus18,
         test_multiplets_inconsistent, test_isolated_npz_keys, test_bond_energies_nonsymmetric, test_top_cuts_nonpositive,
         test_environment_bulk]

if __name__ == '__main__':
    failed = []
    for f in TESTS:
        t0 = time.time()
        try:
            f(); print(f'PASS {f.__name__} ({time.time() - t0:.1f} s)', flush=True)
        except Exception as e:
            failed.append(f.__name__); print(f'FAIL {f.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(TESTS) - len(failed)}/{len(TESTS)} passed' + (f'; failed: {failed}' if failed else ''))
    sys.exit(1 if failed else 0)
