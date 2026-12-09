#!/usr/bin/env python3
"""The 12-site David star of the kagome lattice: geometry and C6v, the eigenbasis of the isolated star (open boundary),
and the reduced density matrix of the star in the lowest singlet level of a torus, by S_z of the star, averaged over C6v.

H = sum_<ij> S_i.S_j, J = 1.  Lattice as explore/kagome_gap/torus/torus_geom.py and gapcert/local.py: cell (x, y),
sublattice 0 at x a1 + y a2, 1 at + a1/2, 2 at + a2/2, |a1| = |a2| = 1 at 60 degrees.  The star surrounds the hexagon
centre (a1 + a2)/2 of cell (0, 0): star site k = 0..5 is the hexagon site at angle 60k degrees, star site 6 + k the tip
at 60k + 30 degrees, the third site of the triangle on the hexagon bond (k, k + 1).  18 bonds: 6 hexagon bonds and 12
tip bonds.  A star state is a 12-bit code, star site 0 = high bit, 1 = up (the convention of gapcert.local).
C6v about the centre in the order of gapcert.local.point_group('C6v'): g = 0..5 the rotation by 60g degrees, g = 6 + k
the mirror rot(k) diag(1, -1), whose line is at 30k degrees: k even through two hexagon sites (sigma_v), k odd through
two tips (sigma_d).  Irrep names: B1 is even under sigma_v.

    python -m edc.ed.star isolated OUT_DIR
    python -m edc.ed.star torus p,q,r,s OUT_DIR [device=gpu|cpu] [K=16,32]
    python -m edc.ed.star check OUT_DIR [device=gpu|cpu]

check: region_rdm against the full-space gapcert.local.rdm on the 18-site torus (2,-2),(-2,-1), and the star geometry
on several tori.  isolated: every level of the isolated star (S_z blocks, total spin, C6v irreps), the two pinwheel valence-bond states.
torus: geometry checks of the star on the torus, the RDM of the lowest singlet level (uniform mixture if degenerate),
its C6v average, eigenvalues grouped into degenerate multiplets, top-K cuts that keep whole multiplets, and the weight
of the RDM on the levels of the isolated star.  Run from the repository root with PYTHONPATH=src:. ; all numerical
execution belongs on a compute node.  Needs gapcert/ of a checkout (imported at module level), which the installed
package does not include."""
import json
import math
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
from gapcert.local import CENTRE, EngineH, neighbours, point_group, popcount, position, site_at, torus_level

K_SITES = 12
CLASSES = [[0], [1, 5], [2, 4], [3], [6, 8, 10], [7, 9, 11]]        # E, 2C6, 2C3, C2, 3 sigma_v, 3 sigma_d
CHARS = {'A1': [1, 1, 1, 1, 1, 1], 'A2': [1, 1, 1, 1, -1, -1], 'B1': [1, -1, 1, -1, 1, -1], 'B2': [1, -1, 1, -1, -1, 1],
         'E1': [2, 1, -1, -2, 0, 0], 'E2': [2, -1, -1, 2, 0, 0]}


def star():
    """Star sites (x, y, sublattice) in star order and the 18 bonds (pairs of star indices)."""
    u = lambda deg: np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    sites = [site_at(CENTRE + u(60*k)/2) for k in range(6)] + [site_at(CENTRE + math.sqrt(3)/2*u(60*k + 30)) for k in range(6)]
    idx = {s: i for i, s in enumerate(sites)}
    bonds = sorted({(min(i, idx[n]), max(i, idx[n])) for i, s in enumerate(sites) for n in neighbours(s) if n in idx})
    want = sorted({tuple(sorted(b)) for k in range(6) for b in ((k, (k + 1) % 6), (k, 6 + k), ((k + 1) % 6, 6 + k))})
    assert None not in sites and len(idx) == K_SITES and bonds == want, 'star geometry'
    return sites, bonds


def c6v():
    """perm[g][i] = the star site to which the element g of C6v takes star site i."""
    sites, _ = star(); pos = np.array([position(s) for s in sites]) - CENTRE; out = []
    for M in point_group('C6v'):
        d = np.abs((pos @ M.T)[:, None, :] - pos[None, :, :]).max(axis=2); img = d.argmin(axis=1)
        assert (d.min(axis=1) < 1e-9).all() and len(set(img.tolist())) == K_SITES
        out.append(img.tolist())
    return out


def code_map(perm, k=K_SITES):
    """U_g on the codes: out[a] = code of the state with the spin of site i moved to site perm[i] (gapcert perm_op)."""
    a = np.arange(1 << k, dtype=np.int64); out = np.zeros_like(a)
    for i, j in enumerate(perm):
        out |= ((a >> (k - 1 - i)) & 1) << (k - 1 - j)
    return out


def site_table(on=None):
    """Star sites for the record: role, lattice site, position relative to the centre, torus site if given."""
    sites, _ = star(); rows = []
    for i, s in enumerate(sites):
        r = position(s) - CENTRE
        rows.append(dict(star_site=i, role='hexagon' if i < 6 else 'tip', cell=[s[0], s[1]], sublattice=s[2], position=[float(r[0]), float(r[1])],
                         torus_site=None if on is None else int(on[i])))
    return rows


def _rank(k=K_SITES):
    """codes[p]: the codes with p up spins in increasing order; rank[a]: position of a among its p."""
    pc = popcount(k); rank = np.zeros(1 << k, dtype=np.int64); codes = {}
    for p in range(k + 1):
        c = np.nonzero(pc == p)[0]; rank[c] = np.arange(len(c)); codes[p] = c
    return codes, rank


def _groups(vals, tol):
    """Positions of vals (already sorted) cut into runs whose neighbours differ by at most tol."""
    if len(vals) == 0:
        return []
    cut = np.nonzero(np.abs(np.diff(vals)) > tol)[0] + 1
    return np.split(np.arange(len(vals)), cut)


def _decompose(chi):
    """Multiplicities of the C6v irreps in a character given per group element (length 12)."""
    out = {}
    for name, cl in CHARS.items():
        full = np.zeros(12)
        for c, v in zip(CLASSES, cl):
            full[c] = v
        n = float(full @ chi)/12
        if abs(n - round(n)) > 1e-6:
            return dict(non_integer=[float(x) for x in chi])
        if round(n):
            out[name] = int(round(n))
    return out


def _characters(W, codes_p, rank, maps):
    """tr(W^T U_g W) for the columns W of one S_z block (rows in the order codes_p), every element g."""
    chi = np.zeros(len(maps))
    for g, cm in enumerate(maps):
        Wg = np.zeros_like(W); Wg[rank[cm[codes_p]]] = W; chi[g] = float(np.trace(W.T @ Wg))
    return chi


def multiplets(blocks, tol, descending=False):
    """Group the eigenpairs of an SU(2)- and C6v-invariant operator given by S_z blocks {p: (values, vectors)}: every
    group of equal values with its dimension per S_z, total-spin content (from the dimensions) and C6v irreps per spin."""
    codes, rank = _rank(); maps = [code_map(p) for p in c6v()]; k = K_SITES
    allv = np.concatenate([blocks[p][0] for p in sorted(blocks)]); allp = np.concatenate([[p]*len(blocks[p][0]) for p in sorted(blocks)])
    allc = np.concatenate([np.arange(len(blocks[p][0])) for p in sorted(blocks)])
    order = np.argsort(-allv if descending else allv, kind='stable'); vals = allv[order]; out = []
    for grp in _groups(vals, tol):
        sel = order[grp]; dims = {int(p): int((allp[sel] == p).sum()) for p in np.unique(allp[sel])}
        twoS = {}; irreps = {}; negative = {}
        for twom in range(k, -1, -2):                              # 2m = 2p - k >= 0, highest weight first
            p = (k + twom)//2; above = (k + twom + 2)//2
            mult = dims.get(p, 0) - dims.get(above, 0)
            if mult < 0:
                negative[str(twom/2)] = mult
            if mult <= 0:
                continue
            twoS[twom] = mult
            chi = _characters(blocks[p][1][:, allc[sel][allp[sel] == p]], codes[p], rank, maps)
            if above in dims:
                chi = chi - _characters(blocks[above][1][:, allc[sel][allp[sel] == above]], codes[above], rank, maps)
            irreps[twom] = _decompose(chi)
        out.append(dict(value=float(vals[grp].mean()), spread=float(np.ptp(vals[grp])), dimension=int(len(grp)), dims_by_p=dims,
                        spin={str(t/2): m for t, m in twoS.items()}, c6v={str(t/2): v for t, v in irreps.items()},
                        inconsistent=bool(negative), negative_multiplicities=negative, members=[(int(allp[i]), int(allc[i])) for i in sel]))
    return out


def singlet_product(pairs, k=K_SITES):
    """Product of singlets (|ud> - |du>)/sqrt 2 on the listed site pairs (first site of a pair up in the + term)."""
    a = np.arange(1 << k, dtype=np.int64); v = np.ones(1 << k)
    for i, j in pairs:
        bi = (a >> (k - 1 - i)) & 1; bj = (a >> (k - 1 - j)) & 1
        v *= np.where(bi == bj, 0.0, np.where(bi == 1, 1.0, -1.0)/math.sqrt(2))
    return v


def pinwheels():
    """The two pinwheel valence-bond states: hexagon site k paired with tip k, or hexagon site k + 1 with tip k."""
    return np.stack([singlet_product([(k, 6 + k) for k in range(6)]), singlet_product([((k + 1) % 6, 6 + k) for k in range(6)])], axis=1)


def isolated():
    """Every level of the isolated star and the pinwheel checks.  Returns (record, blocks {p: (codes, energies, vectors)})."""
    t0 = time.time(); sites, bonds = star(); eh = EngineH(K_SITES, bonds); codes, _ = _rank(); eig = {}
    for p in range(K_SITES + 1):
        H, sec = eh.dense(p); assert np.array_equal(sec, codes[p])
        w, v = np.linalg.eigh(H); eig[p] = (w, v)
    lev = multiplets(eig, 1e-9)
    E0 = lev[0]['value']; ground = lev[0]
    phi = pinwheels(); Hphi = eh.apply(phi)
    res = [float(np.linalg.norm(Hphi[:, c] + 4.5*phi[:, c])) for c in range(2)]
    G = np.zeros((1 << K_SITES, ground['dimension']))
    for c, (p, j) in enumerate(ground['members']):
        G[codes[p], c] = eig[p][1][:, j]
    inside = [float(np.linalg.norm(G.T @ phi[:, c])**2) for c in range(2)]
    rec = dict(sites=site_table(), bonds=bonds, E0=E0, ground_level=dict((x, ground[x]) for x in ('dimension', 'dims_by_p', 'spin', 'c6v')),
               lower_bound=dict(value=-4.5, reason='H = sum over the 6 triangles of S_i.S_j on each, each >= -3/4', satisfied=bool(E0 >= -4.5 - 1e-12)),
               pinwheel=dict(norms=[float(np.linalg.norm(phi[:, c])) for c in range(2)], overlap=float(phi[:, 0] @ phi[:, 1]),
                             overlap_expected='+-1/32: one 12-site loop in the transition graph', residual_H_plus_4_5=res,
                             weight_in_ground_level=inside),
               levels=[{x: L[x] for x in ('value', 'dimension', 'dims_by_p', 'spin', 'c6v')} for L in lev], seconds=round(time.time() - t0, 2))
    return rec, {p: (codes[p], eig[p][0], eig[p][1]) for p in eig}


def torus_star(t):
    """Torus sites of the star on the torus t (torus_geom.torus) and the geometry checks."""
    sites, bonds = star(); (p, q), (r, s) = t['T1'], t['T2']; det = p*s - q*r; D = abs(det); sg = 1 if det > 0 else -1
    key = lambda x, y: ((x*s - y*r)*sg % D, (p*y - q*x)*sg % D)
    where = {(key(*t['cell'][i]), t['sublattice'][i]): i for i in range(t['N'])}
    on = [where[(key(x, y), a)] for x, y, a in sites]; S = set(on)
    tb = {(min(i, j), max(i, j)) for i, j, _ in t['bonds']}
    img = [(min(on[i], on[j]), max(on[i], on[j])) for i, j in bonds]
    extra = sorted(b for b in tb if b[0] in S and b[1] in S and b not in set(img))
    ext = sorted({b for a, b in list(tb) + [(j, i) for i, j in tb] if a in S and b not in S})
    chk = dict(distinct_sites=len(S) == K_SITES, star_bonds_on_torus=all(b in tb for b in img) and len(set(img)) == len(img),
               extra_bonds_among_star_sites=[list(b) for b in extra], external_neighbours=len(ext), external_neighbours_bulk=12)
    chk['passed'] = bool(chk['distinct_sites'] and chk['star_bonds_on_torus'] and not extra)
    chk['environment_bulk'] = chk['external_neighbours'] == 12
    return on, chk


def region_rdm(eh, nup, V, A):
    """{p: rho_p}: reduced density matrix of the ordered sites A (first = high bit) in the uniform mixture of the columns
    of V (orthonormal vectors of the sector nup of eh, numpy or cupy), by the number p of up spins in A; rows and columns
    in the order of the codes with p up spins.  Same construction as gapcert.local.region_bound_sector, without leaving
    the sector."""
    xp = np
    if type(V).__module__.startswith('cupy'):
        import cupy as xp
    k = len(A); inA = set(A); B = [x for x in range(eh.n) if x not in inA]
    V = V.reshape(V.shape[0], -1); da = V.shape[1]; s = xp.asarray(eh.st[nup])
    acode = xp.zeros(len(s), dtype=xp.int64); bcode = xp.zeros(len(s), dtype=xp.int64)
    for t_, i in enumerate(A):
        acode |= ((s >> i) & 1) << (k - 1 - t_)
    for u, i in enumerate(B):
        bcode |= ((s >> i) & 1) << u
    del s
    codes, rank = _rank(k); pa = xp.asarray(popcount(k))[acode]; ra = xp.asarray(rank)[acode]; out = {}
    for p in range(k + 1):
        sel = xp.nonzero(pa == p)[0]
        if len(sel) == 0:
            continue
        ub, bi = xp.unique(bcode[sel], return_inverse=True)
        M = xp.zeros((len(codes[p]), len(ub)*da))
        for al in range(da):
            M[ra[sel], bi*da + al] = V[sel, al]/math.sqrt(da)
        rho = M @ M.T; out[p] = rho.get() if hasattr(rho, 'get') else rho
        del M, sel, ub, bi
    return out


def c6v_average(rho):
    """C6v average (1/12) sum_g U_g rho U_g^T of S_z blocks, and the largest relative change of one term (Frobenius)."""
    codes, rank = _rank(); maps = [code_map(p) for p in c6v()]; avg = {}; worst = 0.0
    for p, R in rho.items():
        acc = np.zeros_like(R); nrm = np.linalg.norm(R)
        for cm in maps:
            ix = rank[cm[codes[p]]]; Rg = np.empty_like(R); Rg[np.ix_(ix, ix)] = R; acc += Rg
            if nrm > 0:
                worst = max(worst, float(np.linalg.norm(Rg - R)/nrm))
        avg[p] = acc/len(maps)
    return avg, worst


def bond_energies(rho, bonds):
    """<S_i.S_j> of the listed star bonds in the state given by S_z blocks: tr(rho S_i.S_j), off-diagonal part from
    rho[a, flip(a)], so rho need not be symmetric."""
    codes, rank = _rank(); k = K_SITES; out = []
    for i, j in bonds:
        e = 0.0
        for p, R in rho.items():
            c = codes[p]; bi = (c >> (k - 1 - i)) & 1; bj = (c >> (k - 1 - j)) & 1; d = bi != bj
            e += float(np.diag(R) @ np.where(d, -0.25, 0.25))
            flip = c[d] ^ ((1 << (k - 1 - i)) | (1 << (k - 1 - j))); e += 0.5*float(R[np.nonzero(d)[0], rank[flip]].sum())
        out.append(e)
    return out


def top_cuts(groups, Ks):
    """For every K: the smallest number of leading eigenvectors >= K that ends at a group boundary (none for K <= 0)."""
    ends = np.cumsum([g['dimension'] for g in groups]); out = {}
    for K in Ks:
        if K <= 0:
            out[str(K)] = dict(K_kept=0, last_value=None, gap_to_next=None)
            continue
        i = int(np.searchsorted(ends, K)); Ke = int(ends[i]) if i < len(ends) else int(ends[-1])
        gap = (groups[i]['value'] - groups[i + 1]['value']) if i + 1 < len(groups) else None
        out[str(K)] = dict(K_kept=Ke, last_value=groups[min(i, len(groups) - 1)]['value'], gap_to_next=gap)
    return out


def torus(vec, device='gpu', Ks=(16, 32), tol_rel=1e-8):
    """Star RDM of the lowest singlet level of the torus vec = (T1, T2).  Returns (record, arrays for the npz)."""
    t0 = time.time(); TL = torus_level(vec, device); t, eh, nup, V, E0 = TL['t'], TL['eh'], TL['nup'], TL['V'], TL['E0']
    on, geo = torus_star(t); _, bonds = star()
    raw = region_rdm(eh, nup, V, on); avg, asym = c6v_average(raw)
    tr = sum(float(np.trace(R)) for R in avg.values()); herm = max(float(np.abs(R - R.T).max()) for R in avg.values())
    eig = {p: np.linalg.eigh((R + R.T)/2) for p, R in avg.items()}
    lam_min = min(float(w.min()) for w, _ in eig.values()); lam_max = max(float(w.max()) for w, _ in eig.values())
    groups = multiplets({p: eig[p] for p in eig}, tol_rel*lam_max, descending=True); cuts = top_cuts(groups, Ks)
    flip_sym = max(float(np.abs(np.sort(eig[p][0]) - np.sort(eig[K_SITES - p][0])).max()) for p in eig if K_SITES - p in eig)
    iso, iso_blocks = isolated()
    lev = multiplets({p: (b[1], b[2]) for p, b in iso_blocks.items()}, 1e-9)
    w_iso = []
    for L in lev:
        w = sum(float(iso_blocks[p][2][:, j] @ avg[p] @ iso_blocks[p][2][:, j]) for p, j in L['members'] if p in avg)
        w_iso.append(dict(energy=L['value'], dimension=L['dimension'], spin=L['spin'], c6v=L['c6v'], weight=w))
    codes, _ = _rank(); Kmax = max(c['K_kept'] for c in cuts.values()); lead = [m for g in groups for m in g['members']][:Kmax]
    U = np.zeros((1 << K_SITES, len(lead)))
    for c, (p, j) in enumerate(lead):
        U[codes[p], c] = eig[p][1][:, j]
    phi = pinwheels(); Q, _ = np.linalg.qr(phi); pin_w = [float(np.linalg.norm(Q.T @ U[:, c])**2) for c in range(U.shape[1])]
    eb = bond_energies(raw, bonds)
    rec = dict(torus=dict(name=t['name'], N=t['N'], T1=t['T1'], T2=t['T2']), device=device, E0=E0, level=dict(degeneracy=int(V.shape[1]), gap_to_S_z1=TL['gap']),
               geometry=geo, sites=site_table(on), code_convention='12 bits, star site 0 = high bit, 1 = up',
               checks=dict(trace=tr, max_asymmetry=herm, min_eigenvalue=lam_min, c6v_breaking_raw=asym, spin_flip_spectrum=flip_sym),
               bond_energies=dict(star_bonds=bonds, raw=eb, mean_raw=float(np.mean(eb)), torus_mean=E0/(2*t['N'])),
               groups=[{x: g[x] for x in ('value', 'spread', 'dimension', 'dims_by_p', 'spin', 'c6v', 'inconsistent', 'negative_multiplicities')} for g in groups], top_cuts=cuts, tol_rel=tol_rel,
               weight_on_isolated_star_levels=w_iso, pinwheel_weight_of_leading_vectors=pin_w, isolated_star=dict(E0=iso['E0'], ground_level=iso['ground_level']),
               seconds=round(time.time() - t0, 1))
    members = np.array([m for g in groups for m in g['members']])         # (p, column of eigenvectors_p), largest first
    arrays = dict(eigenvalues=np.array([eig[p][0][j] for p, j in members]), members=members,
                  group=np.concatenate([[i]*g['dimension'] for i, g in enumerate(groups)]), leading_vectors=U,
                  **{f'eigenvectors_{p}': eig[p][1] for p in eig}, **{f'codes_{p}': codes[p] for p in eig},
                  **{f'rho_raw_{p}': R for p, R in raw.items()}, **{f'rho_avg_{p}': R for p, R in avg.items()})
    return rec, arrays


TORI = {'12': ((2, 0), (0, 2)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2)), '24c': ((2, 0), (0, 4)), '30': ((2, 1), (-2, 4)),
        '36d': ((4, -2), (-2, 4)), '48': ((4, 0), (0, 4)), '108': ((6, 0), (0, 6))}


def check(device='gpu', vec=((2, -2), (-2, -1))):
    """region_rdm of a scrambled ten-site region against gapcert.local.rdm of the full-space vectors (uniform mixture
    over the level), on the device and on the host; star geometry on the tori of TORI."""
    from gapcert.local import rdm, to_full
    from torus_geom import torus as make_torus
    t0 = time.time(); TL = torus_level(vec, device); t, eh, nup, V = TL['t'], TL['eh'], TL['nup'], TL['V']; N = t['N']
    A = [5, 0, 7, 3, 11, 2, 9, 14, 1, 16]; k = len(A); codes, _ = _rank(k)
    full = to_full(eh, nup, V); ref = sum(rdm(full[:, c], A, N) for c in range(full.shape[1]))/full.shape[1]
    out = dict(torus=t['name'], E0=TL['E0'], degeneracy=int(V.shape[1]), region=A, devices={})
    Vh = V.get() if hasattr(V, 'get') else V
    for name, Vx in (('device', V), ('host', Vh)):
        got = np.zeros((1 << k, 1 << k))
        for p, R in region_rdm(eh, nup, Vx, A).items():
            got[np.ix_(codes[p], codes[p])] = R
        out['devices'][name] = dict(max_abs_difference=float(np.abs(got - ref).max()), trace=float(np.trace(got)))
    geo = {}
    for name, v in TORI.items():
        try:
            geo[name] = torus_star(make_torus(*v))[1]
        except AssertionError as e:
            geo[name] = dict(passed=False, error=f'torus_geom: {e}')
    out['geometry'] = geo; out['seconds'] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ('isolated', 'torus', 'check'):
        raise SystemExit(__doc__)
    if argv[0] == 'check':
        out = Path(argv[1]); out.mkdir(parents=True, exist_ok=True); opt = dict(a.split('=', 1) for a in argv[2:])
        rec = check(opt.get('device', 'gpu'))
        with open(out / 'check.json', 'w') as f:
            json.dump(rec, f, indent=1)
        print(json.dumps(rec, indent=1))
        return
    if argv[0] == 'isolated':
        out = Path(argv[1]); out.mkdir(parents=True, exist_ok=True); rec, blocks = isolated()
        np.savez(out / 'isolated_star.npz', **{f'{x}_{p}': b[i] for p, b in blocks.items() for i, x in enumerate(('codes', 'E', 'V'))})
    else:
        p, q, r, s = map(int, argv[1].split(',')); out = Path(argv[2]); out.mkdir(parents=True, exist_ok=True)
        opt = dict(a.split('=', 1) for a in argv[3:])
        rec, arrays = torus(((p, q), (r, s)), opt.get('device', 'gpu'), tuple(int(x) for x in opt.get('K', '16,32').split(',')))
        np.savez(out / 'star_rdm.npz', **arrays)
    with open(out / ('isolated_star.json' if argv[0] == 'isolated' else 'star_rdm.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in rec if k in ('E0', 'ground_level', 'lower_bound', 'pinwheel', 'geometry', 'checks', 'top_cuts')}, indent=1))


if __name__ == '__main__':
    main()
