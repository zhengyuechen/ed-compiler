#!/usr/bin/env python3
"""Third-neighbour hopping t'', t''_n of hubbard_model (tpp, tnpp; vectors (2, 0), (0, 2), every image summed) against a
reference built here on the full (N_up, N_dn) basis, operator by operator, image by image.

P1  every block of sectors() rebuilds the reference spectrum to 1e-12 (3x3: (2, 0) is the image (-1, 0) of a nearest-
    neighbour bond; 4x4: (2, 0) and (-2, 0) join the same pair; sqrt8: the four third neighbours are one site; sqrt10).
P2  particle-hole c -> (-1)^(x+y) c+ (bipartite clusters): (t'', t''_n) -> (-t'' - 2 t''_n, t''_n) like (t', t'_n), so the
    spectra of H (N) and H' (2L - N) differ by a constant.
P3  U = 0: the blocks rebuild sum eps(k), eps = -2t(cos kx + cos ky) - 4t' cos kx cos ky - 2t''(cos 2kx + cos 2ky).
P4  tpp = tnpp = 0: hubbard_model returns the same keywords as before (no new terms), the same source; term names
    T_t'', T_tn'' in term_expectations, which add up to <H>.
Usage: test_hubbard_tpp.py"""
import itertools, math, time
import numpy as np
import scipy.sparse as sps
import edc.lattice.square as el
import edc.hubbard.sym as hs
import edc.hubbard.kron as hk

T0 = time.perf_counter()
NN, DG, TH = ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((2, 0), (0, 2))
FULL = dict(t=1.0, tp=0.07, tpp=-0.05, tn=0.54, tnp=0.05, tnpp=-0.07, U=12.93, Vud=0.09, tc=0.09)
MIXED = dict(t=1.0, tp=-0.25, tpp=0.15, tn=0.54, tnp=0.05, tnpp=-0.2, U=8.0, V=0.29, Vud=0.09, tc=0.3, allow_su2_breaking=True)


def reference(cl, p, nup, ndn):
    L = cl.N
    up, dn = hk.basis(L, nup), hk.basis(L, ndn); du, dd = len(up), len(dn)
    U_ = np.repeat(up, dd); D_ = np.tile(dn, du); idx = np.arange(du*dd)
    rows, cols, vals = [], [], []

    def term(opu, opd, amp):
        oku, nu, su = hk._apply(U_, opu) if opu else (np.ones(len(U_), bool), U_, np.ones(len(U_)))
        okd, nd, sd = hk._apply(D_, opd) if opd else (np.ones(len(D_), bool), D_, np.ones(len(D_)))
        ok = oku & okd
        rows.append(np.searchsorted(up, nu[ok])*dd+np.searchsorted(dn, nd[ok])); cols.append(idx[ok]); vals.append(amp*su[ok]*sd[ok])

    dg = lambda op: [(1, op[1][1]), (0, op[0][1])] if op else op

    def both(opu, opd, h):
        term(opu, opd, h); term(dg(opu), dg(opd), h)

    def images(vecs):
        for s in range(L):
            x, y = cl.coord[s]
            for v in vecs:
                yield s, cl.site(x+v[0], y+v[1])

    for vecs, t, tn in ((NN, p.get('t', 0.0), p.get('tn', 0.0)), (DG, p.get('tp', 0.0), p.get('tnp', 0.0)),
                        (TH, p.get('tpp', 0.0), p.get('tnpp', 0.0))):
        for s, o in images(vecs):
            assert s != o
            hop = [(1, o), (0, s)]
            if t:
                both(hop, None, -t); both(None, hop, -t)
            if tn:
                for k in (s, o):
                    both(hop, [(1, k), (0, k)], -tn); both([(1, k), (0, k)], hop, -tn)
    if p.get('tc', 0.0):
        for s, o in images(NN):
            both([(1, o), (0, s)], [(1, o), (0, s)], p['tc']); both([(1, o), (0, s)], [(1, s), (0, o)], p['tc'])
    nu_ = ((U_[:, None] >> np.arange(L)) & 1).astype(float); nd_ = ((D_[:, None] >> np.arange(L)) & 1).astype(float)
    diag = p.get('U', 0.0)*np.sum(nu_*nd_, axis=1)
    for s, o in images(NN):
        diag += p.get('V', 0.0)*(nu_[:, s]+nd_[:, s])*(nu_[:, o]+nd_[:, o])
        diag += p.get('Vud', 0.0)*(nu_[:, s]*nd_[:, o]+nu_[:, o]*nd_[:, s])
    rows.append(idx); cols.append(idx); vals.append(diag)
    return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(du*dd, du*dd))


def dense(e):
    n = e.dim; dt = np.float64 if e.real else np.complex128
    H = np.zeros((n, n), dt); x = np.zeros(n, dt); y = np.empty(n, dt)
    for c in range(n):
        x[:] = 0; x[c] = 1; e.matvec(x, y); H[:, c] = y
    return H


def union(cl, p, nup, ndn):
    kw = hs.hubbard_model(cl, **p); out = []; tot = 0
    for k, ir, fl, pops, mult in hs.sectors(cl, nup, ndn):
        e = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, **kw)
        if e.dim:
            H = dense(e); assert np.abs(H-H.conj().T).max() < 1e-13*max(1.0, np.abs(H).max())
            out.append(np.repeat(np.linalg.eigvalsh(H), mult)); tot += mult*e.dim
    assert tot == math.comb(cl.N, nup)*math.comb(cl.N, ndn), tot
    return np.sort(np.concatenate(out))


s8, s10 = el.Cluster((2, 2), (-2, 2)), el.Cluster((3, 1), (-1, 3))
c33, c44 = el.Cluster((3, 0), (0, 3)), el.Cluster((4, 0), (0, 4))
# the shell (2, 0), (0, 2) on these clusters: how many images join each pair
for name, cl in (('sqrt8', s8), ('3x3', c33), ('4x4', c44), ('sqrt10', s10)):
    vb = hs.vector_bonds(cl, TH, 1.0)
    print(f'{name}: third-neighbour pairs {len(vb)}, images per pair {sorted(set(vb.values()))}, pairs shared with <ij>: '
          f'{len(set(vb) & set(hs.vector_bonds(cl, NN, 1.0)))}')

# ---------------------------------------------------------------- P1
for cl, name, nup, ndn in ((c33, '3x3', 3, 2), (c44, '4x4', 2, 1), (s8, 'sqrt8', 3, 3), (s10, 'sqrt10', 3, 2)):
    for pname, p in (('Lange full', FULL), ('mixed', MIXED)):
        w = union(cl, p, nup, ndn)
        r = np.linalg.eigvalsh(reference(cl, p, nup, ndn).toarray())
        sc = max(1.0, float(np.abs(r).max())); dv = float(np.abs(w-r).max())
        # without t'', t''_n the spectrum is different (the terms act)
        q = {k: v for k, v in p.items() if k not in ('tpp', 'tnpp')}
        moved = float(np.abs(union(cl, q, nup, ndn)-r).max())
        assert dv < 1e-12*sc and moved > 1e-3, (name, pname, dv, moved)
        print(f'P1 {name} {pname} N_up={nup} N_dn={ndn}: {len(r)} levels, blocks vs reference max dev {dv:.1e}; '
              f'without t\'\', t\'\'_n the levels move by up to {moved:.3f}')


# ---------------------------------------------------------------- P2
def ph(p):
    q = dict(p); tn, tnp, tnpp = p.get('tn', 0.0), p.get('tnp', 0.0), p.get('tnpp', 0.0)
    q.update(t=p['t']+2*tn, tn=-tn, tp=-p.get('tp', 0.0)-2*tnp, tnp=tnp, tpp=-p.get('tpp', 0.0)-2*tnpp, tnpp=tnpp)
    return q


for cl, name, nup, ndn in ((s8, 'sqrt8', 3, 3), (s8, 'sqrt8', 4, 3), (s10, 'sqrt10', 3, 3)):
    for pname, p in (('Lange full', FULL), ('mixed', MIXED)):
        a, b = union(cl, p, nup, ndn), union(cl, ph(p), cl.N-nup, cl.N-ndn)
        d = a-b; spread = float(d.max()-d.min())
        wrong = dict(ph(p), tpp=p['tpp'])                       # t'' kept: not the image
        bad = union(cl, wrong, cl.N-nup, cl.N-ndn); bspread = float((a-bad).max()-(a-bad).min())
        assert spread < 1e-11*max(1.0, float(np.abs(a).max())) and bspread > 1e-4, (name, pname, spread, bspread)
        print(f'P2 PH {name} {pname} N={nup+ndn} <-> {2*cl.N-nup-ndn}: spectra differ by {float(np.mean(d)):+.10f} (constant to '
              f'{spread:.1e}); with t\'\' not mapped the difference spreads by {bspread:.3f}')

# ---------------------------------------------------------------- P3 U = 0
for cl, name, nup, ndn in ((s10, 'sqrt10', 3, 2), (c44, '4x4', 2, 2), (s8, 'sqrt8', 3, 3)):
    p0 = dict(t=1.0, tp=-0.25, tpp=0.15, U=0.0)
    eps = [-2*(math.cos(kx)+math.cos(ky))-4*p0['tp']*math.cos(kx)*math.cos(ky)-2*p0['tpp']*(math.cos(2*kx)+math.cos(2*ky))
           for kx, ky in cl.momenta()]
    one = lambda n: [sum(eps[i] for i in c) for c in itertools.combinations(range(cl.N), n)]
    ref = np.sort([a+b for a in one(nup) for b in one(ndn)])
    w = union(cl, p0, nup, ndn); dv = float(np.abs(w-ref).max())
    assert dv < 1e-12*max(1.0, float(np.abs(ref).max())), dv
    print(f'P3 U=0 {name} N_up={nup} N_dn={ndn}: blocks = sums of eps(k) with -2t\'\'(cos 2kx + cos 2ky), max dev {dv:.1e}')

# ---------------------------------------------------------------- P4
base = dict(t=1.0, tp=0.07, tn=0.54, tnp=0.05, U=12.93, Vud=0.09, tc=0.09)
a, b = hs.hubbard_model(s8, **base), hs.hubbard_model(s8, **base, tpp=0.0, tnpp=0.0)
assert a == b and "T_t''" not in a['bonds'] and "T_tn''" not in a['tn_bonds']
e = hs.HubbardSym(s8, nup=3, ndn=3, k=(0.0, 0.0), irrep='A1', flip=1, **hs.hubbard_model(s8, **FULL))
assert "T_t''" in e.terms() and "T_tn''" in e.terms()
H = dense(e); w, V = np.linalg.eigh(H)
te = hs.term_expectations(e, np.ascontiguousarray(V[:, 0]))
assert abs(te['sum']-w[0]) < 1e-11 and abs(te['H']-w[0]) < 1e-11, (te, w[0])
ttpp, ttnpp = te["T_t''"], te["T_tn''"]
print(f'P4 tpp = tnpp = 0: the same keywords; sqrt8 N=6 (0,0) A1 +1 lowest level {w[0]:+.12f}: <T_t\'\'> {ttpp:+.12f}, '
      f'<T_tn\'\'> {ttnpp:+.12f}, terms add up to <H> ({abs(te["sum"]-w[0]):.1e})')
print(f'test_hubbard_tpp: all checks passed in {time.perf_counter()-T0:.0f} s')
