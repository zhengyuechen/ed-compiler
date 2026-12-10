#!/usr/bin/env python3
"""Kohn Drude weight D_0 = d^2 E_0 / dA_x^2 (edc.hubbard.kohn) against references built here on the full (N_up, N_dn)
basis, operator by operator, from the Peierls-phase Hamiltonian H(A) (every image of every bond with its own dx; pair
part of t_c with charge 2, spin-flip part without phase).

K1  sqrt8 (several models, N = 6, 8, 10) and sqrt10 (point group C2 only): D_0 against the sum over states
    <H''> - 2 sum_n |<n|H'|0>|^2 / (E_n - E_0) of the full basis, H^(n) = d^n H(A) / dA^n at 0 from the same builder as
    H(A), to 1e-10; <tau_xx> against <H''>, |K_x psi|^2 against <J_x^2> = <psi|H'^+ H'|psi>, to 1e-11.
K2  sqrt8: the sum over states against a finite-difference second derivative of E_0(A) (Richardson, A <= 0.08).
K3  continued fraction: Lambda after each step against a dense solve in the current sector; a fixed number of steps
    runs that many steps unless the Krylov space is exhausted (beta ~ 0), where it stops with the exact value.
K4  U = 0, closed shell (sqrt8, N = 6): Lambda = 0 and D_0 = sum over occupied k of d^2 eps / dA^2.
K5  particle-hole duality c -> (-1)^(x+y) c+: D_0(H, N) = D_0(H', 2L - N), (t, t_n) -> (t + 2 t_n, -t_n),
    (t', t'_n) -> (-t' - 2 t'_n, t'_n), (t'', t''_n) -> (-t'' - 2 t''_n, t''_n).
K9  third neighbours t'', t''_n ('Lange full' in K1, K2 and K5, sqrt10 in K1): on sqrt8 the four images of a pair have
    dx = +2, 0, -2, 0 (no current, tau 8 per unit amplitude), on sqrt10 one image per pair.
K7  tab=False (group action by byte tables) gives the same K_x psi, tau_xx psi and D_0 as the rank tables.
K8  a sector that is not the ground state (sqrt8 t-t', N = 8, By): its current sector holds the ground state, drude()
    returns below < 0 and warns.
K6  the Kohn library is separate: products of the ground-state and current-sector engines, and of another engine that
    shares their compiled library, are the same bits before and after K_x and tau_xx."""
import math
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl
import edc.lattice.square as el
import edc.hubbard.sym as hs
import edc.hubbard.kron as hk
import edc.hubbard.kohn as ko

NN, DG, TH = ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((2, 0), (0, 2))


# ---------------------------------------------------------------- reference H(A) and its derivatives
def build(cl, p, nup, ndn, A=0.0, order=0):
    """d^order H(A) / dA^order on the full basis iu * len(dn) + id, from the definitions (complex CSR)."""
    L = cl.N
    up, dn = hk.basis(L, nup), hk.basis(L, ndn); du, dd = len(up), len(dn)
    U_ = np.repeat(up, dd); D_ = np.tile(dn, du); idx = np.arange(du*dd)
    rows, cols, vals = [], [], []

    def term(opu, opd, amp):
        oku, nu, su = hk._apply(U_, opu) if opu else (np.ones(len(U_), bool), U_, np.ones(len(U_)))
        okd, nd, sd = hk._apply(D_, opd) if opd else (np.ones(len(D_), bool), D_, np.ones(len(D_)))
        ok = oku & okd
        rows.append(np.searchsorted(up, nu[ok])*dd+np.searchsorted(dn, nd[ok])); cols.append(idx[ok]); vals.append(amp*su[ok]*sd[ok])

    def both(opu, opd, h, q, dx):
        """h O exp(i q A dx) + h.c., differentiated `order` times."""
        f = (1j*q*dx)**order*np.exp(1j*q*A*dx)
        term(opu, opd, h*f)
        dg = lambda op: [(1, op[1][1]), (0, op[0][1])] if op else op
        term(dg(opu), dg(opd), h*np.conj(f))

    def images(vecs):
        for s in range(L):
            x, y = cl.coord[s]
            for dx, dy in vecs:
                yield s, cl.site(x+dx, y+dy), dx

    for vecs, t, tn in ((NN, p.get('t', 0.0), p.get('tn', 0.0)), (DG, p.get('tp', 0.0), p.get('tnp', 0.0)),
                        (TH, p.get('tpp', 0.0), p.get('tnpp', 0.0))):
        for s, o, dx in images(vecs):
            hop = [(1, o), (0, s)]                           # c+_o c_s: one electron s -> o
            if t:
                both(hop, None, -t, 1, dx); both(None, hop, -t, 1, dx)
            if tn:
                for k in (s, o):
                    both(hop, [(1, k), (0, k)], -tn, 1, dx)     # n_k,dn c+_o,up c_s,up
                    both([(1, k), (0, k)], hop, -tn, 1, dx)
    tc = p.get('tc', 0.0)
    if tc:
        for s, o, dx in images(NN):
            both([(1, o), (0, s)], [(1, o), (0, s)], tc, 2, dx)     # pair s -> o
            both([(1, o), (0, s)], [(1, s), (0, o)], tc, 0, dx)     # spin flip: no charge moves
    H = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(du*dd, du*dd))
    if order == 0:
        nu_ = np.array([[(s >> a) & 1 for a in range(L)] for s in U_], float)
        nd_ = np.array([[(s >> a) & 1 for a in range(L)] for s in D_], float)
        dg_ = p.get('U', 0.0)*np.sum(nu_*nd_, axis=1)
        for s, o, _ in images(NN):
            dg_ += p.get('V', 0.0)*(nu_[:, s]+nd_[:, s])*(nu_[:, o]+nd_[:, o])
            dg_ += p.get('Vud', 0.0)*(nu_[:, s]*nd_[:, o]+nu_[:, o]*nd_[:, s])
        H = H+sps.diags(dg_)
    return H.tocsr()


def full_ground(H0):
    n = H0.shape[0]
    if n <= 5000:
        w, V = np.linalg.eigh(H0.toarray())
        return w, V
    w, V = spl.eigsh(H0, k=3, which='SA', tol=0, v0=np.ones(n))
    o = np.argsort(w)
    return w[o], V[:, o]


def reference(cl, p, nup, ndn):
    """Full-basis E_0, gap, D_0 (sum over states), <H''>, <J^2>."""
    H0 = build(cl, p, nup, ndn).real.tocsr()
    H1 = build(cl, p, nup, ndn, order=1); H2 = build(cl, p, nup, ndn, order=2)
    assert abs(H1.real).max() < 1e-14 and abs(H2.imag).max() < 1e-14
    K = (-1j*H1).real.tocsr()                                # K = -i H'
    w, V = full_ground(H0)
    E0, psi = w[0], V[:, 0]
    phi = K @ psi
    if H0.shape[0] <= 5000:
        c = V[:, 1:].T @ phi
        lam = 2*float(np.sum(c*c/(w[1:]-E0)))
    else:
        x = spl.minres(H0, phi, shift=E0, rtol=1e-15, maxiter=20000)[0] if 'rtol' in spl.minres.__code__.co_varnames \
            else spl.minres(H0, phi, shift=E0, tol=1e-15, maxiter=20000)[0]
        x -= psi*(psi @ x)
        lam = 2*float(phi @ x)
    tau = float(psi @ (H2.real @ psi))
    return dict(E0=E0, gap=w[1]-w[0], D0=tau-lam, tau=tau, J2=float(phi @ phi), Lambda=lam)


def ground_sector(cl, p, nup, ndn, E0):
    """The real sector (restricted to {E, C2, Mx, My}) whose lowest level is E0."""
    best = None
    for k in cl.momenta():
        if any(abs(math.sin(kk)) > 1e-9 for kk in k):           # real characters: k components 0 or pi
            continue
        seen = set()
        for ir in ('A1', 'A2', 'Bx', 'By'):
            ops = ko._sector_ops(cl, k, ir)
            sig = tuple((o, el.IRREPS[ir][o]) for o in ops)
            if sig in seen:
                continue
            seen.add(sig)
            for fl in ((1, -1) if nup == ndn else (0,)):
                e = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=list(ko.XOPS), stored=False,
                                  **hs.hubbard_model(cl, **p))
                if e.dim == 0:
                    continue
                en = hs.lanczos(e, tol=1e-14)[0]
                if best is None or en < best[0]:
                    best = (en, k, ir, fl)
    if best is None or abs(best[0]-E0) > 1e-10*max(1.0, abs(E0)):
        return None                                            # the ground state lies at a complex momentum
    return best[1:]


def kohn_case(cl, p, nup, ndn, tag, check_fd=False):
    ref = reference(cl, p, nup, ndn)
    if ref['gap'] < 1e-6:
        print(f'K1 {tag}: degenerate ground state (gap {ref["gap"]:.1e}), skipped')
        return None
    sec = ground_sector(cl, p, nup, ndn, ref['E0'])
    if sec is None:
        print(f'K1 {tag}: ground state not in a real sector, skipped')
        return None
    k, ir, fl = sec
    kn = ko.Kohn(cl, nup, ndn, k=k, irrep=ir, flip=fl, **p)
    r = kn.drude()
    sc = max(1.0, abs(ref['D0']))
    dD, dt, dj = abs(r['D0']-ref['D0']), abs(r['tau']-ref['tau']), abs(r['phi2']-ref['J2'])
    assert abs(r['E0']-ref['E0']) < 1e-11*max(1.0, abs(ref['E0'])), (r['E0'], ref['E0'])
    assert dD < 1e-10*sc and dt < 1e-11*max(1.0, abs(ref['tau'])) and dj < 1e-11*max(1.0, ref['J2']), (tag, r, ref)
    print(f'K1 {tag}: sector k={tuple(round(float(x)/math.pi, 3) for x in k)}pi {ir}->{kn.irrep_dst} flip {fl:+d} dims {r["dims"]}; '
          f'D0 {r["D0"]:+.12f} (tau {r["tau"]:+.10f}, Lambda {r["Lambda"]:+.10f}, |K psi|^2 {r["phi2"]:.10f}); '
          f'dev D0 {dD:.1e}, tau {dt:.1e}, J2 {dj:.1e}; CF {r["cf"]["steps"]} steps'
          + (' (Krylov space exhausted)' if r['cf']['exhausted'] else ''))
    if check_fd:
        def E(A):
            H = build(cl, p, nup, ndn, A=A)
            return float(np.linalg.eigvalsh(H.toarray())[0]) if H.shape[0] <= 5000 else \
                float(spl.eigsh(H, k=1, which='SA', tol=0, v0=np.ones(H.shape[0], complex))[0][0])
        e0 = E(0.0); hs_ = (0.04, 0.02, 0.01, 0.005)
        R = {h: 2*(E(h)-e0)/h**2 for h in hs_}                 # E is even in A
        def rich(hh):                                          # removes the h^2 and h^4 terms
            R1 = [(4*R[hh[i+1]]-R[hh[i]])/3 for i in range(2)]
            return (16*R1[1]-R1[0])/15
        coarse, fd = rich(hs_[:3]), rich(hs_[1:])
        # E_0(A) of a sector with a strongly coupled level close by curves fast: steps of 0.02-0.08 left 6e-5 here (v1)
        assert abs(fd-ref['D0']) < 1e-7*sc, (R, coarse, fd, ref['D0'])
        print(f'K2 {tag}: finite-difference d^2 E0/dA^2, Richardson on h = {hs_[1:]}: {fd:+.12f} (on h = {hs_[:3]}: '
              f'{coarse:+.12f}); vs sum over states {abs(fd-ref["D0"]):.1e} ({abs(coarse-ref["D0"]):.1e}); '
              f'plain 2 (E(h) - E(0)) / h^2: ' + ', '.join(f'{h}: {v:+.9f}' for h, v in R.items()))
    return kn, r


# ---------------------------------------------------------------- K1, K2
s8 = el.Cluster((2, 2), (-2, 2))
s10 = el.Cluster((3, 1), (-1, 3))
assert s8.N == 8 and s10.N == 10
MODELS = {
    'Hubbard t\'': dict(t=1.0, tp=0.07, U=12.93),
    'Lange': dict(t=1.0, tp=0.07, tn=0.54, U=12.93, Vud=0.09, tc=0.09),
    'Lange+tnp': dict(t=1.0, tp=0.07, tn=0.54, tnp=0.05, U=12.93, Vud=0.09, tc=0.09),
    'mixed': dict(t=1.0, tp=-0.25, tn=0.54, tnp=0.05, U=8.0, V=0.29, Vud=0.09, tc=0.3, allow_su2_breaking=True),
    'Lange full': dict(t=1.0, tp=0.07, tpp=-0.05, tn=0.54, tnp=0.05, tnpp=-0.07, U=12.93, Vud=0.09, tc=0.09),
}
m8, m10 = ko.x_moments(s8, TH), ko.x_moments(s10, TH)
assert len(m8) == 4 and all(m == (4.0, 0.0, 8.0) for m in m8.values()), m8
assert len(m10) == 20 and all(m[0] == 1.0 and m[2] == m[1]**2 for m in m10.values()) and any(m[1] for m in m10.values()), m10
print(f'K9 third-neighbour images: sqrt8 {len(m8)} pairs, (sum 1, sum dx, sum dx^2) = {sorted(set(m8.values()))}; '
      f'sqrt10 {len(m10)} pairs, {sorted(set(m10.values()))}')
done = 0; keep = None
for name, p in MODELS.items():
    for nup in (3, 4, 5):
        out = kohn_case(s8, p, nup, nup, f'sqrt8 {name} N={2*nup}', check_fd=(name in ('Lange', 'mixed', 'Lange full') and nup == 3))
        done += out is not None
        if out is not None and keep is None:
            keep = out
assert done >= 8, done
kn10 = None                                                    # sqrt10 (chiral: C2 only); the first non-degenerate case
for name, nup in (('Lange', 5), ('Lange', 3), ('Hubbard t\'', 5), ('mixed', 5), ('Lange', 4), ('mixed', 4)):
    out = kohn_case(s10, MODELS[name], nup, nup, f'sqrt10 {name} N={2*nup}')
    if out is not None:
        assert out[0].ops == ['E', 'C2']
        kn10 = out[0]; break
assert kn10 is not None
kf10 = next((o for o in (kohn_case(s10, MODELS['Lange full'], nup, nup, f'sqrt10 Lange full N={2*nup}') for nup in (5, 3, 4))
             if o is not None), None)
assert kf10 is not None

# ---------------------------------------------------------------- K3 continued fraction
for kn, tag in ((keep[0], 'sqrt8'), (kn10, 'sqrt10')):
    psi, E0, _ = kn.ground_state()
    phi = kn.apply_current_x(psi)
    d = kn.dst
    Hd = np.zeros((d.dim, d.dim)); x = np.zeros(d.dim); y = np.empty(d.dim)
    for c in range(d.dim):
        x[:] = 0; x[c] = 1; d.matvec(x, y); Hd[:, c] = y
    w, V = np.linalg.eigh(Hd)
    cc = V.T @ phi; lam = 2*float(np.sum(cc*cc/(w-E0)))
    full = kn.lambda_cf(phi, E0, steps=d.dim+50, fixed=True)
    assert full['steps'] == d.dim+50 or full['exhausted'], full['steps']
    assert abs(full['Lambda']-lam) < 1e-11*max(1.0, abs(lam)), (full['Lambda'], lam)
    short = kn.lambda_cf(phi, E0, steps=12, fixed=True)
    assert short['steps'] == 12 or short['exhausted'], short['steps']
    conv = kn.lambda_cf(phi, E0)
    assert conv['converged'] or conv['exhausted']
    assert abs(conv['Lambda']-lam) < 1e-11*max(1.0, abs(lam))
    errs = [abs(h-lam) for h in full['history']]
    first = next((i+1 for i, e in enumerate(errs) if e < 1e-12*max(1.0, abs(lam))), None)
    print(f'K3 {tag}: dense Lambda {lam:+.12f} (current sector {d.dim} states, lowest {w[0]-E0:+.4f} above E0); fixed {d.dim+50} steps: '
          f'{full["steps"]} run, exhausted {full["exhausted"]}, dev {abs(full["Lambda"]-lam):.1e}; error after 2/5/10 steps '
          f'{errs[min(1, len(errs)-1)]:.1e}/{errs[min(4, len(errs)-1)]:.1e}/{errs[min(9, len(errs)-1)]:.1e}, below 1e-12 from step {first}; '
          f'default stop after {conv["steps"]} steps (converged {conv["converged"]}, exhausted {conv["exhausted"]}); 12 fixed steps: {short["steps"]} run')

# ---------------------------------------------------------------- K4 U = 0 closed shell
p0 = dict(t=1.0, tp=-0.25, U=0.0)
ref = reference(s8, p0, 3, 3)
k, ir, fl = ground_sector(s8, p0, 3, 3, ref['E0'])
r = ko.Kohn(s8, 3, 3, k=k, irrep=ir, flip=fl, **p0).drude()
t_, tp_ = p0['t'], p0['tp']
ana = 2*sum(2*t_*(math.cos(kx)+0*math.cos(ky))+4*tp_*math.cos(kx)*math.cos(ky) for kx, ky in ((0, 0), (math.pi, 0), (0, math.pi)))
assert abs(r['Lambda']) < 1e-12 and abs(r['D0']-ana) < 1e-12 and abs(r['D0']-ref['D0']) < 1e-12, (r, ana)
print(f'K4 U=0 sqrt8 N=6 closed shell (t={t_}, t\'={tp_}): Lambda {r["Lambda"]:.1e}, |K psi|^2 {r["phi2"]:.1e}, '
      f'D0 {r["D0"]:+.12f} = sum over occupied k of d^2 eps/dA^2 {ana:+.12f}')


# ---------------------------------------------------------------- K5 particle-hole
def ph(p):
    q = dict(p); tn, tnp, tnpp = p.get('tn', 0.0), p.get('tnp', 0.0), p.get('tnpp', 0.0)
    q.update(t=p['t']+2*tn, tn=-tn, tp=-p.get('tp', 0.0)-2*tnp, tnp=tnp)
    if 'tpp' in p or 'tnpp' in p:
        q.update(tpp=-p.get('tpp', 0.0)-2*tnpp, tnpp=tnpp)
    return q


nph = 0
for p, nup in ((MODELS['mixed'], 3), (MODELS['mixed'], 4), (MODELS['Lange full'], 3)):
    nm = 'Lange full ' if 'tpp' in p else ''
    a = kohn_case(s8, p, nup, nup, f'PH {nm}H N={2*nup}')
    b = kohn_case(s8, ph(p), 8-nup, 8-nup, f'PH {nm}H\' N={16-2*nup}')
    if a is None or b is None:
        continue
    dv = abs(a[1]['D0']-b[1]['D0']); nph += 1
    assert dv < 1e-10*max(1.0, abs(a[1]['D0'])), dv
    print(f'K5 PH {nm}: D0(H, N={2*nup}) {a[1]["D0"]:+.12f} = D0(H\', N={16-2*nup}) {b[1]["D0"]:+.12f}, dev {dv:.1e}')
assert nph >= 2

# ---------------------------------------------------------------- K6 library isolation
kn = keep[0]
rng = np.random.default_rng(3)
xs, xd = rng.standard_normal(kn.src.dim), rng.standard_normal(kn.dst.dim)
# an engine with the same source as the ground-state engine (one shared library, bound last to the twin)
twin = hs.HubbardSym(s8, nup=kn.src.nup, ndn=kn.src.ndn, k=kn.src.k, irrep=kn.src.irrep, flip=kn.src.flip,
                     point_ops=list(ko.XOPS), stored=False, **hs.hubbard_model(s8, **kn.params))
assert twin.src == kn.src.src and twin.lib._name == kn.src.lib._name
assert kn.lib._name not in (kn.src.lib._name, kn.dst.lib._name)
fly = lambda e, x: e._mv_fly(x, np.empty_like(x)).copy()
tw0 = twin.matvec(xs, np.empty_like(xs)).copy()
before = [fly(kn.src, xs), fly(kn.dst, xd), kn.src.matvec(xs, np.empty_like(xs)).copy(), kn.dst.matvec(xd, np.empty_like(xd)).copy()]
tw1 = twin.matvec(xs, np.empty_like(xs)).copy()
kn.apply_current_x(xs); kn.apply_tau_xx(xs)
tw2 = twin.matvec(xs, np.empty_like(xs)).copy()
after = [fly(kn.src, xs), fly(kn.dst, xd), kn.src.matvec(xs, np.empty_like(xs)).copy(), kn.dst.matvec(xd, np.empty_like(xd)).copy()]
assert all(np.array_equal(a_, b_) for a_, b_ in zip(before, after)) and np.array_equal(tw0, tw1) and np.array_equal(tw1, tw2)
assert np.array_equal(tw0, before[0])
print('K6 K_x and tau_xx run in a library of their own: products of both engines (and of another engine) are the same bits')

# ---------------------------------------------------------------- K7 tab=False
import warnings
kt = ko.Kohn(s8, kn.src.nup, kn.src.ndn, k=kn.src.k, irrep=kn.src.irrep, flip=kn.src.flip, tab=False, **kn.params)
assert kt.src.tab is False and kn.src.tab is True and 'rep_t' not in kt.src_text
psi, E0, _ = kn.ground_state()
dphi = float(np.max(np.abs(kn.apply_current_x(psi)-kt.apply_current_x(psi))))
dtau = float(np.max(np.abs(kn.apply_tau_xx(psi)-kt.apply_tau_xx(psi))))
r1, r2 = kn.drude(), kt.drude()
assert dphi < 1e-14 and dtau < 1e-14 and abs(r1['D0']-r2['D0']) < 1e-12, (dphi, dtau, r1['D0'], r2['D0'])
print(f'K7 tab=False: K_x psi dev {dphi:.1e}, tau_xx psi dev {dtau:.1e}, D0 {r2["D0"]:+.12f} vs {r1["D0"]:+.12f} '
      f'(dev {abs(r1["D0"]-r2["D0"]):.1e}); below {r2["below"]:+.4f}')

# ---------------------------------------------------------------- K8 not the ground state
pt = MODELS['Hubbard t\'']
g = ko.Kohn(s8, 4, 4, k=(0.0, 0.0), irrep='A1', flip=1, **pt).drude()
ex = ko.Kohn(s8, 4, 4, k=(0.0, 0.0), irrep='By', flip=1, **pt)
assert ex.irrep_dst == 'A1'
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter('always')
    r = ex.drude()
assert g['below'] > 0 and r['below'] < 0 and r['E0'] > g['E0'] and any('not the ground' in str(w.message) for w in wl), (g, r)
print(f'K8 sqrt8 t-t\' N=8: ground state (A1 +1) below {g["below"]:+.4f}; By +1 (E0 {r["E0"]:+.6f} > {g["E0"]:+.6f}): '
      f'below {r["below"]:+.4f}, warning issued')
print('test_hubbard_kohn: all checks passed')
