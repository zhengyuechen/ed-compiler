#!/usr/bin/env python3
"""Three-band Emery model (edc.hubbard.emery + the new terms of edc.hubbard.sym) against independent references.

Reference: the full (N_up, N_dn) Hamiltonian in plain numpy in the PHYSICAL orbital gauge (hopping signs of the orbital
lobes, written out here, not taken from edc), and the physical symmetry action U(g) c+_a U(g)^-1 = sigma_g(a) c+_g(a) with
the lobe signs sigma (d_x2-y2: -1 under operations that swap x and y; p_x, p_y: the component of the rotated axis).
  T1  one hole: the union of the block spectra = the eigenvalues of the one-body matrix; non-bipartite 3x3: the uniform
      gauge raises without the (pi, pi) twist, and with it (complex bonds, dense here) has the physical spectrum; complex
      bonds and L > 32 orbitals raise in HubbardSym; spin-flip parity of the singlet ground states (f = (-1)^(M + S)).
  T2  2x2 CuO2, N_h = 2, 3, 4: every block of edc (uniform gauge) against the physical Hamiltonian projected on the block's
      PHYSICAL labels (map_emery_qnum): whole block spectra < 1e-12; the blocks rebuild the full spectrum and dimension.
  T3  edc.hubbard.kron (no symmetry, the new diagonal table) against the sym engine: Emery 2x2 and a single-band 8-site
      cluster with U, U_site, eps, V, V_updn; spectra < 1e-12; term expectation values of the ground state against dense
      references built here.
  T4  retune: run-time couplings (diagonal only: stored table kept; hopping: rebuilt; new structure: recompiled) against
      engines built from scratch (< 1e-13 relative); stored codes with three hopping amplitudes; term_expectations add up to
      <H> (< 1e-12).
Usage: test_emery.py"""
import itertools, math
import numpy as np
import scipy.sparse as sps
import edc.lattice.clusters as LC
import edc.lattice.square as el
import edc.hubbard.sym as hs
import edc.hubbard.emery as em
import edc.hubbard.kron as hk

pc = np.bitwise_count
TOL = 1e-12
PAR = dict(tpd=1.0, tpp=0.5, tpp2=0.15, Ud=6.0, Up=3.0, Delta_pd=3.5, Vpd=0.5)


def strings(L, n):
    s = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(L), n)], np.int64); s.sort(); return s


def lobes(cl):
    """Physical hopping entries (a, b, h) of c+_a c_b (+ h.c.), written out from the orbital phases."""
    out = []
    for c in range(cl.Nc):
        x, y = cl.cell_of[c]
        cu = cl.site(0, x, y); oxp, oxm = cl.site(1, x, y), cl.site(1, x-1, y); oyp, oym = cl.site(2, x, y), cl.site(2, x, y-1)
        out += [(cu, oxp, -PAR['tpd']), (cu, oxm, PAR['tpd']), (cu, oyp, PAR['tpd']), (cu, oym, -PAR['tpd']),
                (oxp, oyp, PAR['tpp']), (oxm, oyp, -PAR['tpp']), (oxm, oym, PAR['tpp']), (oxp, oym, -PAR['tpp']),
                (oxm, oxp, -PAR['tpp2']), (oym, oyp, -PAR['tpp2'])]
    return out


def full_h(L, hops, diag, su, sd):
    """hops: {(a, b): h} for c+_a c_b (both directions listed, complex allowed); diag(uu, dd) -> diagonal."""
    Du, Dd = len(su), len(sd); uu, dd = np.repeat(su, Dd), np.tile(sd, Du); n = Du*Dd
    idx = lambda u, d: np.searchsorted(su, u)*Dd+np.searchsorted(sd, d)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [diag(uu, dd).astype(complex)]
    for (a, b), h in hops.items():
        for sp in (0, 1):
            s = uu if sp == 0 else dd
            ok = np.flatnonzero((((s >> b) & 1) == 1) & (((s >> a) & 1) == 0)); s0 = s[ok]
            n1 = pc(s0 & ((np.int64(1) << b)-1)); s1 = s0 ^ (np.int64(1) << b)
            n2 = pc(s1 & ((np.int64(1) << a)-1)); s2 = s1 | (np.int64(1) << a)
            new = idx(s2, dd[ok]) if sp == 0 else idx(uu[ok], s2)
            rows.append(new); cols.append(ok); vals.append(h*np.where((n1+n2) % 2, -1.0, 1.0))
    H = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return H, uu, dd, idx


def directed(entries):
    h = {}
    for a, b, v in entries:
        h[(a, b)] = h.get((a, b), 0.0)+v; h[(b, a)] = h.get((b, a), 0.0)+np.conj(v)
    return h


def emery_diag(cl, Ud, Up, D, V):
    Nc = cl.Nc; md = (1 << Nc)-1; mp = ((1 << 3*Nc)-1) ^ md
    def f(uu, dd):
        e = Ud*pc(uu & dd & md)+Up*pc(uu & dd & mp)+D*(pc(uu & mp)+pc(dd & mp))
        for (a, b), v in em.emery_vpd_pairs(cl, V).items():
            e = e+v*(((uu >> a) & 1)+((dd >> a) & 1))*(((uu >> b) & 1)+((dd >> b) & 1))
        return e.astype(float)
    return f


def perm_sign(p, s):
    inv = np.zeros_like(s)
    for a in range(len(p)):
        for b in range(a+1, len(p)):
            if p[a] > p[b]:
                inv ^= ((s >> a) & 1) & ((s >> b) & 1)
    return np.where(inv, -1.0, 1.0)


def lobe_sign(cl, name):
    R = cl.ops[name]; sg = np.empty(cl.N)
    for t in range(cl.N):
        orb = t//cl.Nc
        sg[t] = (-1.0 if R[0, 0] == 0 else 1.0) if orb == 0 else \
                float(R[0, 0] if R[0, 0] else R[1, 0]) if orb == 1 else float(R[0, 1] if R[0, 1] else R[1, 1])
    return sg


def occ_sign(sg, s):
    out = np.ones(len(s))
    for a, v in enumerate(sg):
        if v < 0:
            out *= np.where((s >> a) & 1, -1.0, 1.0)
    return out


def phys_elements(cl, k, ir, fl, nup, ndn, allowed):
    perms, chars, ops = cl.group(k, ir, allowed=allowed)
    nT = len(perms)//len(ops)
    el_ = [(p, c, ops[i//nT], 0) for i, (p, c) in enumerate(zip(perms, chars))]
    if fl:
        el_ += [(p, c*fl, o, 1) for p, c, o, _ in el_]
    return el_


def apply_phys(cl, elem, uu, dd, idx, nup, ndn):
    p, c, o, f = elem
    a, b = (dd, uu) if f else (uu, dd)
    sg = lobe_sign(cl, o)
    img = idx(hs.apply_perm(p, a), hs.apply_perm(p, b))
    sig = ((-1.0)**(nup*ndn) if f else 1.0)*perm_sign(p, a)*perm_sign(p, b)*occ_sign(sg, a)*occ_sign(sg, b)
    return img, sig


def phys_block(cl, H, uu, dd, idx, nup, ndn, k, ir, fl, allowed):
    elems = phys_elements(cl, k, ir, fl, nup, ndn, allowed)
    acts = [apply_phys(cl, e_, uu, dd, idx, nup, ndn) for e_ in elems]
    imgs = np.array([a for a, _ in acts]); sig = np.array([s for _, s in acts])
    keyv = uu*(1 << cl.N)+dd; reps = np.flatnonzero(keyv == keyv[imgs].min(axis=0))
    cols = np.repeat(np.arange(len(reps)), len(elems))
    vv = (np.conj(np.array([e_[1] for e_ in elems]))[None, :]*sig[:, reps].T).ravel()
    Pm = sps.csc_matrix((vv, (imgs[:, reps].T.ravel(), cols)), shape=(H.shape[0], len(reps)))
    nrm = np.sqrt(np.asarray(abs(Pm.multiply(Pm.conj())).sum(axis=0))).ravel(); keep = np.flatnonzero(nrm > 1e-8)
    Q = Pm[:, keep] @ sps.diags(1/nrm[keep]); Hs = (Q.conj().T @ H @ Q).toarray()
    return np.linalg.eigvalsh((Hs+Hs.conj().T)/2) if len(keep) else np.array([])


def dense(e):
    """The block matrix of an engine from products on unit vectors (small blocks only)."""
    dt = np.float64 if e.real else np.complex128
    Hm = np.zeros((e.dim, e.dim), dt); x = np.zeros(e.dim, dt); y = np.empty(e.dim, dt)
    for c in range(e.dim):
        x[:] = 0; x[c] = 1; e.matvec(x, y); Hm[:, c] = y
    return Hm


def check_herm(Hm):
    return float(np.max(np.abs(Hm-Hm.conj().T))) if Hm.size else 0.0


cl2 = LC.LatticeCluster('cuo2', (2, 0), (0, 2))
assert cl2.N == 12 and cl2.is_bipartite() and len(cl2.point_ops()) == 8, (cl2.N, cl2.point_ops())
model2 = em.emery_model(cl2, **PAR)

# ---------------------------------------------------------------- T1
# U = V = 0, one hole of each spin: the block spectra = all sums e_i + e_j of the one-body levels (physical gauge, own signs)
h1 = np.zeros((12, 12))
for a, b, v in lobes(cl2):
    h1[a, b] += v; h1[b, a] += v
h1[np.arange(4, 12), np.arange(4, 12)] += PAR['Delta_pd']
e1 = np.linalg.eigvalsh(h1)
m0 = em.emery_model(cl2, **dict(PAR, Ud=0.0, Up=0.0, Vpd=0.0))
assert 'V_pairs' not in m0 and [n for n, *_ in hs._model(12, **m0)['diag']] == ['Delta_pd']
allev, tot = [], 0
for k, ir, fl, pops, mult in hs.sectors(cl2, 1, 1):
    e = hs.HubbardSym(cl2, nup=1, ndn=1, k=k, irrep=ir, flip=fl, point_ops=pops, **m0)
    tot += mult*e.dim
    if e.dim:
        allev += [np.linalg.eigvalsh(dense(e))]*mult
allev = np.sort(np.concatenate(allev)); ref = np.sort(np.add.outer(e1, e1).ravel())
d1 = float(np.max(np.abs(allev-ref)))
assert tot == 144 and d1 < TOL, (tot, d1)
print(f'T1 U = V = 0, (1,1), 2x2: blocks rebuild e_i + e_j of the one-body levels, max dev {d1:.1e}')
# non-bipartite 3x3: uniform gauge needs the (pi, pi) twist
cl3 = LC.LatticeCluster('cuo2', (3, 0), (0, 3)); assert not cl3.is_bipartite()
try:
    em.emery_bonds(cl3, 1.0, 0.5, 0.15); raise AssertionError('no error without twist')
except ValueError:
    pass
bt = em.emery_bonds(cl3, PAR['tpd'], PAR['tpp'], PAR['tpp2'], twist=(math.pi, math.pi))
assert any(isinstance(v, complex) for v in bt.values())
su = strings(27, 1); diag3 = lambda uu, dd: PAR['Delta_pd']*(pc(uu & (((1 << 27)-1) ^ 511))+pc(dd & (((1 << 27)-1) ^ 511))).astype(float)
Hp = full_h(27, directed(lobes(cl3)), diag3, su, su)[0].toarray()
Ht = full_h(27, directed([(a, b, -t) for (a, b), t in bt.items()]), diag3, su, su)[0].toarray()
d3 = float(np.max(np.abs(np.linalg.eigvalsh(Hp)-np.linalg.eigvalsh(Ht))))
assert d3 < TOL, d3
try:
    hs.HubbardSym(cl3, bt, 0.0, 1, 1, irrep='X0'); raise AssertionError('non-invariant bonds accepted')
except ValueError:
    pass
e3 = hs.HubbardSym(cl3, bt, 0.0, 1, 1, irrep='X0', twist=(math.pi, math.pi), stored=False)
assert not e3.real and e3.dim > 0
try:
    hs.HubbardSym(LC.LatticeCluster('cuo2', (4, 0), (0, 4)), {(0, 1): 1.0}, 1.0, 1, 1); raise AssertionError('L = 48 accepted')
except ValueError:
    pass
print(f'T1 3x3 (non-bipartite): rejects non-invariant bonds; with (pi, pi) twist the N_h = 2 spectrum equals the physical one, '
      f'max dev {d3:.1e}; complex engine constructs; L = 48 raises')

# ---------------------------------------------------------------- T2 (+ spin-flip parity of T1)
diag2 = emery_diag(cl2, PAR['Ud'], PAR['Up'], PAR['Delta_pd'], PAR['Vpd'])
hop2 = directed(lobes(cl2))
for nup, ndn in ((1, 1), (2, 1), (2, 2)):
    N = nup+ndn
    su, sd = strings(12, nup), strings(12, ndn)
    H, uu, dd, idx = full_h(12, hop2, diag2, su, sd)
    full = np.linalg.eigvalsh(H.toarray())
    # the lobe-signed symmetry operations commute with the physical Hamiltonian
    worst_c = 0.0
    for k, ir, fl, pops, mult in hs.sectors(cl2, nup, ndn)[:1]:
        for e_ in phys_elements(cl2, k, ir, 1 if nup == ndn else 0, nup, ndn, None):
            img, sig = apply_phys(cl2, e_, uu, dd, idx, nup, ndn)
            Ug = sps.csr_matrix((sig, (img, np.arange(len(img)))), shape=H.shape)
            worst_c = max(worst_c, abs(Ug @ H - H @ Ug).max())
    assert worst_c < 1e-13, worst_c
    allev, tot, worst, nb, gs = [], 0, 0.0, 0, None
    for k, ir, fl, pops, mult in hs.sectors(cl2, nup, ndn):
        e = hs.HubbardSym(cl2, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, **model2)
        tot += mult*e.dim
        if not e.dim:
            continue
        Hm = dense(e); assert check_herm(Hm) < 1e-13
        ev = np.linalg.eigvalsh((Hm+Hm.conj().T)/2); allev += [ev]*mult; nb += 1
        kp, irp = em.map_emery_qnum(cl2, k, ir, N, pops)
        evp = phys_block(cl2, H, uu, dd, idx, nup, ndn, kp, irp, fl, pops)
        assert len(evp) == len(ev), (k, ir, fl, kp, irp, len(ev), len(evp))
        worst = max(worst, float(np.max(np.abs(ev-evp))))
        if gs is None or ev[0] < gs[0]-1e-9:
            gs = (ev[0], kp, irp, fl)
    allev = np.sort(np.concatenate(allev))
    dfull = float(np.max(np.abs(allev-full)))
    assert tot == H.shape[0] and dfull < TOL and worst < TOL, (tot, H.shape[0], dfull, worst)
    if nup == ndn:                                         # singlet ground state: flip = (-1)^(M + S), S = 0
        assert gs[3] == (-1)**nup, gs
    print(f'T2 2x2 N_h={N} ({nup},{ndn}): {nb} blocks, sum mult x dim {tot} = {H.shape[0]}; full spectrum max dev {dfull:.1e}; '
          f'every block = physical block at map_emery_qnum labels, max dev {worst:.1e}; [H, U_phys(g)] {worst_c:.1e}; '
          f'ground state E {gs[0]:.12f} at physical k/pi {tuple(round(v/math.pi, 3) for v in gs[1])} {gs[2]} flip {gs[3]:+d}')

# ---------------------------------------------------------------- T3 kron against sym
def kron_model_emery(cl, p):
    m = hk.HubbardModel(cl.N)
    for (a, b), t in em.emery_bonds(cl, p['tpd'], p['tpp'], p['tpp2']).items():
        m.hop(a, b, t)
    for a in range(cl.Nc):
        m.site_U(a, p['Ud'])
    for a in range(cl.Nc, cl.N):
        m.site_U(a, p['Up']); m.site_eps(a, p['Delta_pd'])
    for (a, b), v in em.emery_vpd_pairs(cl, p['Vpd']).items():
        m.density(a, b, v)
    return m


def kron_dense(eng):
    Hm = np.zeros((eng.dim, eng.dim)); x = np.zeros(eng.dim); y = np.empty(eng.dim)
    for c in range(eng.dim):
        x[:] = 0; x[c] = 1; eng.matvec(x, y); Hm[:, c] = y
    return Hm


def blocks_spectrum(cl, nup, ndn, kw):
    allev = []
    for k, ir, fl, pops, mult in hs.sectors(cl, nup, ndn):
        e = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, **kw)
        if e.dim:
            allev += [np.linalg.eigvalsh(dense(e))]*mult
    return np.sort(np.concatenate(allev))


for nup, ndn in ((1, 1), (2, 1), (2, 2)):
    ke = hk.HubbardEngine(kron_model_emery(cl2, PAR), nup, ndn)
    Hk = kron_dense(ke); dk = float(np.max(np.abs(np.linalg.eigvalsh(Hk)-blocks_spectrum(cl2, nup, ndn, model2))))
    assert dk < TOL and float(np.max(np.abs(Hk-Hk.T))) < 1e-13, dk
    print(f'T3 Emery 2x2 ({nup},{ndn}): kron (diagonal table) spectrum = sym blocks, max dev {dk:.1e}')

# single band, 8 sites, every new diagonal term (U split between U and U_site, uniform eps, V, V_updn)
cs = el.Cluster((2, 2), (-2, 2)); bs = hs.hubbard_bonds(cs, 1.0, -0.25); nn = hs.hubbard_bonds(cs, 1.0)
kw8 = dict(bonds=bs, U=5.0, U_site=np.full(8, 3.0), eps_site={'mu': (range(8), -0.7)}, V_pairs={pr: 0.5 for pr in nn},
           Vud_pairs={pr: 0.09 for pr in nn}, allow_su2_breaking=True)     # V_updn alone (t_c: tests/test_hubbard_tn.py)
m8 = hk.HubbardModel(8)
for (a, b), t in bs.items():
    m8.hop(a, b, t)
m8.U = 5.0
for a in range(8):
    m8.site_U(a, 3.0); m8.site_eps(a, -0.7)
for (a, b) in nn:
    m8.density(a, b, 0.5); m8.density_ud(a, b, 0.09)
for nup, ndn in ((3, 3), (4, 3)):
    ke = hk.HubbardEngine(m8, nup, ndn); Hk = kron_dense(ke)
    dk = float(np.max(np.abs(np.linalg.eigvalsh(Hk)-blocks_spectrum(cs, nup, ndn, kw8))))
    assert dk < TOL, dk
    print(f'T3 single band 8 sites ({nup},{ndn}) U+U_site, eps, V, V_updn, t\': kron spectrum = sym blocks, max dev {dk:.1e}')

# term expectation values of a non-degenerate ground state against dense references (kron basis, written here)
nup, ndn = 2, 2
su, sd = strings(12, nup), strings(12, ndn); Du, Dd = len(su), len(sd); uu, dd = np.repeat(su, Dd), np.tile(sd, Du)
best = None
for k, ir, fl, pops, mult in hs.sectors(cl2, nup, ndn):
    e = hs.HubbardSym(cl2, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, **model2)
    if e.dim:
        w, V = np.linalg.eigh(dense(e))
        if best is None or w[0] < best[0]:
            best = (w[0], V[:, 0].copy(), e, mult, w[1]-w[0])
E0, psi, eg, mult, gap = best
assert mult == 1 and gap > 1e-6, (mult, gap)
te = eg.term_expectations(psi)
Hk = full_h(12, directed([(a, b, -t) for (a, b), t in em.emery_bonds(cl2, PAR['tpd'], PAR['tpp'], PAR['tpp2']).items()]),
            diag2, su, sd)[0].toarray().real
w, V = np.linalg.eigh(Hk); assert w[1]-w[0] > 1e-6 and abs(w[0]-E0) < TOL, (w[:2], E0)
phi = V[:, 0]
Nc = 4; md = (1 << Nc)-1; mp = ((1 << 12)-1) ^ md
ref = dict(U_d=PAR['Ud']*float(phi**2 @ pc(uu & dd & md)), U_p=PAR['Up']*float(phi**2 @ pc(uu & dd & mp)),
           Delta_pd=PAR['Delta_pd']*float(phi**2 @ (pc(uu & mp)+pc(dd & mp))))
ref['V_pd'] = float(phi**2 @ sum(v*(((uu >> a) & 1)+((dd >> a) & 1))*(((uu >> b) & 1)+((dd >> b) & 1))
                                 for (a, b), v in em.emery_vpd_pairs(cl2, PAR['Vpd']).items()))
for nm, part in em.emery_bonds(cl2, PAR['tpd'], PAR['tpp'], PAR['tpp2'], split=True).items():
    Ht = full_h(12, directed([(a, b, -t) for (a, b), t in part.items()]), lambda u_, d_: np.zeros(len(u_)), su, sd)[0].toarray().real
    ref[nm] = float(phi @ Ht @ phi)
dte = max(abs(te[nm]-ref[nm]) for nm in ref)
assert set(ref) == set(eg.terms()) and dte < 1e-12 and abs(te['sum']-te['H']) < TOL and abs(te['H']-E0) < TOL, (te, ref)
print('T3 term expectations, 2x2 N_h=4 ground state: ' + ', '.join(f'{nm} {te[nm]:+.10f}' for nm in eg.terms())
      + f'; max dev from dense {dte:.1e}; sum - <H> {te["sum"]-te["H"]:.1e}')

# ---------------------------------------------------------------- T4 retune, stored codes, term sums
rng = np.random.default_rng(1)
P2 = dict(PAR, tpd=1.1, tpp=0.4, tpp2=0.2, Ud=8.0, Up=3.5, Delta_pd=3.0, Vpd=0.3)
cl8 = LC.LatticeCluster('cuo2', (2, 2), (-2, 2))
assert cl8.N == 24 and cl8.is_bipartite()
cases = [(cl2, 2, 2, (0.0, 0.0), 'X0', 1, None), (cl2, 2, 1, (math.pi, 0.0), 'X0', 0, None),
         (cl8, 2, 2, (0.0, 0.0), 'X0', -1, None), (cl8, 2, 1, (math.pi/2, math.pi/2), 'X1', 0, None)]
for cl, nup, ndn, k, ir, fl, pops in cases:
    lg = cl.little_group(k); abel = all(cl._mul(a, b) == cl._mul(b, a) for a in lg for b in lg)
    pops = None if abel else cl.rotations()
    if ir not in cl.irrep_table(k, pops):
        ir = sorted(cl.irrep_table(k, pops))[-1]
    e = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, stored=False, **em.emery_model(cl, **PAR))
    f = hs.HubbardSym(cl, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, stored=False, **em.emery_model(cl, **P2))
    dt = np.float64 if e.real else np.complex128
    x = rng.standard_normal(e.dim).astype(dt) if e.real else (rng.standard_normal(e.dim)+1j*rng.standard_normal(e.dim))
    yf = f.matvec(x, np.empty_like(x)).copy(); sc = max(1.0, float(np.max(np.abs(yf))))
    # stored codes (three amplitudes) against on the fly
    y0 = e.matvec(x, np.empty_like(x)).copy()
    assert e.build_stored(budget=1e12); kind = 'codes' if len(e._st) == 4 else 'values'
    ds = float(np.max(np.abs(e.matvec(x, np.empty_like(x))-y0)))/sc
    assert ds < 1e-14 and (kind == 'codes') == e._codes_ok(), (ds, kind)
    st0 = e._st
    # diagonal only: run-time tables, the stored table is kept
    m2 = em.emery_model(cl, **dict(PAR, Ud=P2['Ud'], Up=P2['Up'], Delta_pd=P2['Delta_pd'], Vpd=P2['Vpd']))
    new = e.retune(U_site=m2['U_site'], eps_site=m2['eps_site'], V_pairs=m2['V_pairs'])
    assert not new and e._st is st0
    # hopping: same structure, stored table rebuilt
    new = e.retune(bonds=em.emery_model(cl, **P2)['bonds'])
    assert not new and e._st is not None and e._st is not st0
    d4 = float(np.max(np.abs(e.matvec(x, np.empty_like(x))-yf)))/sc
    d4f = float(np.max(np.abs(e._mv_fly(x, np.empty_like(x))-yf)))/sc
    assert d4 < 1e-13 and d4f < 1e-13, (d4, d4f)
    # new structure (V_pd switched off, then on): recompiled
    assert e.retune(V_pairs=None) and e.retune(V_pairs=em.emery_model(cl, **P2)['V_pairs'])
    d5 = float(np.max(np.abs(e.matvec(x, np.empty_like(x))-yf)))/sc
    assert d5 < 1e-13, d5
    te = e.term_expectations(x)
    assert abs(te['sum']-te['H']) < TOL*max(1.0, abs(te['H'])), te
    print(f'T4 N={cl.N} ({nup},{ndn}) k/pi {tuple(round(v/math.pi, 3) for v in k)} {ir} flip {fl:+d} '
          f'dim {e.dim} real {e.real}: stored {kind} vs fly {ds:.1e}; retune diag (table kept) + hop (rebuilt) vs new engine {d4:.1e} '
          f'(fly {d4f:.1e}); recompiled {d5:.1e}; terms sum - <H> {te["sum"]-te["H"]:.1e}')


# ---------------------------------------------------------------- T5: sign of tpp2 (fixes the convention)
# Lange et al. say "all considered hopping contributions are negative"; for the across-Cu tpp2 this cannot hold literally
# together with tpd, tpp (loop O_x(x-1) -> Cu -> O_x(x): product +tpp2 tpd^2 here).  Our tpp2 > 0 (physical h = -tpp2,
# uniform +tpp2) raises the p_x level at (pi, 0) by 2 tpp2, so E(pi, 0) - E(pi/2, pi/2) of the lowest hole band grows with
# tpp2 (Table I: t'/t grows with t'_pp).  Non-interacting, Delta_pd = 3.5, tpp = 0.5, on the sqrt8 cluster.
cl8 = LC.LatticeCluster('cuo2', (2, 2), (-2, 2)); assert cl8.is_bipartite()
def one_body(cl, entries, D):
    H = np.zeros((cl.N, cl.N))
    for a, b, h in entries:
        H[a, b] += h; H[b, a] += h
    for t in range(cl.N):
        if cl.where(t)[0] != 0:
            H[t, t] += D
    return H
def band_min(cl, H, k):
    V = np.zeros((cl.N, 3), complex)
    for t in range(cl.N):
        orb, x, y = cl.where(t)
        V[t, orb] = np.exp(1j*(k[0]*x+k[1]*y))/math.sqrt(cl.Nc)
    Hk = V.conj().T @ H @ V
    assert np.max(np.abs(H @ V-V @ Hk)) < TOL                 # k is a momentum of the cluster
    return float(np.linalg.eigvalsh(Hk)[0])
gap = {}
for tp2 in (-0.15, 0.0, 0.15):
    Hp = one_body(cl8, [(a, b, h) for a, b, h, _ in em.physical_hoppings(cl8, 1.0, 0.5, tp2)], 3.5)
    Hu = one_body(cl8, [(a, b, -t) for (a, b), t in em.emery_bonds(cl8, 1.0, 0.5, tp2).items()], 3.5)
    d5 = float(np.max(np.abs(np.linalg.eigvalsh(Hp)-np.linalg.eigvalsh(Hu))))
    assert d5 < TOL, d5
    kx, kd = (math.pi, 0.0), (math.pi/2, math.pi/2)
    gp = band_min(cl8, Hp, kx)-band_min(cl8, Hp, kd)
    # uniform gauge, one particle: k_phys = k + (pi, pi)
    gu = band_min(cl8, Hu, (kx[0]-math.pi, kx[1]-math.pi))-band_min(cl8, Hu, (kd[0]-math.pi, kd[1]-math.pi))
    assert abs(gp-gu) < TOL, (gp, gu)
    gap[tp2] = gp
    print(f'T5 tpp2 = {tp2:+.2f}: one-body spectra physical vs uniform {d5:.1e}; lowest hole band E(pi,0) - E(pi/2,pi/2) = '
          f'{gp:.12f} (uniform gauge at k - (pi,pi): {gu - gp:+.1e})')
assert gap[0.15] > gap[0.0] > gap[-0.15], gap
print('T5 E(pi,0) - E(pi/2,pi/2) grows with tpp2: tpp2 > 0 is the sign of Lange et al. Table I')

print('test_emery: all checks passed')
