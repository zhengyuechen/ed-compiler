#!/usr/bin/env python3
"""Complex twist of edc.hubbard.sym (hubbard_model(..., twist=)) against references built here on the full (N_up, N_dn)
basis, operator by operator, every image of every bond with its own phase exp(i q A . d) (q = 1 hopping, the whole
t + t_n amplitude, also t', t'' and t'_n, t''_n; q = 2 pair part of t_c; q = 0 its spin-flip part), in the uniform gauge (phase on every image) or the
boundary gauge (phase exp(i q theta . n) only on images that leave the cell through n periods).

W0  twist None and (0, 0): the same generated source and the same products (bits) as before, four model classes.
W1  gauge: the blocks of the engine (uniform gauge, every sector of sectors(twist=), with multiplicities) rebuild the
    boundary-gauge spectrum (dense) to 1e-12; t_n, t'_n, t''_n, t_c != V_ud (charge 2 and charge 0 parts of t_c) included;
    3x3: the (2, 0) image of a pair is its (-1, 0) nearest-neighbour image, with another phase.
W2  periodicity: theta -> theta + 2 pi e_mu gives the same spectrum, block by block when matched by K_phys.
W3  every block's eigenvalues lie in the uniform-gauge spectrum (sqrt8, sqrt10); Hermiticity of every complex block with
    random complex vectors; stored and on-the-fly products are the same bits.
W4  U = 0: each block (k, translations only) holds exactly the free-fermion levels sum eps(p - A) with total kinetic
    momentum sum (p - A) = the block's K_phys.
W5  Kohn: d^2 E_0 / dA_x^2 at A = 0 from the twisted engine (Richardson, dense blocks) equals edc.hubbard.kohn's D_0.
W6  particle-hole c -> (-1)^(x+y) c+: spectrum of H at A, N equals that of H' at -A, 2L - N, up to a constant.
W7  SU(2) under twist (t_c = V_ud): every level with S_z = 3/2 is a level with S_z = 1/2 (same block); t_c != V_ud breaks it.
W8  errors: complex bonds whose phases the group does not keep raise; retune keeps a complex engine complex.
Usage: test_hubbard_twist.py [cpu|gpu]   (gpu: every block also against the CPU engine, products to 1e-13)"""
import sys, math, time
import numpy as np
import scipy.sparse as sps
import edc.lattice.square as el
import edc.hubbard.sym as hs
import edc.hubbard.kron as hk
import edc.hubbard.kohn as ko

DEVICE = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
NN, DG, TH = ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((2, 0), (0, 2))
TW = (0.37, 1.21)
T0 = time.perf_counter()
s8 = el.Cluster((2, 2), (-2, 2))
s10 = el.Cluster((3, 1), (-1, 3))
c33 = el.Cluster((3, 0), (0, 3))                               # (2, 0) is the image (-1, 0) of a nearest-neighbour bond
MODELS = {
    'Lange': dict(t=1.0, tp=0.07, tpp=-0.05, tn=0.54, tnp=0.05, tnpp=-0.07, U=12.93, Vud=0.09, tc=0.09),
    'mixed': dict(t=1.0, tp=-0.25, tpp=0.15, tn=0.54, tnp=0.05, tnpp=-0.2, U=8.0, V=0.29, Vud=0.09, tc=0.3, allow_su2_breaking=True),
}


# ---------------------------------------------------------------- references
def reference(cl, p, nup, ndn, twist=(0.0, 0.0), gauge='uniform'):
    """H on the full basis iu * len(dn) + id (complex CSR), from the definitions."""
    L = cl.N
    A = np.linalg.solve(cl.M.T.astype(float), np.array(twist, float))
    Minv = np.linalg.inv(cl.M.astype(float))
    up, dn = hk.basis(L, nup), hk.basis(L, ndn); du, dd = len(up), len(dn)
    U_ = np.repeat(up, dd); D_ = np.tile(dn, du); idx = np.arange(du*dd)
    rows, cols, vals = [], [], []

    def term(opu, opd, amp):
        oku, nu, su = hk._apply(U_, opu) if opu else (np.ones(len(U_), bool), U_, np.ones(len(U_)))
        okd, nd, sd = hk._apply(D_, opd) if opd else (np.ones(len(D_), bool), D_, np.ones(len(D_)))
        ok = oku & okd
        rows.append(np.searchsorted(up, nu[ok])*dd+np.searchsorted(dn, nd[ok])); cols.append(idx[ok]); vals.append(amp*su[ok]*sd[ok])

    dg = lambda op: [(1, op[1][1]), (0, op[0][1])] if op else op

    def both(opu, opd, h, ph):
        term(opu, opd, h*ph); term(dg(opu), dg(opd), h*np.conj(ph))

    def images(vecs):
        for s in range(L):
            x, y = cl.coord[s]
            for v in vecs:
                o = cl.site(x+v[0], y+v[1])
                if gauge == 'uniform':
                    d = np.array(v, float)
                else:                                          # the period vector the image crosses (0 inside the cell)
                    d = np.array([x+v[0], y+v[1]], float)-np.array(cl.coord[o], float)
                    n = Minv @ d
                    assert np.allclose(n, np.round(n))
                yield s, o, d

    ph = lambda q, d: complex(np.exp(1j*q*float(A @ d)))
    shells = [(NN, p.get('t', 0.0), p.get('tn', 0.0)), (DG, p.get('tp', 0.0), p.get('tnp', 0.0)),
              (TH, p.get('tpp', 0.0), p.get('tnpp', 0.0))]
    for vecs, t, tn in shells:
        for s, o, d in images(vecs):
            hop = [(1, o), (0, s)]                             # c+_o c_s: one electron s -> o along d
            if t:
                both(hop, None, -t, ph(1, d)); both(None, hop, -t, ph(1, d))
            if tn:
                for k in (s, o):
                    both(hop, [(1, k), (0, k)], -tn, ph(1, d))
                    both([(1, k), (0, k)], hop, -tn, ph(1, d))
    tc = p.get('tc', 0.0)
    if tc:
        for s, o, d in images(NN):
            both([(1, o), (0, s)], [(1, o), (0, s)], tc, ph(2, d))     # pair s -> o: charge 2
            both([(1, o), (0, s)], [(1, s), (0, o)], tc, 1.0)          # spin flip: no charge moves
    nu_ = ((U_[:, None] >> np.arange(L)) & 1).astype(float)
    nd_ = ((D_[:, None] >> np.arange(L)) & 1).astype(float)
    diag = p.get('U', 0.0)*np.sum(nu_*nd_, axis=1)
    for s, o, _ in images(NN):
        diag += p.get('V', 0.0)*(nu_[:, s]+nd_[:, s])*(nu_[:, o]+nd_[:, o])
        diag += p.get('Vud', 0.0)*(nu_[:, s]*nd_[:, o]+nu_[:, o]*nd_[:, s])
    rows.append(idx); cols.append(idx); vals.append(diag.astype(complex))
    return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(du*dd, du*dd))


def ref_spectrum(cl, p, nup, ndn, twist, gauge):
    H = reference(cl, p, nup, ndn, twist, gauge).toarray()
    herm = float(np.abs(H-H.conj().T).max())
    assert herm < 1e-13, herm
    return np.linalg.eigvalsh(H)


def dense(e):
    """The block's matrix from products with unit vectors (complex blocks: the product of a complex engine)."""
    xp, n = e.xp, e.dim
    dt = np.float64 if e.real else np.complex128
    H = np.zeros((n, n), dt); x = xp.zeros(n, dt); y = xp.empty(n, dt)
    for c in range(n):
        x[:] = 0; x[c] = 1; e.matvec(x, y); H[:, c] = y.get() if xp is not np else y
    return H


def engine(cl, p, nup, ndn, twist, device=DEVICE, **kw):
    return hs.HubbardSym(cl, nup=nup, ndn=ndn, device=device, **kw, **hs.hubbard_model(cl, **p, twist=twist))


def blocks(cl, p, nup, ndn, twist, check_cpu=True):
    """(engine, eigenvalues, multiplicity) of every block of sectors(twist=); on a GPU every block also against the CPU."""
    out = []
    for k, ir, fl, pops, mult in hs.sectors(cl, nup, ndn, twist=twist):
        e = engine(cl, p, nup, ndn, twist, k=k, irrep=ir, flip=fl, point_ops=pops)
        if e.dim == 0:
            continue
        H = dense(e)
        dh = float(np.abs(H-H.conj().T).max())
        assert dh < 1e-13*max(1.0, float(np.abs(H).max())), (k, ir, fl, dh)
        if DEVICE == 'gpu' and check_cpu:
            c = engine(cl, p, nup, ndn, twist, device='cpu', k=k, irrep=ir, flip=fl, point_ops=pops)
            dc = float(np.abs(H-dense(c)).max())
            assert c.dim == e.dim and dc < 1e-13*max(1.0, float(np.abs(H).max())), (k, ir, fl, dc)
            GPU_CPU.append(dc)
        out.append((e, np.linalg.eigvalsh((H+H.conj().T)/2), mult))
    return out


def union(bl):
    return np.sort(np.concatenate([np.repeat(w, m) for _, w, m in bl]))


def scale(w):
    return max(1.0, float(np.abs(w).max()))


GPU_CPU = []


def kkey(cl, K):
    """K modulo 2 pi Z^2 (the reciprocal lattice of the square lattice)."""
    f = np.array(K, float)/(2*math.pi)
    return tuple(int(round((v % 1.0)*1e6)) % 1000000 for v in f)


# ---------------------------------------------------------------- W0 no twist: same source and bits
import edc.lattice.clusters as LC
import edc.hubbard.emery as em
cases = [('plain t-t\'', s8, dict(bonds=hs.hubbard_bonds(s8, 1.0, -0.25), U=8.0), dict(bonds=hs.hubbard_bonds(s8, 1.0, -0.25), U=8.0)),
         ('ext V, V_ud', s8, hs.hubbard_model(s8, t=1.0, tp=-0.25, U=8.0, V=0.29, Vud=0.09, tc=0.09),
          hs.hubbard_model(s8, t=1.0, tp=-0.25, U=8.0, V=0.29, Vud=0.09, tc=0.09, twist=(0.0, 0.0))),
         ('t_n, t_c', s8, hs.hubbard_model(s8, **MODELS['mixed']), hs.hubbard_model(s8, **MODELS['mixed'], twist=(0, 0)))]
for name, cl, a, b in cases:
    assert a.keys() == b.keys() and 'twist' not in b and 'tc_pair_bonds' not in b, (a.keys(), b.keys())
    ea = hs.HubbardSym(cl, nup=3, ndn=3, k=(0.0, 0.0), irrep='A1', flip=1, **a)
    eb = hs.HubbardSym(cl, nup=3, ndn=3, k=(0.0, 0.0), irrep='A1', flip=1, twist=(0.0, 0.0), **b)
    assert ea.src == eb.src and ea.real and eb.real and eb.twist is None and 'HAM' not in eb.host
    x = np.random.default_rng(1).standard_normal(ea.dim)
    assert np.array_equal(ea.matvec(x, np.empty_like(x)), eb.matvec(x, np.empty_like(x)))
cl2 = LC.LatticeCluster('cuo2', (2, 0), (0, 2))
e1 = hs.HubbardSym(cl2, nup=2, ndn=2, irrep='X0', **em.emery_model(cl2))
assert e1.real and 'HAM' not in e1.host and 'CPLX' not in e1.src
print(f'W0 twist None / (0, 0): same source, same products (bits) for {len(cases)} single-band classes; Emery real, no complex tables')

# ---------------------------------------------------------------- W1 gauge, W3 blocks in the spectrum, Hermiticity
CASES = [(s8, 'mixed', 3, 3), (s8, 'Lange', 4, 3), (s10, 'mixed', 3, 2), (c33, 'Lange', 3, 2)]
keep = {}
for cl, name, nup, ndn in CASES:
    p = MODELS[name]
    bl = blocks(cl, p, nup, ndn, TW)
    ws = union(bl)
    wb = ref_spectrum(cl, p, nup, ndn, TW, 'boundary')
    wu = ref_spectrum(cl, p, nup, ndn, TW, 'uniform')
    sc = scale(wb)
    assert len(ws) == len(wb), (len(ws), len(wb))
    d_b, d_ub = float(np.abs(ws-wb).max()), float(np.abs(wu-wb).max())
    assert d_b < 1e-12*sc and d_ub < 1e-12*sc, (d_b, d_ub)
    worst = 0.0                                                # W3: each block's levels are levels of the full H
    for e, w, _ in bl:
        j = np.clip(np.searchsorted(wu, w), 1, len(wu)-1)
        worst = max(worst, float(np.max(np.minimum(np.abs(wu[j]-w), np.abs(wu[j-1]-w)))))
    assert worst < 1e-12*sc, worst
    ops = sorted({tuple(e.ops) for e, _, _ in bl})
    print(f'W1 {cl.N} sites {name} N_up={nup} N_dn={ndn} twist={TW}: {len(bl)} blocks (complex: {sum(not e.real for e, _, _ in bl)}, '
          f'point operations {ops}) rebuild the boundary-gauge spectrum ({len(wb)} levels): max dev {d_b:.1e} (scale {sc:.1f}); '
          f'uniform vs boundary reference {d_ub:.1e}')
    print(f'W3 {cl.N} sites {name}: every block level lies in the uniform-gauge spectrum, max dev {worst:.1e}')
    keep[(cl.N, name, nup, ndn)] = bl
if DEVICE == 'gpu':
    print(f'GPU vs CPU: {len(GPU_CPU)} complex blocks, max |H_gpu - H_cpu| {max(GPU_CPU):.1e}')

rng = np.random.default_rng(7); hmax = 0.0; nblk = 0; same = 0
for e, _, _ in keep[(8, 'mixed', 3, 3)]:
    if DEVICE != 'cpu':
        break
    n = e.dim
    x = rng.standard_normal(n)+1j*rng.standard_normal(n); y = rng.standard_normal(n)+1j*rng.standard_normal(n)
    hx, hy = e.matvec(x, np.empty_like(x)).copy(), e.matvec(y, np.empty_like(y)).copy()
    dv = abs(np.vdot(y, hx)-np.conj(np.vdot(x, hy)))/(np.linalg.norm(x)*np.linalg.norm(y))
    hmax = max(hmax, dv); nblk += 1
    fly = e._mv_fly(x, np.empty_like(x)).copy()
    if e._st is not None:
        assert np.array_equal(fly, hx); same += 1
assert hmax < 1e-13, hmax
print(f'W3 Hermiticity: {nblk} complex blocks, max |<y|Hx> - <Hy|x>*| / |x||y| {hmax:.1e}; stored = on the fly (bits) in {same} stored blocks')
e, w, _ = keep[(8, 'mixed', 3, 3)][0]
psi = np.ascontiguousarray(np.linalg.eigh(dense(e))[1][:, 0])
te = hs.term_expectations(e, psi if e.xp is np else e.xp.asarray(psi))
assert abs(te['sum']-w[0]) < 1e-11 and abs(te['H']-w[0]) < 1e-11, (te, w[0])
print(f'W3 term_expectations of a complex block (k={tuple(round(v/math.pi, 3) for v in e.k)}pi flip {e.flip:+d}): terms add up to the '
      f'lowest level {w[0]:+.12f} (dev {abs(te["sum"]-w[0]):.1e}); T_c {te["T_c"]:+.10f}, T_t {te["T_t"]:+.10f}')

# ---------------------------------------------------------------- W2 periodicity
cl, p, nup, ndn = s8, MODELS['mixed'], 3, 3
base = keep[(8, 'mixed', 3, 3)]
byK = {}
for e, w, _ in base:
    byK.setdefault((kkey(cl, e.K_phys), e.irrep if e.ops != ['E'] else '-', e.flip), []).append(w)
for sh in ((2*math.pi, 0.0), (0.0, 2*math.pi), (-2*math.pi, 2*math.pi)):
    tw2 = (TW[0]+sh[0], TW[1]+sh[1])
    bl2 = blocks(cl, p, nup, ndn, tw2, check_cpu=False)
    du = float(np.abs(union(bl2)-union(base)).max())
    db = 0.0; nm = 0
    for e, w, _ in bl2:
        assert e.ops == ['E'], e.ops
        key = (kkey(cl, e.K_phys), '-', e.flip)
        assert key in byK and len(byK[key]) == 1, (e.k, e.K_phys, key)
        db = max(db, float(np.abs(byK[key][0]-w).max())); nm += 1
    assert du < 1e-12*scale(union(base)) and db < 1e-12*scale(union(base)), (du, db)
    print(f'W2 theta + {tuple(round(v/math.pi, 3) for v in sh)} pi: spectrum dev {du:.1e}; {nm} blocks matched by K_phys = k - N A, '
          f'max dev {db:.1e}')

# ---------------------------------------------------------------- W4 U = 0
import itertools
for cl, nup, ndn in ((s8, 3, 3), (s10, 3, 2)):
    p0 = dict(t=1.0, tp=-0.25, tpp=0.15, U=0.0)
    A = hs.twist_vector(cl, TW)
    eps = lambda q: (-2*p0['t']*(math.cos(q[0])+math.cos(q[1]))-4*p0['tp']*math.cos(q[0])*math.cos(q[1])
                     -2*p0['tpp']*(math.cos(2*q[0])+math.cos(2*q[1])))
    ps = [np.array(k, float) for k in cl.momenta()]
    def combos(n):
        return [(sum(eps(ps[i]-A) for i in c), sum((ps[i]-A for i in c), np.zeros(2))) for c in itertools.combinations(range(cl.N), n)]
    want = {}
    for (eu, ku), (ed, kd) in itertools.product(combos(nup), combos(ndn)):
        want.setdefault(kkey(cl, ku+kd), []).append(eu+ed)
    dmax = 0.0; nb = 0; total = 0
    for k in cl.momenta():
        e = engine(cl, p0, nup, ndn, TW, k=k, irrep='A1', flip=0, point_ops=['E'])
        w = np.linalg.eigvalsh(dense(e))
        ref = np.sort(want[kkey(cl, e.K_phys)])
        assert len(ref) == len(w), (k, e.K_phys, len(ref), len(w))
        dmax = max(dmax, float(np.abs(ref-w).max())); nb += 1; total += len(w)
    assert total == sum(len(v) for v in want.values()) and dmax < 1e-12*max(1.0, max(abs(x) for v in want.values() for x in v)), dmax
    print(f'W4 U=0 {cl.N} sites N_up={nup} N_dn={ndn} twist={TW}: {nb} blocks (k, translations) hold exactly the levels sum eps(p - A) '
          f'with sum (p - A) = K_phys; max dev {dmax:.1e}')

# ---------------------------------------------------------------- W5 Kohn
XO = list(ko.XOPS)
for name, nup in (('Lange', 3), ('mixed', 3)):
    p = MODELS[name]                                    # t'', t''_n included (four images per pair on sqrt8)
    best = None
    for k in s8.momenta():
        if any(abs(math.sin(kk)) > 1e-9 for kk in k):
            continue
        seen = set()
        for ir in ('A1', 'A2', 'Bx', 'By'):
            ops = ko._sector_ops(s8, k, ir); sig = tuple((o, el.IRREPS[ir][o]) for o in ops)
            if sig in seen:
                continue
            seen.add(sig)
            for fl in (1, -1):
                e = hs.HubbardSym(s8, nup=nup, ndn=nup, k=k, irrep=ir, flip=fl, point_ops=XO, **hs.hubbard_model(s8, **p))
                if e.dim:
                    w = np.linalg.eigvalsh(dense(e))
                    if best is None or w[0] < best[0]:
                        best = (w[0], k, ir, fl, w[1]-w[0] if len(w) > 1 else 1.0)
    E0, k, ir, fl, gap = best
    kn = ko.Kohn(s8, nup, nup, k=k, irrep=ir, flip=fl, **p)
    r = kn.drude()
    assert abs(r['E0']-E0) < 1e-11*max(1.0, abs(E0)) and r['below'] > 1e-6 and gap > 1e-6, (r['E0'], E0, r['below'], gap)
    def E(h):
        tw = tuple(float(v) for v in s8.M.T.astype(float) @ np.array([h, 0.0]))
        e = engine(s8, p, nup, nup, tw if h else None, device='cpu', k=k, irrep=ir, flip=fl, point_ops=['E', 'My'])
        assert set(e.ops) <= {'E', 'My'} and (h == 0 or not e.real)
        return float(np.linalg.eigvalsh(dense(e))[0])
    e0 = E(0.0); hs_ = (0.04, 0.02, 0.01, 0.005)
    R = {h: 2*(E(h)-e0)/h**2 for h in hs_}
    sym = abs(E(0.01)-E(-0.01))
    def rich(hh):
        R1 = [(4*R[hh[i+1]]-R[hh[i]])/3 for i in range(2)]
        return (16*R1[1]-R1[0])/15
    fd = rich(hs_[1:])
    sc = max(1.0, abs(r['D0']))
    assert abs(e0-E0) < 1e-11*max(1.0, abs(E0)) and sym < 1e-12 and abs(fd-r['D0']) < 1e-7*sc, (e0, E0, sym, fd, r['D0'])
    print(f'W5 sqrt8 {name} N={2*nup}: ground sector k={tuple(round(v/math.pi, 3) for v in k)}pi {ir} flip {fl:+d} (gap {gap:.4f}, '
          f'current sector {r["below"]:+.4f} above E0); Kohn D0 {r["D0"]:+.12f}, twisted engine d^2E0/dA_x^2 (Richardson on '
          f'{hs_[1:]}) {fd:+.12f}, dev {abs(fd-r["D0"]):.1e}; E(h) - E(-h) {sym:.1e}')


# ---------------------------------------------------------------- W6 particle-hole
def ph(p):
    q = dict(p); tn, tnp, tnpp = p.get('tn', 0.0), p.get('tnp', 0.0), p.get('tnpp', 0.0)
    q.update(t=p['t']+2*tn, tn=-tn, tp=-p.get('tp', 0.0)-2*tnp, tnp=tnp, tpp=-p.get('tpp', 0.0)-2*tnpp, tnpp=tnpp)
    return q


for name in ('mixed', 'Lange'):
    p = MODELS[name]
    a = keep[(8, name, 3, 3)] if (8, name, 3, 3) in keep else blocks(s8, p, 3, 3, TW, check_cpu=False)
    b = blocks(s8, ph(p), 5, 5, (-TW[0], -TW[1]), check_cpu=False)
    wa, wb = union(a), union(b)
    d = wa-wb
    spread = float(d.max()-d.min())
    assert len(wa) == len(wb) and spread < 1e-11*scale(wa), spread
    print(f'W6 PH {name}: spectrum(H, N=6, A) - spectrum(H\', N=10, -A) = {float(np.mean(d)):+.10f} (constant to {spread:.1e})')

# ---------------------------------------------------------------- W7 SU(2)
for name, su2 in (('Lange', True), ('mixed', False)):
    p = MODELS[name]
    half = {(tuple(e.k), e.irrep, tuple(e.ops)): w for e, w, _ in blocks(s8, p, 4, 3, TW, check_cpu=False)}
    found, tot, worst = 0, 0, 0.0
    for e, w, _ in blocks(s8, p, 5, 2, TW, check_cpu=False):
        w2 = half[(tuple(e.k), e.irrep, tuple(e.ops))]
        dv = np.array([float(np.min(np.abs(w2-x))) for x in w])
        worst = max(worst, float(dv.max())); found += int(np.sum(dv < 1e-11*scale(w2))); tot += len(w)
    if su2:
        assert found == tot, (found, tot, worst)
        print(f'W7 SU(2) {name} twist={TW}: all {tot} levels of S_z=3/2 are levels of S_z=1/2 in the same block (max dev {worst:.1e})')
    else:
        assert found < tot, (found, tot)
        print(f'W7 t_c != V_ud ({name}): {tot-found} of {tot} S_z=3/2 levels have no S_z=1/2 partner (SU(2) broken, as it must be)')

# ---------------------------------------------------------------- W8 errors, retune
kw = hs.hubbard_model(s8, **MODELS['mixed'], twist=TW)
tw_ = kw.pop('twist')
try:
    hs.HubbardSym(s8, nup=3, ndn=3, k=(0.0, 0.0), irrep='A1', flip=1, **kw); raise AssertionError('twisted bonds accepted without twist')
except ValueError as err:
    assert 'not invariant' in str(err)
e = hs.HubbardSym(s8, nup=3, ndn=3, k=(0.0, 0.0), irrep='A1', flip=1, point_ops=['E'], stored=False, **kw)    # translations only: fine
assert not e.real
kw2 = hs.hubbard_model(s8, **MODELS['mixed'], twist=(TW[0]+0.1, TW[1]))
new = e.retune(bonds=kw2['bonds'], tn_bonds=kw2['tn_bonds'], tc_pair_bonds=kw2['tc_pair_bonds'])
f = hs.HubbardSym(s8, nup=3, ndn=3, k=(0.0, 0.0), irrep='A1', flip=1, point_ops=['E'], stored=False, **{k_: v for k_, v in kw2.items() if k_ != 'twist'})
x = np.random.default_rng(3).standard_normal(e.dim)+0j
assert not new and np.abs(e.matvec(x, np.empty_like(x))-f.matvec(x, np.empty_like(x))).max() < 1e-14
try:
    e.retune(bonds=hs.hubbard_model(s8, **MODELS['mixed'])['bonds'], tn_bonds=hs.hubbard_model(s8, **MODELS['mixed'])['tn_bonds'],
             tc_pair_bonds=None); raise AssertionError('complex -> real retune accepted')
except ValueError:
    pass
st = engine(s8, MODELS['mixed'], 3, 3, TW, device='cpu', k=(0.0, 0.0), irrep='A1', flip=1, stored=True)
print(f'W8 twisted bonds without twist raise (point group), translations only accepted; retune to another twist = new engine '
      f'(no recompile); complex -> real refused; stored complex block: {st.nnz} entries, {st.stored_bytes} bytes '
      f'({st.stored_bytes/max(st.nnz, 1):.1f} B per entry, dim {st.dim})')
print(f'test_hubbard_twist ({DEVICE}): all checks passed in {time.perf_counter()-T0:.0f} s')
