#!/usr/bin/env python3
"""Single-band Hubbard model with correlated hopping t_n, t'_n (any bond list), V, V_updn and the pair / spin-flip
hopping t_c in edc.hubbard.sym, against edc.hubbard.kron and against operator-by-operator references written here.

T1  particle-hole duality on the sqrt8 torus: c_i,s -> (-1)^(x+y) c+_i,s maps
      (t, t_n) -> (t + 2 t_n, -t_n) (nearest neighbours), (t', t'_n) -> (-t' - 2 t'_n, +t'_n) (diagonals),
    V_updn, t_c, U, V unchanged, and spec H(N) = spec H'(2L - N) + w (N - L), w = U + z V_updn + 2 z V (z = 4 bonds per
    site, counted with multiplicity); the whole spectrum (every block, multiplicities) to 1e-12.
T2  t_c = V_updn: [H, S^2] = 0 and [H, F] = 0 (spin flip) on the kron basis; S_z = 1 levels inside the S_z = 0 spectrum;
    V_updn without t_c (allow_su2_breaking=True): [H, S^2] != 0; HubbardSym and the CLI refuse it by default.
T3  kron (correlated and pair hopping built operator by operator) against the symmetry blocks, every block, to 1e-12.
T4  term_expectations of a non-degenerate ground state (T_t, T_t', T_tn, T_tn', U, V, V_ud, T_c) against kron references,
    their sum against <H>; without t_c the generated source is the plain one."""
import math
import numpy as np
import edc.lattice.square as el
import edc.hubbard.sym as hs
import edc.hubbard.kron as hk
import edc.cli as cli

TOL = 1e-12
P = dict(t=1.0, tp=-0.25, tn=0.54, tnp=0.05, U=8.0, V=0.29, Vud=0.09, tc=0.09)
cs = el.Cluster((2, 2), (-2, 2)); L = cs.N
assert L == 8


def dense(e):
    Hm = np.zeros((e.dim, e.dim), complex if not e.real else float)
    x = np.zeros(e.dim, Hm.dtype); y = np.empty(e.dim, Hm.dtype)
    for c in range(e.dim):
        x[:] = 0; x[c] = 1; e.matvec(x, y); Hm[:, c] = y
    assert np.max(np.abs(Hm-Hm.conj().T)) < 1e-13
    return Hm


def blocks_spectrum(nup, ndn, kw):
    allev = []
    for k, ir, fl, pops, mult in hs.sectors(cs, nup, ndn):
        e = hs.HubbardSym(cs, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, stored=False, **kw)
        if e.dim:
            allev += [np.linalg.eigvalsh(dense(e))]*mult
    return np.sort(np.concatenate(allev))


def kron_model(kw):
    """edc.hubbard.kron model from the named terms of hubbard_model (only=name: that term alone)."""
    m = hk.HubbardModel(L)
    for d in kw['bonds'].values():
        for (a, b), t in d.items():
            m.hop(a, b, t)
    if not m.hops:
        m.hop(0, 1, 0.0)                                   # kron's hopping table needs one bond (value 0 adds nothing)
    m.U = kw.get('U', 0.0)
    for d in kw.get('tn_bonds', {}).values():
        for (a, b), v in d.items():
            m.corr_hop(a, b, v)
    for d in kw.get('V_pairs', {}).values():
        for (a, b), v in d.items():
            m.density(a, b, v)
    for d in kw.get('Vud_pairs', {}).values():
        for (a, b), v in d.items():
            m.density_ud(a, b, v)
    for d in kw.get('tc_bonds', {}).values():
        for (a, b), v in d.items():
            m.pair_hop(a, b, v)
    return m


def kron_dense(m, nup, ndn):
    e = hk.HubbardEngine(m, nup, ndn)
    Hm = np.zeros((e.dim, e.dim)); x = np.zeros(e.dim); y = np.empty(e.dim)
    for c in range(e.dim):
        x[:] = 0; x[c] = 1; e.matvec(x, y); Hm[:, c] = y
    return Hm, e


def one_term(kw, name):
    """hubbard_model keywords with only the named term (the others zero or absent)."""
    out = dict(bonds={n: (d if n == name else {}) for n, d in kw['bonds'].items()}, U=kw['U'] if name == 'U' else 0.0)
    for key in ('tn_bonds', 'V_pairs', 'Vud_pairs', 'tc_bonds'):
        if key in kw:
            out[key] = {n: d for n, d in kw[key].items() if n == name}
    return out


# ---------------------------------------------------------------- T1 particle-hole duality
def ph_params(p):
    return dict(p, t=p['t']+2*p['tn'], tn=-p['tn'], tp=-p['tp']-2*p['tnp'], tnp=p['tnp'])


z = 4                                                       # bonds per site on the sqrt8 torus (with multiplicity)
nnv = hs.vector_bonds(cs, ((1, 0), (0, 1)))
assert all(sum(v for pr, v in nnv.items() if s in pr) == z for s in range(L))
w = P['U']+z*P['Vud']+2*z*P['V']
for nup, ndn in ((3, 3), (3, 2)):
    N = nup+ndn
    e1 = blocks_spectrum(nup, ndn, hs.hubbard_model(cs, **P))
    e2 = blocks_spectrum(L-nup, L-ndn, hs.hubbard_model(cs, **ph_params(P)))
    C = w*(N-L)
    d1 = float(np.max(np.abs(e1-(e2+C))))
    assert len(e1) == len(e2) and d1 < TOL*max(1.0, float(np.max(np.abs(e1)))), d1
    print(f'T1 PH ({nup},{ndn}) -> ({L-nup},{L-ndn}): (t, t_n) = ({P["t"]}, {P["tn"]}) -> ({P["t"]+2*P["tn"]:.2f}, {-P["tn"]}), '
          f"(t', t'_n) = ({P['tp']}, {P['tnp']}) -> ({-P['tp']-2*P['tnp']:.2f}, {P['tnp']}), V_updn = t_c = {P['Vud']}, V = {P['V']} "
          f'unchanged; constant w (N - L) = {C:+.4f} (w = U + z V_updn + 2 z V = {w:.4f}); {len(e1)} levels, max dev {d1:.1e}')
# the constant is not a fit: without the shift the spectra differ by exactly C
assert abs(float(np.mean(e1-e2))-C) < 1e-10

# ---------------------------------------------------------------- T2 SU(2) and spin flip with t_c = V_updn
def strings(n):
    return hk.basis(L, n)


def below(s, a):
    return int(np.bitwise_count(s & ((1 << a)-1))) & 1      # a Python int: (-1)**k of a uint8 overflows


def splus(nup, ndn):
    """S+ = sum_i c+_i,up c_i,dn from (nup, ndn) to (nup+1, ndn-1) on the kron basis (index iu * D + id)."""
    su, sd = strings(nup), strings(ndn); tu, td = strings(nup+1), strings(ndn-1)
    M = np.zeros((len(tu)*len(td), len(su)*len(sd)))
    for iu, u in enumerate(su):
        for id_, d in enumerate(sd):
            for i in range(L):
                if (d >> i) & 1 and not (u >> i) & 1:
                    # c_i,dn passes the nup up creators, then its own string; c+_i,up acts on the up string
                    sg = (-1)**(nup + below(d, i) + below(u, i))
                    r = np.searchsorted(tu, u | (1 << i))*len(td) + np.searchsorted(td, d ^ (1 << i))
                    M[r, iu*len(sd)+id_] += sg
    return M


def s2(nup, ndn):
    sz = (nup-ndn)/2
    Sp = splus(nup, ndn) if ndn > 0 and nup < L else np.zeros((0, len(strings(nup))*len(strings(ndn))))
    return Sp.T @ Sp + (sz*sz+sz)*np.eye(len(strings(nup))*len(strings(ndn)))


def flip_matrix(n):
    s = strings(n); D = len(s); F = np.zeros((D*D, D*D))
    for iu in range(D):
        for id_ in range(D):
            F[id_*D+iu, iu*D+id_] = (-1)**(n*n)
    return F


nup = ndn = 3
S2 = s2(nup, ndn); F = flip_matrix(3)
H, _ = kron_dense(kron_model(hs.hubbard_model(cs, **P)), nup, ndn)
c_s2 = float(np.max(np.abs(H @ S2 - S2 @ H))); c_f = float(np.max(np.abs(H @ F - F @ H)))
assert c_s2 < 1e-12 and c_f < 1e-12, (c_s2, c_f)
Hb, _ = kron_dense(kron_model(hs.hubbard_model(cs, **dict(P, tc=0.0), allow_su2_breaking=True)), nup, ndn)
c_b = float(np.max(np.abs(Hb @ S2 - S2 @ Hb))); c_bf = float(np.max(np.abs(Hb @ F - F @ Hb)))
assert c_b > 1e-3 and c_bf < 1e-12, (c_b, c_bf)
# multiplets: every S_z = 1 level is an S_z = 0 level (sym blocks)
e0, e1 = blocks_spectrum(3, 3, hs.hubbard_model(cs, **P)), blocks_spectrum(4, 2, hs.hubbard_model(cs, **P))
dm = float(max(np.min(np.abs(e0-v)) for v in e1))
assert dm < 1e-11, dm
eb0 = blocks_spectrum(3, 3, hs.hubbard_model(cs, **dict(P, tc=0.0), allow_su2_breaking=True))
eb1 = blocks_spectrum(4, 2, hs.hubbard_model(cs, **dict(P, tc=0.0), allow_su2_breaking=True))
dmb = float(max(np.min(np.abs(eb0-v)) for v in eb1))
assert dmb > 1e-6, dmb
# S^2 of the kron ground state
w0, V0 = np.linalg.eigh(H); g = V0[:, 0]; s2g = float(g @ S2 @ g)
print(f'T2 t_c = V_updn = {P["Vud"]}: max |[H, S^2]| {c_s2:.1e}, max |[H, F]| {c_f:.1e}; S_z = 1 levels found among S_z = 0 levels, '
      f'max dev {dm:.1e}; ground state (3,3) E {w0[0]:.12f}, <S^2> {s2g:.12f}')
print(f'T2 V_updn alone (allow_su2_breaking): max |[H, S^2]| {c_b:.3f} (not 0), [H, F] {c_bf:.1e}; S_z = 1 levels missing from '
      f'S_z = 0 by up to {dmb:.2e}')
try:
    hs.HubbardSym(cs, nup=3, ndn=3, **hs.hubbard_model(cs, **dict(P, tc=0.0))); raise AssertionError('V_updn alone accepted')
except ValueError as err:
    assert 'allow_su2_breaking' in str(err)
try:
    hs.HubbardSym(cs, nup=3, ndn=3, **hs.hubbard_model(cs, **dict(P, tc=0.1))); raise AssertionError('t_c != V_updn accepted')
except ValueError:
    pass
try:
    cli.parse('lattice square a1=2,2 a2=-2,2\nmodel hubbard t=1 U=8 Vud=0.09\nsector Nup=3 Ndn=3 k=0,0 irrep=A1\nsolve device=cpu\n')
    raise AssertionError('CLI accepted Vud without tc')
except cli.SpecError as err:
    assert 'line 2' in str(err) and 'SU(2)' in str(err), str(err)
cli.parse('lattice square a1=2,2 a2=-2,2\nmodel hubbard t=1 U=8 tn=0.54 tnp=0.05 V=0.29 Vud=0.09 tc=0.09\nsector Nup=3 Ndn=3 k=0,0 irrep=A1\nsolve device=cpu\n')
print('T2 V_updn without a matching t_c: HubbardSym raises ValueError (allow_su2_breaking named), the CLI a SpecError')

# ---------------------------------------------------------------- T3 kron against the symmetry blocks
for par, nm in ((P, 'all terms, t_c = V_updn'), (dict(P, tc=0.2), 't_c != V_updn (allowed)'), (dict(P, tp=0.0, V=0.0, Vud=0.0, tc=0.0), 't, t_n, U only')):
    br = not (par['Vud'] == par['tc'])
    kw = hs.hubbard_model(cs, **par, allow_su2_breaking=br)
    for nup, ndn in ((3, 3), (4, 3), (2, 1)):
        Hk, _ = kron_dense(kron_model(kw), nup, ndn)
        dk = float(np.max(np.abs(np.linalg.eigvalsh(Hk)-blocks_spectrum(nup, ndn, kw))))
        assert dk < TOL*max(1.0, float(np.max(np.abs(Hk)))) and float(np.max(np.abs(Hk-Hk.T))) < 1e-13, (nm, nup, ndn, dk)
        print(f'T3 {nm} ({nup},{ndn}): kron spectrum = sym blocks, max dev {dk:.1e}')

# ---------------------------------------------------------------- T4 term expectations
kw = hs.hubbard_model(cs, **P)
nup, ndn = 4, 4
best = None
for k, ir, fl, pops, mult in hs.sectors(cs, nup, ndn):
    e = hs.HubbardSym(cs, nup=nup, ndn=ndn, k=k, irrep=ir, flip=fl, point_ops=pops, **kw)
    if e.dim:
        wv, Vv = np.linalg.eigh(dense(e))
        if best is None or wv[0] < best[0]:
            best = (wv[0], Vv[:, 0].copy(), e, mult, wv[1]-wv[0] if len(wv) > 1 else 1.0, (k, ir, fl))
E0, psi, eg, mult, gap, lab = best
Hk, ke = kron_dense(kron_model(kw), nup, ndn)
wk, Vk = np.linalg.eigh(Hk)
assert mult == 1 and wk[1]-wk[0] > 1e-6 and abs(wk[0]-E0) < TOL*max(1.0, abs(E0)), (mult, wk[:2], E0)
phi = Vk[:, 0]
te = eg.term_expectations(psi)
assert set(te) == set(eg.terms()) | {'sum', 'H'} and set(eg.terms()) == {'T_t', "T_t'", 'T_tn', "T_tn'", 'U', 'V', 'V_ud', 'T_c'}, eg.terms()
ref = {}
for nm in eg.terms():
    Ht, _ = kron_dense(kron_model(one_term(kw, nm)), nup, ndn)
    ref[nm] = float(phi @ Ht @ phi)
dte = max(abs(te[nm]-ref[nm]) for nm in ref)
assert dte < 1e-11 and abs(te['sum']-te['H']) < TOL*max(1.0, abs(E0)) and abs(te['H']-E0) < TOL*max(1.0, abs(E0)), (te, ref)
print(f'T4 term expectations, (4,4) ground state at {lab[0]} {lab[1]} flip {lab[2]:+d}, E {E0:.12f}: '
      + ', '.join(f'{nm} {te[nm]:+.10f}' for nm in eg.terms()) + f'; max dev from kron {dte:.1e}; sum - <H> {te["sum"]-te["H"]:.1e}')
# no t_c, no t_n: the generated product is the plain one
e_plain = hs.HubbardSym(cs, hs.hubbard_bonds(cs, 1.0), 4.0, 3, 3, stored=False)
e_zero = hs.HubbardSym(cs, hs.hubbard_bonds(cs, 1.0), 4.0, 3, 3, stored=False, tc_bonds={}, tn_bonds={})
assert e_plain.src == e_zero.src and 'FLC' not in e_plain.src and 'FLC' in eg.src
print('T4 without t_c and t_n the generated source is the plain one (FLC tables only with t_c)')
print('test_hubbard_tn: all checks passed')
