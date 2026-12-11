#!/usr/bin/env python3
"""Three-band Emery model of the CuO2 plane (hole representation) for edc.hubbard.sym, on a LatticeCluster('cuo2', A1, A2).

    H = sum_<ab>,s h_ab c+_a,s c_b,s + h.c.  +  Ud sum_Cu n_up n_dn  +  Up sum_O n_up n_dn  +  Delta_pd sum_O,s n
        + Vpd sum_<Cu O> n_Cu n_O

Orbital phases (Cu d_x2-y2, O_x p_x, O_y p_y; the physical gauge): around Cu(x, y) the matrix elements h_ab of c+_a c_b are
    Cu-O_x(x, y): -tpd,  Cu-O_x(x-1, y): +tpd,  Cu-O_y(x, y): +tpd,  Cu-O_y(x, y-1): -tpd,
    O_x(x, y)-O_y(x, y): +tpp,  O_x(x-1, y)-O_y(x, y): -tpp,  O_x(x-1, y)-O_y(x, y-1): +tpp,  O_x(x, y)-O_y(x, y-1): -tpp,
    O_x(x-1, y)-O_x(x, y): -tpp2,  O_y(x, y-1)-O_y(x, y): -tpp2  (across the Cu).
These signs are not invariant under the point group of the plain site permutations used by HubbardSym.  On a bipartite
cluster (A1 and A2 with even x + y) the gauge c+_phys(t) = s(t) c+(t),
    s(Cu, x, y) = s(O_x, x, y) = (-1)^(x+y),  s(O_y, x, y) = -(-1)^(x+y),
makes every pd matrix element -tpd, every pp one -tpp and every across-Cu pp one +tpp2 (the 'uniform' gauge: pd and pp
negative, across-Cu positive).  Lange et al. (arXiv:2609.38150v1, after Eq. (1)) call all hoppings negative; for tpp2 this
cannot hold literally: the loop O_x(x-1, y) -> Cu(x, y) -> O_x(x, y) has the gauge-invariant product (-tpp2)(-tpd)(+tpd) =
+tpp2 tpd^2 here, against -tpp2 tpd^2 for 'all negative'.  The sign here is the one of their Table I: at (pi, 0) the d
orbital mixes with p_x only, tpp2 moves the p_x level by +2 tpp2, and E(pi, 0) - E(pi/2, pi/2) of the lowest hole band
(single-band 4t') grows with tpp2, as t'/t does with t'_pp in Table I (also Slater-Koster: p_x-p_x sigma in the hole
picture is -V_pp_sigma < 0).  So tpp2 > 0 here is their t'_pp = +0.15 (tests/test_emery.py T5).  In HubbardSym's convention H = -sum t_ab (c+_a c_b + h.c.) these are the bond
values t_ab = +tpd, +tpp, -tpp2 returned by emery_bonds().

Quantum numbers: G U_phys(T_(dx,dy) R) G^-1 = (-1)^(N (dx + dy + swap(R))) U(T R), swap(R) = 1 when R exchanges the x and y
axes (C4, C4^3, the diagonal mirrors).  So a block (k, chi) of the engine (uniform gauge) holds the physical states with
k_phys = k + (N mod 2)(pi, pi) and chi_phys(R) = (-1)^(N swap(R)) chi(R) (map_emery_qnum); for even N nothing changes.

Non-bipartite clusters (e.g. 3x3) carry a pi flux through the torus that no real gauge removes; the uniform-gauge model
there needs the (pi, pi) twist.  Its physical momentum mapping requires separate verification."""
import cmath, math
import numpy as np


def _cells(cl):
    assert cl.kind == 'cuo2', 'a LatticeCluster of kind cuo2'
    for c in range(cl.Nc):
        x, y = cl.cell_of[c]
        yield x, y


def gauge_signs(cl):
    """s(t) of the uniform gauge on a bipartite cluster (array of +-1 over the sites)."""
    if not cl.is_bipartite():
        raise ValueError('uniform gauge: the cluster is not bipartite (A1, A2 need even x + y)')
    s = np.empty(cl.N, np.int64)
    for t in range(cl.N):
        orb, x, y = cl.where(t)
        p = 1 if (x+y) % 2 == 0 else -1
        s[t] = p if orb in (0, 1) else -p
    return s


def physical_hoppings(cl, tpd=1.0, tpp=0.5, tpp2=0.0, _displacements=False):
    """Matrix elements of the physical gauge, one entry (a, b, h_ab, kind) per bond and Cu (h_ab for c+_a c_b, plus h.c.);
    kind in 'pd', 'pp', 'pp2'.  Repeated pairs (small clusters: two paths between the same sites) appear repeatedly."""
    out = []
    for x, y in _cells(cl):
        cu = cl.site(0, x, y); oxp, oxm = cl.site(1, x, y), cl.site(1, x-1, y); oyp, oym = cl.site(2, x, y), cl.site(2, x, y-1)
        out += [(cu, oxp, -tpd, 'pd', (-.5, 0)), (cu, oxm, +tpd, 'pd', (.5, 0)),
                (cu, oyp, +tpd, 'pd', (0, -.5)), (cu, oym, -tpd, 'pd', (0, .5))]
        out += [(oxp, oyp, +tpp, 'pp', (.5, -.5)), (oxm, oyp, -tpp, 'pp', (-.5, -.5)),
                (oxm, oym, +tpp, 'pp', (-.5, .5)), (oxp, oym, -tpp, 'pp', (.5, .5))]
        out += [(oxm, oxp, -tpp2, 'pp2', (-1, 0)), (oym, oyp, -tpp2, 'pp2', (0, -1))]
    return out if _displacements else [row[:4] for row in out]


def emery_bonds(cl, tpd=1.0, tpp=0.5, tpp2=0.0, gauge='uniform', twist=(0.0, 0.0), split=False):
    """Hopping bonds for edc.hubbard.sym.HubbardSym: {(a, b): t_ab}, a < b, with H = -sum t_ab (c+_a c_b + h.c.).
    gauge 'uniform' (bipartite clusters; t_ab = +tpd, +tpp, -tpp2) or 'physical' (the orbital-phase signs; not symmetric
    under the plain permutations, for references only).  Bonds that occur more than once on a small cluster are added.
    twist (theta1, theta2) along A1, A2: Peierls phases exp(i A.(r_a - r_b)) on c+_a c_b with A = M^-T theta, then the values
    are complex (t_ab belongs to c+_a c_b with a < b).  A non-bipartite
    cluster in the uniform gauge needs twist = (pi, pi) and raises otherwise.
    split: {'T_pd': {...}, 'T_pp': {...}, 'T_pp2': {...}} (the named terms of term_expectations) instead of one dict."""
    th = np.array(twist, float)
    if gauge == 'uniform':
        if cl.is_bipartite():
            s = gauge_signs(cl)
        else:
            if not np.allclose(np.mod(th, 2*math.pi), [math.pi, math.pi]):
                raise ValueError('uniform gauge on a non-bipartite cluster: pi flux through the torus; needs twist=(pi, pi)')
            s = None
    elif gauge != 'physical':
        raise ValueError(f'gauge: uniform or physical, not {gauge}')
    A = np.linalg.inv(cl.cart @ cl.M.astype(float)).T @ th   # A . (Cartesian A_i) = theta_i
    terms = {'T_pd': {}, 'T_pp': {}, 'T_pp2': {}}
    uni = {'pd': -tpd, 'pp': -tpp, 'pp2': +tpp2}
    for a, b, h, kind, displacement in physical_hoppings(cl, tpd, tpp, tpp2, _displacements=True):
        if gauge == 'uniform':
            if s is not None:
                assert abs(s[a]*s[b]*h-uni[kind]) < 1e-15*max(1.0, abs(h))   # the gauge theorem, bond by bond
            h = uni[kind]
        if np.any(th):
            d = cl.cart @ np.asarray(displacement)
            h = h*cmath.exp(1j*float(A @ d))
        t = -h                                             # H = -t (c+_a c_b + h.c.)
        if a > b:
            a, b, t = b, a, (t.conjugate() if isinstance(t, complex) else t)
        key = 'T_'+kind
        terms[key][(a, b)] = terms[key].get((a, b), 0.0)+t
    # bonds of value exactly 0 (e.g. tpp2 = 0) are left out: no zero hops in the product (switching them on later
    # through HubbardSym.retune changes the structure and recompiles)
    terms = {k: {pr: (v if isinstance(v, complex) and abs(v.imag) > 1e-15 else float(np.real(v))) for pr, v in d.items() if v != 0}
             for k, d in terms.items()}
    if split:
        return terms
    out = {}
    for d in terms.values():
        for pr, v in d.items():
            out[pr] = out.get(pr, 0.0)+v
    return out


def _min_image(cl, d):
    best = None
    for u in range(-2, 3):
        for v in range(-2, 3):
            e = d+cl.cart @ (cl.M @ np.array([u, v]))
            if best is None or np.hypot(*e) < np.hypot(*best)-1e-12:
                best = e
    return best


def emery_vpd_pairs(cl, Vpd=1.0):
    """{(a, b): Vpd} over the Cu-O nearest-neighbour pairs, a < b (V_pairs of HubbardSym: Vpd n_Cu n_O, n = n_up + n_dn)."""
    out = {}
    for x, y in _cells(cl):
        cu = cl.site(0, x, y)
        for o in (cl.site(1, x, y), cl.site(1, x-1, y), cl.site(2, x, y), cl.site(2, x, y-1)):
            pr = (min(cu, o), max(cu, o)); out[pr] = out.get(pr, 0.0)+Vpd
    return out


def emery_model(cl, tpd=1.0, tpp=0.5, tpp2=0.0, Ud=8.0, Up=3.0, Delta_pd=3.0, Vpd=0.0, twist=(0.0, 0.0)):
    """Keyword arguments of HubbardSym for the Emery model in the uniform gauge, with named terms
    (T_pd, T_pp, T_pp2, U_d, U_p, Delta_pd, V_pd) for term_expectations:
        e = HubbardSym(cl, nup=.., ndn=.., k=.., irrep=.., flip=.., **emery_model(cl, ...)).
    Nonzero twist is forwarded to the engine. When passing these keywords to retune, omit the twist key."""
    Nc = cl.Nc
    cu, ox = list(range(Nc)), list(range(Nc, 3*Nc))
    m = dict(bonds=emery_bonds(cl, tpd, tpp, tpp2, 'uniform', twist, split=True), U=0.0,
             U_site={'U_d': (cu, Ud), 'U_p': (ox, Up)}, eps_site={'Delta_pd': (ox, Delta_pd)})
    if Vpd:
        m['V_pairs'] = {'V_pd': emery_vpd_pairs(cl, Vpd)}
    if twist is not None and any(float(x) != 0.0 for x in twist):
        m['twist'] = tuple(float(x) for x in twist)
    return m


def _swap(R):
    return int(R[0, 0]) == 0


def map_emery_qnum(cl, k, irrep, N, allowed=None):
    """Physical labels of an engine block in the uniform gauge: (k_phys, irrep_phys) for N holes (N_up + N_dn).
    k_phys = k + (N mod 2)(pi, pi); chi_phys(R) = (-1)^(N swap(R)) chi(R) on the little group (restricted to `allowed`,
    as in the block); irrep_phys is the name of that character in cl.irrep_table(k_phys, allowed)."""
    tab = cl.irrep_table(k, allowed)[irrep]
    if N % 2 == 0:
        return tuple(float(v) for v in k), irrep
    kp = tuple(float((v+math.pi) % (2*math.pi)) for v in k)
    want = {o: c*(-1 if _swap(cl.ops[o]) else 1) for o, c in tab.items()}
    for name, chi in cl.irrep_table(kp, allowed).items():
        if set(chi) == set(want) and all(abs(chi[o]-want[o]) < 1e-9 for o in want):
            return kp, name
    raise ValueError('no physical irrep with these characters')
