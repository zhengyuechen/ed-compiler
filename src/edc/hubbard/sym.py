#!/usr/bin/env python3
"""Fermi-Hubbard model with lattice symmetries, generated C/OpenMP (CPU) or CUDA (GPU) from one source.

H = sum_<ab>,sigma -t_ab (c+_a,s c_b,s + h.c.) + U sum_a n_a,up n_a,dn,   fixed N_up, N_dn;
optional terms (HubbardSym keywords): per-site U_a and eps_a, density-density V (all spins) and V_updn (opposite spins
only) on any pairs, correlated hopping t_n on any bonds (amplitude t + t_n (n_a,-s + n_b,-s)), and the pair / spin-flip
hopping t_c on any bonds (below).  Couplings are run-time values (retune(), term_expectations()); hubbard_model() builds
the single-band model with named terms, edc.hubbard.emery the three-band Emery model.

t_c (Lange, Tirpitz and Bohrdt, arXiv:2609.38150v1, Eq. (8)), one term per bond <ij>:
    H_c = sum_<ij> t_c (c+_i,up c_j,up c+_j,dn c_i,dn + c+_i,up c_j,up c+_i,dn c_j,dn + h.c.).
Each of the four operators is (an up bilinear)(a down bilinear) already in the operator order below (up before down;
bilinears of different species commute), so no reordering sign arises: both species hop across the bond, each with its
own string sign, and the matrix element is +t_c (-1)^(n_up between a and b) (-1)^(n_dn between a and b).  The four
operators cover the four ways in which up and down each have exactly one electron on {i, j}, once each.  With
t_c = V_updn on the bonds of V_updn (n_i,up n_j,dn + n_j,up n_i,dn), H_V + H_c = V_updn sum_<ij> [n_i n_j / 2
- 2 S_i.S_j + (c+_i,up c+_i,dn c_j,dn c_j,up + h.c.)] commutes with S^2; HubbardSym raises when V_updn and t_c do not
match pair by pair, unless allow_su2_breaking=True.

Symmetry sector: momentum k, a 1D irrep of the little group of k (translations x point operations of an
edc.lattice.square.Cluster), and for N_up = N_dn optionally the spin flip F (c_up <-> c_dn) with parity +1 or -1.

Conventions (operator order: all up operators, sites ascending, then all down operators, sites ascending):
  U(g) c+_a,s U(g)^-1 = c+_g(a),s, so U(g)|u, d> = sigma(g, u) sigma(g, d) |g u, g d>, where sigma(g, S) = (-1)^(number
  of pairs a < b in S with g(a) > g(b));  U(F)|u, d> = (-1)^(N_up N_dn) |d, u>.
  Sector projector P = (1/|G|) sum_g chi(g)^* U(g); basis state |r> = P|r> / norm for every representative r (the
  minimum of its orbit, key (u, d) compared u first) whose stabiliser carries chi(g) sigma(g, r) = 1 throughout.
  Pull form of the product:  (H x)_r = sum over hops s of r:  h_sr chi(g) sigma(g, s) sqrt(|Stab r'| / |Stab r|) x_r',
  where g maps s to its representative r'.

Representatives species by species: the up string of the representative is the orbit minimum of the up string
(of the down string for flipped images); one table look-up gives that minimum and one group element g0 that reaches
it; only the stabiliser of the minimum (usually the identity alone) is then searched for the down string.  The
representatives are bits in a bitmap over (up-orbit minimum) x (all down strings), so the bitmap is |G| times smaller
than a bitmap over the whole (N_up, N_dn) space.  Group elements act through byte tables, fermion signs through one
mask per (element, site)."""
import os, time, math, cmath, ctypes, hashlib
from collections import OrderedDict
import numpy as np
import edc
import edc.lattice.square as el

_CODE_LIMIT = 65536     # stored coefficient codes: at most this many values (uint16); above it the values are stored
_BOUND = {}     # library or module key -> id of the engine whose tables are bound there (identical sources share one
                # compiled library, and with it the global table pointers)
_HUB_CACHE = OrderedDict()


# ------------------------------------------------------------------ model
def hubbard_bonds(cl, t=1.0, tp=0.0):
    """Nearest-neighbour hopping t (and next-nearest t') on a Cluster (edc.lattice.square) or LatticeCluster (edc.lattice.clusters,
    by distance shells); returns {(a, b): t_ab} with a < b."""
    if hasattr(cl, 'bonds'):
        h = {pr: float(t) for pr in cl.bonds(1)}
        if tp:
            for pr in cl.bonds(2):
                h[pr] = h.get(pr, 0.0)+tp
        return h
    h = {}
    for s, (x, y) in enumerate(cl.coord):
        vecs = [((1, 0), t), ((0, 1), t)] + ([((1, 1), tp), ((1, -1), tp)] if tp else [])
        for (dx, dy), tv in vecs:
            o = cl.site(x+dx, y+dy)
            assert o != s, 'bond to itself: cluster too small'
            key = (min(s, o), max(s, o))
            h[key] = h.get(key, 0.0)+tv
    return h


def vector_bonds(cl, vecs, value=1.0):
    """{(a, b): value * multiplicity} for the bonds r -> r + v, v in vecs (lattice vectors, each direction once, e.g.
    ((1, 0), (0, 1)) for nearest neighbours, ((1, 1), (1, -1)) for the diagonals), on a square Cluster
    (edc.lattice.square) or a LatticeCluster of kind square.  Every bond counts once per vector that produces it, so on a
    small torus where two vectors (or v and -v) reach the same pair the values add up, as in the Hamiltonian."""
    out = {}
    for s in range(cl.N):
        if hasattr(cl, 'cell_of'):
            assert cl.kind == 'square', 'vector_bonds: LatticeCluster of kind square'
            _, x, y = cl.where(s); site = lambda xx, yy: cl.site(0, xx, yy)
        else:
            x, y = cl.coord[s]; site = cl.site
        for dx, dy in vecs:
            o = site(x+dx, y+dy)
            if o == s:
                raise ValueError(f'vector_bonds: ({dx}, {dy}) maps a site to itself on this cluster')
            key = (min(s, o), max(s, o)); out[key] = out.get(key, 0.0)+float(value)
    return out


def twist_vector(cl, twist):
    """The uniform vector potential A of the boundary twists theta = (theta_1, theta_2) of a square Cluster: theta_mu =
    A . T_mu for the periodic vectors T_mu (the columns of cl.M), so A = M^-T theta."""
    M = cl.cart @ cl.M.astype(float) if hasattr(cl, 'cart') else cl.M.astype(float)
    return np.linalg.solve(M.T, np.array(twist, float))


def twist_stabilizer(cl, A):
    """Point operations g of the cluster with g A = A modulo 2 pi Z^2.  Uniform gauge: every hop carries
    exp(i q A . d) with d a lattice vector, so H(A) depends on A only modulo 2 pi Z^2 and U(g) H(A) U(g)^-1 = H(g A);
    these g commute with H(A) as they are.  (An operation with g A = A + G, G a reciprocal vector of the cluster but not
    of Z^2, would need the gauge transformation U_G in its action; it is left out.)  On cuo2 the half-cell bond
    displacements require a 4 pi period; this is a conservative subgroup for model-independent sector enumeration.
    HubbardSym checks its actual bond amplitudes and may retain additional operations."""
    out = []
    for name in cl.point_ops():
        if hasattr(cl, 'cart'):
            if getattr(cl, 'kind', None) != 'cuo2':
                raise NotImplementedError('twist stabilizer: square Cluster or cuo2 LatticeCluster only')
            R = cl.cart @ cl.ops[name] @ np.linalg.inv(cl.cart)
            period = 4*math.pi
        else:
            R = np.array(el.D4[name], float)
            period = 2*math.pi
        n = (R @ A - A)/period
        if np.allclose(n, np.round(n), atol=1e-9):
            out.append(name)
    return out


def twisted_bonds(cl, vecs, value, A, q=1):
    """{(a, b): sum over images of value exp(i q A . (r_a - r_b))} for the bonds r -> r + v, v in vecs, on a square Cluster:
    the amplitude of c+_a c_b (a < b; charge q moved from b to a) in the uniform gauge, every image with its own
    displacement (images that join the same pair add up, as in vector_bonds)."""
    out = {}
    for s in range(cl.N):
        x, y = cl.coord[s]
        for dx, dy in vecs:
            o = cl.site(x+dx, y+dy)
            if o == s:
                raise ValueError(f'twisted_bonds: ({dx}, {dy}) maps a site to itself on this cluster')
            d = (dx, dy) if o < s else (-dx, -dy)          # r_a - r_b along this image, a = min(s, o)
            key = (min(s, o), max(s, o))
            out[key] = out.get(key, 0.0)+float(value)*cmath.exp(1j*q*(A[0]*d[0]+A[1]*d[1]))
    return out


def hubbard_model(cl, t=1.0, tp=0.0, tn=0.0, tnp=0.0, U=0.0, V=0.0, Vud=0.0, tc=0.0, allow_su2_breaking=False, tpp=0.0, tnpp=0.0,
                  twist=None):
    """Keyword arguments of HubbardSym for the single-band model on a square cluster, with named terms
       H = -sum_<ij>,s [t + tn (n_i,-s + n_j,-s)] (c+_i,s c_j,s + h.c.) - (the same with t', t'_n on the diagonals)
           - (the same with t'', t''_n on the third neighbours, vectors (2, 0) and (0, 2))
           + U sum n_up n_dn + V sum_<ij> n_i n_j + Vud sum_<ij> (n_i,up n_j,dn + n_j,up n_i,dn) + t_c terms on <ij>
    (term names T_t, T_t', T_t'', T_tn, T_tn', T_tn'', U, V, V_ud, T_c).  SU(2) needs tc = Vud (HubbardSym raises
    otherwise, unless allow_su2_breaking).  Every shell is a sum over images (vector_bonds): on sqrt8 the four third
    neighbours of a site are one site, so each such pair carries 4 t''.
    twist = (theta_1, theta_2) (radians; boundary twists along the periodic vectors, theta_mu = A . T_mu): uniform gauge,
    every image of a bond carries exp(i q A . d): q = 1 for t, t', t'', t_n, t'_n, t''_n (the whole amplitude), q = 2 for
    the pair part of t_c (tc_pair_bonds), q = 0 for its spin-flip part; the diagonal terms carry none.  None or (0, 0):
    the model without twist, the same keywords as before."""
    nn, dg, th = ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((2, 0), (0, 2))
    A = None
    if twist is not None and any(float(x) != 0.0 for x in twist):
        A = twist_vector(cl, twist)
    hop = (lambda vecs, v: vector_bonds(cl, vecs, v)) if A is None else (lambda vecs, v: twisted_bonds(cl, vecs, v, A))
    bonds = {'T_t': hop(nn, t)}
    if tp:
        bonds["T_t'"] = hop(dg, tp)
    if tpp:
        bonds["T_t''"] = hop(th, tpp)
    kw = dict(bonds=bonds, U=float(U))
    tns = {}
    if tn:
        tns['T_tn'] = hop(nn, tn)
    if tnp:
        tns["T_tn'"] = hop(dg, tnp)
    if tnpp:
        tns["T_tn''"] = hop(th, tnpp)
    if tns:
        kw['tn_bonds'] = tns
    if V:
        kw['V_pairs'] = {'V': vector_bonds(cl, nn, V)}
    if Vud:
        kw['Vud_pairs'] = {'V_ud': vector_bonds(cl, nn, Vud)}
    if tc:
        kw['tc_bonds'] = {'T_c': vector_bonds(cl, nn, tc)}
        if A is not None:
            kw['tc_pair_bonds'] = {'T_c': twisted_bonds(cl, nn, tc, A, q=2)}
    if allow_su2_breaking:
        kw['allow_su2_breaking'] = True
    if A is not None:
        kw['twist'] = (float(twist[0]), float(twist[1]))
    return kw


def hop_families(bonds):
    """Split bonds into families in which every site is the first member of at most one bond."""
    fams = []
    for (a, b), tv in sorted(bonds.items()):
        for f in fams:
            if a not in f:
                f[a] = (b, tv); break
        else:
            fams.append({a: (b, tv)})
    return fams


def species_strings(L, n):
    """All L-bit strings with n ones, ascending (= the Lin rank order)."""
    import itertools
    s = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(L), n)], np.int64)
    s.sort()
    return s


def apply_perm(perm, s):
    out = np.zeros_like(s)
    for a, b in enumerate(perm):
        out |= ((s >> a) & 1) << b
    return out


# ------------------------------------------------------------------ code generation
def _hex(v):
    return f'{hex(v)}u'


def _diag_source(diag, L):
    """C/CUDA for the diagonal: count expressions per class (in u, d) and the declarations they need.  diag: list of
    classes (term, kind, value, structure); kind U: g popc(u & d & M); E: g (popc(u & M) + popc(d & M)); S (same-spin
    pairs a < b): g sum_(a in u) popc(u & M[a]) + the same for d; X (opposite-spin pairs, M[a] symmetric):
    g sum_(a in u) popc(d & M[a]).  The couplings g are CPL[k], bound at run time; the structure is compiled in."""
    full = (1 << L)-1
    decl, cnt = [], []
    for k, (_, kind, _, st) in enumerate(diag):
        if kind == 'U':
            cnt.append('POPC(u & d)' if st == full else f'POPC(u & d & {_hex(st)})')
        elif kind == 'E':
            cnt.append(f'(POPC(u & {_hex(st)}) + POPC(d & {_hex(st)}))')
        else:
            decl.append(f'GLOB const st_t DM{k}[NS] = {{{", ".join(_hex(v) for v in st)}}};')
            if kind == 'S':
                decl.append(f'DEV int dc{k}(st_t u, st_t d) {{ int c = 0; st_t z = u; while (z) {{ int a = FFS(z) - 1; z &= z - 1; c += POPC(u & DM{k}[a]); }}'
                            f' z = d; while (z) {{ int a = FFS(z) - 1; z &= z - 1; c += POPC(d & DM{k}[a]); }} return c; }}')
            else:
                decl.append(f'DEV int dc{k}(st_t u, st_t d) {{ int c = 0; st_t z = u; while (z) {{ int a = FFS(z) - 1; z &= z - 1; c += POPC(d & DM{k}[a]); }} return c; }}')
            cnt.append(f'dc{k}(u, d)')
    return decl, cnt


def source(L, nup, ndn, fams, diag, ngr, nch, flip, real, target, fs, sflip, tab=True, tn=False, tcf=(), cplx=False):
    """Generated C (target 'c') or CUDA (target 'cuda') for one model and sector shape.  Tables are global pointers
    bound at run time, so the code depends only on the model's structure (bond topology, diagonal classes, tn or not),
    N_up, N_dn, the group size and real/complex; every coupling is read at run time (CPL: diagonal classes, HA: hopping
    amplitude of each (family, first site) [x 3 occupations of the opposite spin with tn], then t_c of each (t_c family,
    first site); HAI: their stored codes).  tcf: families of the t_c bonds (none: the same text as without t_c).
    tab: the product works on string ranks with a table APPR[g][rank s] = rank(g s) | sign << 31 (no bit
    permutations and no sign loops in the inner loop); otherwise group action by byte tables and sign loops.
    cplx (complex hopping, e.g. a twist; needs real=False): HA and HAM hold the real and imaginary parts of the amplitude
    of c+_a c_b (a < b, the first site of the family slot); a row that holds the electron on b takes the conjugate.  The t_c
    slots split into the spin-flip part (HA, real) and the pair part c+_a,up c_b,up c+_a,dn c_b,dn (TPR + i TPI; a row with
    both electrons on b takes the conjugate).  Without cplx the text is the same as before."""
    LA = L//2
    o = []
    if target == 'cuda':
        o += ['#include <cupy/complex.cuh>', '#define DEV __device__ __forceinline__', '#define GLOB __device__',
              '#define POPC(x) __popc(x)', '#define POPC64(x) __popcll(x)', '#define FFS(x) __ffs(x)', 'typedef unsigned int st_t;', 'typedef long long i64;',
              'typedef unsigned long long u64;']
        o += ['typedef double vt;' if real else 'typedef complex<double> vt;']
    else:
        o += ['#include <stdint.h>', '#include <math.h>', '#include <complex.h>', '#include <omp.h>',
              '#define DEV static inline', '#define GLOB static', '#define POPC(x) __builtin_popcount(x)', '#define POPC64(x) __builtin_popcountll(x)',
              '#define FFS(x) __builtin_ffs(x)', 'typedef uint32_t st_t;', 'typedef int64_t i64;', 'typedef uint64_t u64;']
        o += ['typedef double vt;' if real else 'typedef double _Complex vt;']
    o.append(f'#define NS {L}\n#define NCH {nch}\n#define LOWM {_hex((1 << LA)-1)}\n#define LA {LA}')
    o.append('GLOB const double SQT[1024] = {' + ', '.join(repr(math.sqrt(v)) for v in range(1024)) + '};')
    o.append('GLOB const double ISQT[1024] = {0.0, ' + ', '.join(repr(1.0 / math.sqrt(v)) for v in range(1, 1024)) + '};')
    o.append('#define SQVAL(s) ((s) < 1024 ? SQT[s] : sqrt((double)(s)))')
    o.append('#define ISQVAL(s) ((s) < 1024 ? ISQT[s] : (1.0 / sqrt((double)(s))))')
    # tables (bound at run time)
    tabs = [('unsigned', 'PT'), ('unsigned', 'MSK'), ('double', 'CHR'), ('double', 'CHI_'), ('long long', 'JAU'),
            ('long long', 'JAD'), ('unsigned', 'JB'), ('int', 'REPU'), ('unsigned short', 'G0'), ('unsigned', 'UREP'),
            ('int', 'SP'), ('unsigned short', 'SI'), ('unsigned', 'DSTR'), ('unsigned long long', 'BITS'),
            ('unsigned long long', 'RANK'), ('unsigned', 'STU'), ('unsigned', 'STD'), ('unsigned char', 'SGA'),
            ('unsigned', 'APPR'), ('unsigned char', 'SIS'), ('double', 'CPL'), ('double', 'HA'), ('unsigned short', 'HAI')]
    if cplx:
        assert not real
        tabs += [('double', 'HAM'), ('double', 'TPR'), ('double', 'TPI')]
        o.append('#define CPLX(re, im) vt((re), (im))' if target == 'cuda' else '#define CPLX(re, im) ((re) + (im) * I)')
    for ty, nm in tabs:
        o.append(f'GLOB const {ty}* {nm};')
    o.append('GLOB long long DD;')                      # number of down strings
    if target == 'c':
        o.append('static const unsigned short* STAB = 0;')
        o.append('void bind(void** p, long long dd) { ' + ' '.join(f'{nm} = (const {ty}*)p[{i}];' for i, (ty, nm) in enumerate(tabs))
                 + ' DD = dd; }')
        o.append('void bind_stab(const unsigned short* st) { STAB = st; }')
    # group action, signs, characters
    o.append('DEV st_t app(int g, st_t s) { const unsigned* t = PT + (long long)g * NCH * 256; return '
             + ' | '.join(f't[{c*256} + ((s >> {8*c}) & 255u)]' for c in range(nch)) + '; }')
    o.append('DEV int par(int g, st_t s) { const unsigned* m = MSK + g * NS; int p = 0; st_t z = s; '
             'while (z) { int a = FFS(z) - 1; z &= z - 1; p ^= POPC(s & m[a]); } return p & 1; }')
    if real:
        o.append('DEV vt chi(int g) { return CHR[g]; }')
    elif target == 'cuda':
        o.append('DEV vt chi(int g) { return vt(CHR[g], CHI_[g]); }')
    else:
        o.append('DEV vt chi(int g) { return CHR[g] + CHI_[g] * I; }')
    o.append('DEV long long ranku(st_t s) { return JAU[s >> LA] + JB[s & LOWM]; }')
    o.append('DEV long long rankd(st_t s) { return JAD[s >> LA] + JB[s & LOWM]; }')
    # one branch of the representative search: the up string of the image comes from `a`, the down string from `b`
    # sign of g0 on the string a is tabulated (SGA); the identity (element 0) needs neither action nor sign
    o.append('DEV void branch(st_t a, st_t b, long long ia, int* q, st_t* best, int* cnt, int* gb, int* hb, int* sg) {'
             ' int qq = REPU[ia]; int g0 = G0[ia]; st_t bb = b; int s0 = 0;'
             ' if (g0) { bb = app(g0, b); s0 = SGA[ia] ^ par(g0, b); }'
             ' int p0 = SP[qq], p1 = SP[qq + 1];'
             ' if (p1 - p0 == 1) { *q = qq; *best = bb; *cnt = 1; *gb = g0; *hb = 0; *sg = s0; return; }'
             ' st_t bm = 0xFFFFFFFFu; int c = 0, h0 = 0;'
             ' for (int p = p0; p < p1; p++) { int h = SI[p]; st_t v = h ? app(h, bb) : bb;'
             ' if (v < bm) { bm = v; c = 1; h0 = h; } else if (v == bm) c++; }'
             ' if (h0) s0 ^= par(h0, UREP[qq]) ^ par(h0, bb);'
             ' *q = qq; *best = bm; *cnt = c; *gb = g0; *hb = h0; *sg = s0; }')
    # representative of (u, d): returns rep (ru, rd), its stabiliser size, and phase chi(g) sigma(g, s) for one g
    rep = ['DEV void rep_of(st_t u, st_t d, st_t* ru, st_t* rd, int* st, vt* ph) {',
           ' int q, c, g0, h0, s; st_t b; branch(u, d, ranku(u), &q, &b, &c, &g0, &h0, &s);']
    if flip:
        rep += [' int q2, c2, g2, h2, s2; st_t b2; branch(d, u, rankd(d), &q2, &b2, &c2, &g2, &h2, &s2);',
                ' if (q2 < q || (q2 == q && b2 < b)) {'
                f' *ru = UREP[q2]; *rd = b2; *st = c2; *ph = chi(h2) * chi(g2) * ({fs!r} * (((s2 ^ {sflip}) & 1) ? -1.0 : 1.0)); return; }}',
                ' if (q2 == q && b2 == b) c += c2;']
    rep += [' *ru = UREP[q]; *rd = b; *st = c; *ph = chi(h0) * chi(g0) * ((s & 1) ? -1.0 : 1.0); }']
    o.append(' '.join(rep))
    if tab:
        # the same search on ranks: ia = rank of the string giving the image's up part, ib = rank of the other one
        o.append('DEV void branch_t(long long ia, long long ib, int* q, long long* best, int* cnt, int* gb, int* hb, int* sg) {'
                 ' int qq = REPU[ia]; int g0 = G0[ia]; long long rb = ib; int s0 = 0;'
                 ' if (g0) { unsigned t = APPR[(i64)g0 * DD + ib]; rb = t & 0x7FFFFFFFu; s0 = SGA[ia] ^ (int)(t >> 31); }'
                 ' int p0 = SP[qq], p1 = SP[qq + 1];'
                 ' if (p1 - p0 == 1) { *q = qq; *best = rb; *cnt = 1; *gb = g0; *hb = 0; *sg = s0; return; }'
                 ' long long bm = 0x7FFFFFFFFFFFLL; int c = 0, h0 = 0, pb = p0, sb = 0;'
                 ' for (int p = p0; p < p1; p++) { int h = SI[p]; long long v = rb; int sv = 0;'
                 '  if (h) { unsigned t = APPR[(i64)h * DD + rb]; v = t & 0x7FFFFFFFu; sv = (int)(t >> 31); }'
                 '  if (v < bm) { bm = v; c = 1; h0 = h; pb = p; sb = sv; } else if (v == bm) c++; }'
                 ' if (h0) s0 ^= SIS[pb] ^ sb;'
                 ' *q = qq; *best = bm; *cnt = c; *gb = g0; *hb = h0; *sg = s0; }')
        rt = ['DEV void rep_t(long long iu, long long id, int* rq, long long* rb, int* st, vt* ph) {']
        if flip:
            # the image's up part is the smaller of the two orbit minima: evaluate only the branch(es) that can win
            rt += [' int qa = REPU[iu], qb = REPU[id];',
                   ' if (qb < qa) { int q2, c2, g2, h2, s2; long long b2; branch_t(id, iu, &q2, &b2, &c2, &g2, &h2, &s2);'
                   f' *rq = q2; *rb = b2; *st = c2; *ph = chi(h2) * chi(g2) * ({fs!r} * (((s2 ^ {sflip}) & 1) ? -1.0 : 1.0)); return; }}']
        rt += [' int q, c, g0, h0, s; long long b; branch_t(iu, id, &q, &b, &c, &g0, &h0, &s);']
        if flip:
            rt += [' if (qb == qa) { int q2, c2, g2, h2, s2; long long b2; branch_t(id, iu, &q2, &b2, &c2, &g2, &h2, &s2);',
                   '  if (b2 < b) {'
                   f' *rq = q2; *rb = b2; *st = c2; *ph = chi(h2) * chi(g2) * ({fs!r} * (((s2 ^ {sflip}) & 1) ? -1.0 : 1.0)); return; }}',
                   '  if (b2 == b) c += c2; }']
        rt += [' *rq = q; *rb = b; *st = c; *ph = chi(h0) * chi(g0) * ((s & 1) ? -1.0 : 1.0); }']
        o.append(' '.join(rt))
    # stabiliser test for a candidate (u = an up-orbit minimum, d): 0 if not a representative of this sector
    chk = ['DEV int stab_ok(int q, st_t u, st_t d) { int st = 0;',
           ' for (int p = SP[q]; p < SP[q + 1]; p++) { int h = SI[p]; st_t v = app(h, d); if (v < d) return 0;',
           '  if (v == d) { st++; vt c = chi(h) * ((par(h, u) ^ par(h, d)) ? -1.0 : 1.0);']
    chk += ['   if (' + ('fabs(c - 1.0) > 1e-9' if real else 'fabs(creal(c) - 1.0) + fabs(cimag(c)) > 1e-9' if target == 'c'
                       else 'fabs(c.real() - 1.0) + fabs(c.imag()) > 1e-9') + ') return 0; } }']
    if flip:
        chk += [' { long long id = rankd(d); int q2 = REPU[id]; if (q2 < q) return 0;',
                '  if (q2 == q) { int g0 = G0[id]; st_t bb = app(g0, u); int s0 = par(g0, d) ^ par(g0, u);',
                '   for (int p = SP[q]; p < SP[q + 1]; p++) { int h = SI[p]; st_t v = app(h, bb); if (v < d) return 0;',
                f'    if (v == d) {{ st++; vt c = chi(h) * chi(g0) * ({fs!r} * (((s0 ^ par(h, u) ^ par(h, bb) ^ {sflip}) & 1) ? -1.0 : 1.0));']
        chk += ['     if (' + ('fabs(c - 1.0) > 1e-9' if real else 'fabs(creal(c) - 1.0) + fabs(cimag(c)) > 1e-9' if target == 'c'
                            else 'fabs(c.real() - 1.0) + fabs(c.imag()) > 1e-9') + ') return 0; } } } }']
    chk += [' return st; }']
    o.append(' '.join(chk))
    # hopping families
    o.append(f'#define NSTC {2*ngr + 1}')
    dsrc, dcnt = _diag_source(diag, L)
    o += dsrc
    # diagonal in u, d: one product per class, added in class order (one class: the plain Hubbard U term)
    dexpr = ('(' + ' + '.join(f'CPL[{k}] * (double){c}' for k, c in enumerate(dcnt)) + ')') if dcnt else '0.0'
    body, hidx = [], []
    for fi, f in enumerate(fams):
        flipm, bet = [0]*L, [0]*L
        groups = {}
        for a, (b, tv) in f.items():
            flipm[a] = (1 << a) | (1 << b)
            lo, hi = min(a, b), max(a, b)
            bet[a] = ((1 << hi)-1) & ~((1 << (lo+1))-1)
            groups[b-a] = groups.get(b-a, 0) | (1 << a)
        o.append(f'GLOB const st_t FL{fi}[NS] = {{{", ".join(_hex(v) for v in flipm)}}};')
        o.append(f'GLOB const st_t BT{fi}[NS] = {{{", ".join(_hex(v) for v in bet)}}};')
        for sp in ('u', 'd'):
            # amplitude slot: (family, first site), and with tn the occupation n_a,-s + n_b,-s of the opposite spin
            ix = (f'({fi}*NS + a)*3 + POPC({"d" if sp == "u" else "u"} & FL{fi}[a])' if tn else f'{fi}*NS + a')
            hidx.append(ix)
            ex = ' | '.join(f'(({sp} ^ ({sp} >> {dd})) & {_hex(m)})' if dd > 0 else f'(({sp} ^ ({sp} << {-dd})) & {_hex(m)})'
                            for dd, m in sorted(groups.items()))
            tgt = f'{sp} ^ FL{fi}[a]'
            if tab:
                rk = f'(ranku({tgt}), idd' if sp == 'u' else f'(iuu, rankd({tgt})'
                find = (f'int rq, st; long long rb; vt ph; rep_t{rk}, &rq, &rb, &st, &ph); '
                        f'u64 f = (u64)rq * (u64)DD + (u64)rb; u64 w = BITS[f >> 6]; ')
            else:
                arg = f'({tgt}, d' if sp == 'u' else f'(u, {tgt}'
                find = (f'st_t ru, rd; int st; vt ph; rep_of{arg}, &ru, &rd, &st, &ph); '
                        f'u64 f = (u64)REPU[ranku(ru)] * (u64)DD + (u64)rankd(rd); u64 w = BITS[f >> 6]; ')
            amp = (f'double h = HA[{ix}] * ((POPC({sp} & BT{fi}[a]) & 1) ? -1.0 : 1.0); ' if not cplx else
                   f'vt h = CPLX(HA[{ix}], (({sp} >> a) & 1u) ? HAM[{ix}] : -HAM[{ix}]) * ((POPC({sp} & BT{fi}[a]) & 1) ? -1.0 : 1.0); ')
            body.append(f'{{ st_t z = {ex}; while (z) {{ int a = FFS(z) - 1; z &= z - 1; ' + amp + find +
                        f'if (!((w >> (f & 63)) & 1ull)) continue; '
                        f'i64 j = (i64)RANK[f >> 6] + POPC64(w & ((1ull << (f & 63)) - 1)); '
                        f'acc += (h * SQVAL(st)) * ph * x[j]; }} }}')
    # t_c: up and down both hop across the bond (each has exactly one electron on it); amplitude +t_c times both string signs
    off = len(fams)*L*(3 if tn else 1)
    for fi, f in enumerate(tcf):
        flipm, bet = [0]*L, [0]*L
        groups = {}
        for a, (b, tv) in f.items():
            flipm[a] = (1 << a) | (1 << b)
            lo, hi = min(a, b), max(a, b)
            bet[a] = ((1 << hi)-1) & ~((1 << (lo+1))-1)
            groups[b-a] = groups.get(b-a, 0) | (1 << a)
        o.append(f'GLOB const st_t FLC{fi}[NS] = {{{", ".join(_hex(v) for v in flipm)}}};')
        o.append(f'GLOB const st_t BTC{fi}[NS] = {{{", ".join(_hex(v) for v in bet)}}};')
        ix = f'{off} + {fi}*NS + a'
        hidx.append(ix)
        exs = ['(' + ' | '.join(f'(({sp} ^ ({sp} >> {dd})) & {_hex(m)})' for dd, m in sorted(groups.items())) + ')' for sp in ('u', 'd')]
        if tab:
            find = (f'int rq, st; long long rb; vt ph; rep_t(ranku(u ^ FLC{fi}[a]), rankd(d ^ FLC{fi}[a]), &rq, &rb, &st, &ph); '
                    f'u64 f = (u64)rq * (u64)DD + (u64)rb; u64 w = BITS[f >> 6]; ')
        else:
            find = (f'st_t ru, rd; int st; vt ph; rep_of(u ^ FLC{fi}[a], d ^ FLC{fi}[a], &ru, &rd, &st, &ph); '
                    f'u64 f = (u64)REPU[ranku(ru)] * (u64)DD + (u64)rankd(rd); u64 w = BITS[f >> 6]; ')
        sg = f'(((POPC(u & BTC{fi}[a]) + POPC(d & BTC{fi}[a])) & 1) ? -1.0 : 1.0)'
        amp = (f'double h = HA[{ix}] * {sg}; ' if not cplx else
               f'vt h = (((u ^ d) >> a) & 1u ? CPLX(HA[{ix}], 0.0) : CPLX(TPR[{fi}*NS + a], ((u >> a) & 1u) ? TPI[{fi}*NS + a] : -TPI[{fi}*NS + a])) * {sg}; ')
        body.append(f'{{ st_t z = {exs[0]} & {exs[1]}; while (z) {{ int a = FFS(z) - 1; z &= z - 1; ' + amp + find +
                    f'if (!((w >> (f & 63)) & 1ull)) continue; '
                    f'i64 j = (i64)RANK[f >> 6] + POPC64(w & ((1ull << (f & 63)) - 1)); '
                    f'acc += (h * SQVAL(st)) * ph * x[j]; }} }}')
    o.append('DEV vt row(i64 i, const vt* x) { st_t u = STU[i], d = STD[i]; vt acc = 0.0;'
             + (' long long iuu = ranku(u), idd = rankd(d);' if tab else ''))
    o += ['  '+b for b in body]
    if target == 'c':
        own_expr = 'rep_t(iuu, idd, &rq, &rb, &st, &ph);' if tab else 'rep_of(u, d, &ru, &rd, &st, &ph);'
        decl = 'int rq, st; long long rb; vt ph;' if tab else 'st_t ru, rd; int st; vt ph;'
        o.append(f'  int st_; if (STAB) st_ = (int)STAB[i]; else {{ {decl} {own_expr} st_ = st; }}')
        o.append(f'  return {dexpr} * x[i] + acc * ISQVAL(st_); }}')
        # stored connections: the same terms in the same order, counted, then written as (column, coefficient)
        term = 'acc += (h * SQVAL(st)) * ph * x[j];'
        assert all(b.count(term) == 1 for b in body)
        head = 'st_t u = STU[i], d = STD[i];' + (' long long iuu = ranku(u), idd = rankd(d);' if tab else '')
        o.append('DEV i64 row_cnt(i64 i) { ' + head + ' i64 cnt = 0;')
        o += ['  ' + b.replace(term, 'cnt++;') for b in body]
        o.append('  return cnt; }')
        o.append('DEV void row_fill(i64 i, unsigned* JJ, vt* VV, i64 k) { ' + head)
        o += ['  ' + b.replace(term, 'JJ[k] = (unsigned)j; VV[k] = (h * SQVAL(st)) * ph; k++;') for b in body]
        o.append('  }')
        if real:
            # coefficient codes: |v| = |t| sqrt(st) exactly when every character is +-1, so (|t| index, st, sign) names v
            o.append('DEV void row_fill16(i64 i, unsigned* JJ, unsigned short* MM, i64 k) { ' + head)
            o += ['  ' + b.replace(term, f'{{ double v_ = (h * SQVAL(st)) * ph; JJ[k] = (unsigned)j; '
                                         f'MM[k] = (unsigned short)((((unsigned)HAI[{hidx[bi]}] * NSTC + (unsigned)st) << 1) | (v_ < 0.0 ? 1u : 0u)); k++; }}')
                  for bi, b in enumerate(body)]
            o.append('  }')
            o.append('void sfill16(const u64* RP, unsigned* JJ, unsigned short* MM, i64 n) {\n#pragma omp parallel for schedule(dynamic, 1024)\n'
                     ' for (i64 i = 0; i < n; i++) row_fill16(i, JJ, MM, (i64)RP[i]); }')
            o.append('void smv16(const vt* x, vt* y, i64 n, int accumulate, const u64* RP, const unsigned* JJ, const unsigned short* MM, const double* VT) {\n'
                     '#pragma omp parallel for schedule(dynamic, 1024)\n for (i64 i = 0; i < n; i++) { vt acc = 0.0;'
                     ' for (u64 e = RP[i]; e < RP[i + 1]; e++) acc += VT[MM[e]] * x[JJ[e]];'
                     ' int st_; if (STAB) st_ = (int)STAB[i]; else { ' + (('int rq, st; long long rb; vt ph; rep_t(ranku(STU[i]), rankd(STD[i]), &rq, &rb, &st, &ph);')
                     if tab else 'st_t ru, rd; int st; vt ph; rep_of(STU[i], STD[i], &ru, &rd, &st, &ph);') + ' st_ = st; }'
                     f' st_t u = STU[i], d = STD[i]; vt r = {dexpr} * x[i] + acc * ISQVAL(st_); y[i] = accumulate ? y[i] + r : r; }} }}')
        o.append('void scnt(i64* c, i64 n) {\n#pragma omp parallel for schedule(dynamic, 1024)\n for (i64 i = 0; i < n; i++) c[i] = row_cnt(i); }')
        o.append('void sfill(const u64* RP, unsigned* JJ, vt* VV, i64 n) {\n#pragma omp parallel for schedule(dynamic, 1024)\n'
                 ' for (i64 i = 0; i < n; i++) row_fill(i, JJ, VV, (i64)RP[i]); }')
        o.append('void smv(const vt* x, vt* y, i64 n, int accumulate, const u64* RP, const unsigned* JJ, const vt* VV) {\n'
                 '#pragma omp parallel for schedule(dynamic, 1024)\n for (i64 i = 0; i < n; i++) { vt acc = 0.0;'
                 ' for (u64 e = RP[i]; e < RP[i + 1]; e++) acc += VV[e] * x[JJ[e]];'
                 ' int st_; if (STAB) st_ = (int)STAB[i]; else { ' + (('int rq, st; long long rb; vt ph; rep_t(ranku(STU[i]), rankd(STD[i]), &rq, &rb, &st, &ph);')
                 if tab else 'st_t ru, rd; int st; vt ph; rep_of(STU[i], STD[i], &ru, &rd, &st, &ph);') + ' st_ = st; }'
                 f' st_t u = STU[i], d = STD[i]; vt r = {dexpr} * x[i] + acc * ISQVAL(st_); y[i] = accumulate ? y[i] + r : r; }} }}')
    else:
        if tab:
            o.append('  int rq, st; long long rb; vt ph; rep_t(iuu, idd, &rq, &rb, &st, &ph);')
        else:
            o.append('  st_t ru, rd; int st; vt ph; rep_of(u, d, &ru, &rd, &st, &ph);')
        o.append(f'  return {dexpr} * x[i] + acc * ISQVAL(st); }}')
    # set-up: bitmap of representatives over (up-orbit minimum) x (down strings), then the state list
    o.append('DEV u64 bits_word(i64 w, i64 nbits) { u64 word = 0; for (int b = 0; b < 64; b++) { i64 f = w * 64 + b;'
             ' if (f >= nbits) break; int q = (int)(f / DD); st_t d = DSTR[f - (i64)q * DD]; if (stab_ok(q, UREP[q], d)) word |= 1ull << b; }'
             ' return word; }')
    if target == 'cuda':
        o.append('extern "C" __global__ void mv(const vt* __restrict__ x, vt* __restrict__ y, i64 n, int accumulate) {'
                 ' i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; vt r = row(i, x); y[i] = accumulate ? y[i] + r : r; }')
        o.append('extern "C" __global__ void rep_bits(u64* out, i64 nw, i64 nbits) {'
                 ' i64 w = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (w < nw) out[w] = bits_word(w, nbits); }')
        o.append('extern "C" __global__ void make_reps(unsigned* su, unsigned* sd, i64 nw) {'
                 ' i64 w = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (w >= nw) return; u64 word = BITS[w]; i64 k = (i64)RANK[w];'
                 ' while (word) { int b = __ffsll(word) - 1; word &= word - 1; i64 f = w * 64 + b; int q = (int)(f / DD);'
                 ' su[k] = UREP[q]; sd[k] = DSTR[f - (i64)q * DD]; k++; } }')
    else:
        o.append('void mv(const vt* x, vt* y, i64 n, int accumulate) {\n#pragma omp parallel for schedule(dynamic, 1024)\n'
                 ' for (i64 i = 0; i < n; i++) { vt r = row(i, x); y[i] = accumulate ? y[i] + r : r; } }')
        # threaded vector operations for the Lanczos loop, on the underlying doubles (complex = 2 doubles; real parts of
        # <a|b> and real scalars only, which is all Lanczos needs)
        o.append('double vdot_re(const double* a, const double* b, i64 m) { double part[256]; int nt = omp_get_max_threads(); if (nt > 256) nt = 256;\n'
                 ' for (int t = 0; t < 256; t++) part[t] = 0.0;\n#pragma omp parallel num_threads(nt)\n { int t = omp_get_thread_num(); double s = 0.0;\n'
                 '#pragma omp for schedule(static) nowait\n for (i64 i = 0; i < m; i++) s += a[i] * b[i];\n part[t] = s; }\n'
                 ' double s = 0.0; for (int t = 0; t < nt; t++) s += part[t]; return s; }')   # partial sums added in thread order: the same bits every call
        o.append('void axpy(double c, const double* x, double* y, i64 m) {\n#pragma omp parallel for schedule(static)\n'
                 ' for (i64 i = 0; i < m; i++) y[i] += c * x[i]; }')
        o.append('void scale2(double* u, double cu, double* v, double cv, i64 m) {\n#pragma omp parallel for schedule(static)\n'
                 ' for (i64 i = 0; i < m; i++) { u[i] *= cu; v[i] *= cv; } }')
        o.append('double vdot_re_f32(const float* a, const float* b, i64 m) { double part[256]; int nt = omp_get_max_threads(); if (nt > 256) nt = 256;\n'
                 ' for (int t = 0; t < 256; t++) part[t] = 0.0;\n#pragma omp parallel num_threads(nt)\n { int t = omp_get_thread_num(); double s = 0.0;\n'
                 '#pragma omp for schedule(static) nowait\n for (i64 i = 0; i < m; i++) s += (double)a[i] * (double)b[i];\n part[t] = s; }\n'
                 ' double s = 0.0; for (int t = 0; t < nt; t++) s += part[t]; return s; }')
        o.append('void axpy_f32(double c, const float* x, float* y, i64 m) {\n#pragma omp parallel for schedule(static)\n'
                 ' for (i64 i = 0; i < m; i++) y[i] = (float)((double)y[i] + c * (double)x[i]); }')
        o.append('void scale2_f32(float* u, double cu, float* v, double cv, i64 m) {\n#pragma omp parallel for schedule(static)\n'
                 ' for (i64 i = 0; i < m; i++) { u[i] = (float)((double)u[i] * cu); v[i] = (float)((double)v[i] * cv); } }')
        o.append('void rep_bits(u64* out, i64 nw, i64 nbits) {\n#pragma omp parallel for schedule(dynamic, 256)\n'
                 ' for (i64 w = 0; w < nw; w++) out[w] = bits_word(w, nbits); }')
        o.append('void make_reps_stab(unsigned* su, unsigned* sd, unsigned short* stab, i64 nw) {\n#pragma omp parallel for schedule(dynamic, 256)\n'
                 ' for (i64 w = 0; w < nw; w++) { u64 word = BITS[w]; i64 k = (i64)RANK[w];'
                 ' while (word) { int b = __builtin_ctzll(word); word &= word - 1; i64 f = w * 64 + b; int q = (int)(f / DD);'
                 ' unsigned u = UREP[q]; unsigned d = DSTR[f - (i64)q * DD]; su[k] = u; sd[k] = d;'
                 ' if (stab) stab[k] = (unsigned short)stab_ok(q, u, d); k++; } } }')
    # expectation values of the diagonal classes (term_expectations): sum_i |x_i|^2 count_k(row i); x as doubles
    # (complex: two per entry).  Every class is symmetric, so it is diagonal in the symmetric basis with the value of r.
    nd_ = len(dcnt)
    o.append('DEV double dcount(int k, st_t u, st_t d) { switch (k) { '
             + ' '.join(f'case {k}: return (double){c};' for k, c in enumerate(dcnt)) + ' } return 0.0; }')
    if target == 'cuda':
        o.append('extern "C" __global__ void dterm(int k, const double* __restrict__ x, double* __restrict__ w, i64 n, int cplx) {'
                 ' i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;'
                 ' double a = cplx ? x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1] : x[i] * x[i]; w[i] = a * dcount(k, STU[i], STD[i]); }')
    else:
        o.append(f'void dterms(const double* x, double* out, i64 n, int cplx) {{ double part[256][{nd_ + 1}]; int nt = omp_get_max_threads(); if (nt > 256) nt = 256;\n'
                 f' for (int t = 0; t < 256; t++) for (int k = 0; k <= {nd_}; k++) part[t][k] = 0.0;\n#pragma omp parallel num_threads(nt)\n'
                 f' {{ int t = omp_get_thread_num(); double s[{nd_ + 1}]; for (int k = 0; k <= {nd_}; k++) s[k] = 0.0;\n#pragma omp for schedule(static) nowait\n'
                 ' for (i64 i = 0; i < n; i++) { double a = cplx ? x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1] : x[i] * x[i];'
                 f' for (int k = 0; k < {nd_}; k++) s[k] += a * dcount(k, STU[i], STD[i]); }}\n'
                 f' for (int k = 0; k <= {nd_}; k++) part[t][k] = s[k]; }}\n'
                 f' for (int k = 0; k < {nd_}; k++) {{ double v = 0.0; for (int t = 0; t < nt; t++) v += part[t][k]; out[k] = v; }} }}')
    return '\n'.join(o)+'\n'


# ------------------------------------------------------------------ model terms
def _named(spec, default):
    """{name: value-spec}: a dict whose values are dicts (bonds, pairs) or (sites, value) tuples is already named."""
    if spec is None:
        return {}
    if isinstance(spec, dict) and spec and all(isinstance(v, (dict, tuple)) for v in spec.values()) and \
            all(isinstance(k, str) for k in spec):
        return dict(spec)
    return {default: spec}


def _pairs(d, L, what, cplx=False):
    """{(a, b): value} with a < b, values of the same pair added.  cplx (hopping amplitudes of c+_a c_b): a complex value
    is kept, and a pair given as (b, a) contributes its conjugate; real values are added as before (floats)."""
    out = {}
    for pr, v in d.items():
        a, b = int(pr[0]), int(pr[1])
        if isinstance(v, complex) and abs(v.imag) > 0:
            if not cplx:
                raise NotImplementedError(f'{what}: complex values are taken by bonds, tn_bonds and tc_pair_bonds only')
            if a == b or not (0 <= a < L and 0 <= b < L):
                raise ValueError(f'{what}: bad pair {pr}')
            key = (min(a, b), max(a, b)); out[key] = out.get(key, 0.0)+(complex(v) if a < b else complex(v).conjugate())
            continue
        if a == b or not (0 <= a < L and 0 <= b < L):
            raise ValueError(f'{what}: bad pair {pr}')
        key = (min(a, b), max(a, b)); out[key] = out.get(key, 0.0)+float(np.real(v))
    return out


def _model(L, bonds, U, U_site=None, eps_site=None, V_pairs=None, Vud_pairs=None, tn_bonds=None, tc_bonds=None,
           allow_su2_breaking=False, tc_pair_bonds=None):
    """Named terms of the model.  hops / tns: {name: {(a, b): t}} (H = -sum t (c+_a c_b + h.c.); with tn the amplitude of
    a hop of spin s on (a, b) is t + tn (n_a,-s + n_b,-s)); tcs: {name: {(a, b): t_c}} (+t_c, module docstring); diag:
    classes (name, kind, value, structure) as in _diag_source, one per distinct value of a named term; topo: all hopping
    pairs; tctopo: the t_c pairs.  V_updn and t_c have to agree pair by pair (SU(2)) unless allow_su2_breaking.
    Complex hopping (a twist): bonds and tn_bonds may hold complex amplitudes of c+_a c_b, and tc_pair_bonds {name:
    {(a, b): amplitude}} the pair part of a t_c term (c+_a,up c_b,up c+_a,dn c_b,dn; names and pairs of tc_bonds, whose
    real values are then the spin-flip part only; default: the pair part equals tc_bonds).  tcp: those pair amplitudes;
    cplx: whether any amplitude is complex or a pair part differs from its spin-flip part (the complex product)."""
    full = (1 << L)-1
    hops = {n: _pairs(d, L, 'bonds', True) for n, d in _named(bonds, 'T').items()}
    tns = {n: _pairs(d, L, 'tn_bonds', True) for n, d in _named(tn_bonds, 'T_n').items()}
    tns = {n: d for n, d in tns.items() if d}
    topo = sorted({pr for d in list(hops.values())+list(tns.values()) for pr in d})
    tcs = {n: _pairs(d, L, 'tc_bonds') for n, d in _named(tc_bonds, 'T_c').items()}
    tcs = {n: d for n, d in tcs.items() if d}
    tctopo = sorted({pr for d in tcs.values() for pr in d if d[pr] != 0.0})
    tcp = {}
    if tc_pair_bonds is not None:
        tcp = {n: _pairs(d, L, 'tc_pair_bonds', True) for n, d in _named(tc_pair_bonds, 'T_c').items()}
        for n, d in tcp.items():
            if n not in tcs or not set(d) <= set(tcs[n]):
                raise ValueError(f'tc_pair_bonds: term {n!r} needs the same name and pairs in tc_bonds')
    cplx = (any(isinstance(v, complex) for d in list(hops.values())+list(tns.values()) for v in d.values())
            or any(v != tcs[n].get(pr, 0.0) for n, d in tcp.items() for pr, v in d.items()))
    if not allow_su2_breaking:
        vud, tcv = {}, {}
        for d in _named(Vud_pairs, 'Vud').values():
            for pr, v in _pairs(d, L, 'Vud_pairs').items():
                vud[pr] = vud.get(pr, 0.0)+v
        for d in tcs.values():
            for pr, v in d.items():
                tcv[pr] = tcv.get(pr, 0.0)+v
        bad = [pr for pr in sorted(set(vud) | set(tcv)) if abs(vud.get(pr, 0.0)-tcv.get(pr, 0.0)) > 1e-14*max(1.0, abs(vud.get(pr, 0.0)))]
        if bad:
            pr = bad[0]
            raise ValueError(f'V_updn and t_c break SU(2) on {len(bad)} pairs (e.g. {pr}: V_updn {vud.get(pr, 0.0)}, t_c '
                             f'{tcv.get(pr, 0.0)}); SU(2) needs tc_bonds = Vud_pairs pair by pair, or pass allow_su2_breaking=True')
    diag = []
    if U_site is None or U:
        diag.append(('U', 'U', float(U or 0.0), full))

    def sites(name, spec, kind):
        if isinstance(spec, tuple):
            ss, v = spec; vals = np.zeros(L); vals[list(ss)] = float(v)
        else:
            vals = np.asarray(spec, float); assert vals.shape == (L,), f'{name}: one value per site'
        for v in sorted({float(x) for x in vals if x != 0.0}):
            diag.append((name, kind, v, sum(1 << a for a in range(L) if vals[a] == v)))
    for n, sp in _named(U_site, 'U_site').items():
        sites(n, sp, 'U')
    for n, sp in _named(eps_site, 'eps').items():
        sites(n, sp, 'E')

    def pairs(name, d, kinds):
        d = _pairs(d, L, name)
        for v in sorted({x for x in d.values() if x != 0.0}):
            prs = [pr for pr, x in d.items() if x == v]
            for kind in kinds:
                m = [0]*L
                for a, b in prs:
                    m[a] |= 1 << b
                    if kind == 'X':
                        m[b] |= 1 << a
                diag.append((name, kind, v, tuple(m)))
    for n, d in _named(V_pairs, 'V').items():
        pairs(n, d, ('S', 'X'))
    for n, d in _named(Vud_pairs, 'Vud').items():
        pairs(n, d, ('X',))
    return dict(hops=hops, tns=tns, tcs=tcs, diag=diag, topo=topo, tctopo=tctopo, tcp=tcp, cplx=cplx)


def _hop_tables(L, fams, model, only=None, tcf=()):
    """HA: amplitude per slot, -(t + occ tn) (H's sign), then +t_c per t_c slot; only: one named term (the others read
    as 0)."""
    tn = bool(model['tns']); w = 3 if tn else 1
    off = len(fams)*L*w
    HA = np.zeros(max(off+len(tcf)*L, 1))
    for fi, f in enumerate(fams):
        for a, (b, _) in f.items():
            pr = (min(a, b), max(a, b))
            t = sum(d.get(pr, 0.0) for n, d in model['hops'].items() if only is None or n == only)
            n_ = sum(d.get(pr, 0.0) for n, d in model['tns'].items() if only is None or n == only)
            s = (fi*L+a)*w
            for oc in range(w):
                HA[s+oc] = -(t+oc*n_)
    for fi, f in enumerate(tcf):
        for a, (b, _) in f.items():
            pr = (min(a, b), max(a, b))
            HA[off+fi*L+a] = sum(d.get(pr, 0.0) for n, d in model['tcs'].items() if only is None or n == only)
    return HA


def _hop_tables_c(L, fams, model, tcf=()):
    """Complex model: HA + i HAM, the amplitude of c+_a c_b per slot, -(t + occ tn) (a < b, a the first site of the slot),
    then the spin-flip part of t_c per t_c slot (real, in HA); TPR + i TPI the pair part per t_c slot."""
    tn = bool(model['tns']); w = 3 if tn else 1
    off = len(fams)*L*w
    H = np.zeros(max(off+len(tcf)*L, 1), complex); TP = np.zeros(max(len(tcf)*L, 1), complex)
    for fi, f in enumerate(fams):
        for a, (b, _) in f.items():
            assert a < b, (a, b)
            pr = (a, b)
            t = sum(d.get(pr, 0.0) for d in model['hops'].values())
            n_ = sum(d.get(pr, 0.0) for d in model['tns'].values())
            s = (fi*L+a)*w
            for oc in range(w):
                H[s+oc] = -(t+oc*n_)
    for fi, f in enumerate(tcf):
        for a, (b, _) in f.items():
            assert a < b, (a, b)
            pr = (a, b)
            H[off+fi*L+a] = sum(d.get(pr, 0.0) for d in model['tcs'].values())
            TP[fi*L+a] = sum((model['tcp'][n] if n in model['tcp'] else d).get(pr, 0.0) for n, d in model['tcs'].items())
    return dict(HA=H.real.copy(), HAM=H.imag.copy(), TPR=TP.real.copy(), TPI=TP.imag.copy())


def _check_invariant(L, perms, model):
    """Complex hopping: every group element has to map the amplitude of c+_a c_b onto that of c+_g(a) c_g(b) (term by term);
    a twist that the point operations do not leave alone (twist_stabilizer) breaks this."""
    P = np.asarray(perms, np.int64)
    terms = [(k, n, d) for k in ('hops', 'tns', 'tcp') for n, d in model[k].items()]
    for kind, n, d in terms:
        T = np.zeros((L, L), complex)
        for (a, b), v in d.items():
            T[a, b] += v; T[b, a] += np.conj(v)
        sc = max(1.0, float(np.abs(T).max()))
        for g, p in enumerate(P):
            dev = float(np.abs(T[np.ix_(p, p)]-T).max())
            if dev > 1e-12*sc:
                raise ValueError(f'complex {kind} term {n!r} is not invariant under group element {g} (deviation {dev:.1e}): '
                                 'pass twist= to HubbardSym (it keeps only the point operations that fix the twist) or '
                                 'restrict point_ops')


def _slots(L, fams, tn, tcf=()):
    w = 3 if tn else 1; off = len(fams)*L*w
    return [(fi*L+a)*w+oc for fi, f in enumerate(fams) for a in f for oc in range(w)] + \
        [off+fi*L+a for fi, f in enumerate(tcf) for a in f]


# ------------------------------------------------------------------ engine
class HubbardSym:
    """Lowest levels of one symmetry sector on a square Cluster or lattice LatticeCluster.
    device: 'cpu' (generated C + OpenMP) or 'gpu' (generated CUDA via CuPy)."""

    def __init__(self, cl, bonds, U, nup, ndn, k=(0.0, 0.0), irrep='A1', flip=0, device='cpu', point_ops=None, tab=None,
                 block=256, stored='auto', U_site=None, eps_site=None, V_pairs=None, Vud_pairs=None, tn_bonds=None,
                 tc_bonds=None, allow_su2_breaking=False, tc_pair_bonds=None, twist=None):
        """bonds {(a, b): t} (H = -sum t (c+_a c_b + h.c.)), U uniform.  Further terms (each a dict of named terms or one
        unnamed term; names label term_expectations): U_site (per-site U: L values or (sites, value)), eps_site (on-site
        energies eps_a n_a), V_pairs {(a, b): V} (V n_a n_b, n = n_up + n_dn), Vud_pairs {(a, b): V} (V (n_a,up n_b,dn +
        n_b,up n_a,dn)), tn_bonds {(a, b): tn} (correlated hopping: the hop of spin s on (a, b) has amplitude
        t + tn (n_a,-s + n_b,-s), any bond list), tc_bonds {(a, b): t_c} (pair and spin-flip hopping, module docstring;
        has to equal Vud_pairs unless allow_su2_breaking).  Couplings are run-time values (retune).
        Twist (hubbard_model(..., twist=)): bonds / tn_bonds with complex amplitudes of c+_a c_b and tc_pair_bonds (the pair
        part of t_c, charge 2); twist = (theta_1, theta_2) keeps the point operations preserving the model and records A,
        the operations used (ops) and the physical momentum of the block,
        K_phys = k - (N_up + N_dn) A (the momentum of the boundary-gauge Hamiltonian; with this engine's characters
        chi = exp(-i k . R) a plane wave c+_p has k = p and energy eps(p - A)).  For bipartite cuo2 the staggered Emery gauge
        adds (N mod 2)(pi, pi) to K_phys; irrep characters map as in emery.map_emery_qnum.  For non-bipartite cuo2 this
        shift does not apply. A complex model makes the sector complex.
        twist None or (0, 0): as before."""
        t0 = time.perf_counter()
        L = cl.N
        if L > 32:
            raise ValueError(f'{L} orbitals: at most 32 (one uint32 string per spin)')
        assert flip in (0, 1, -1) and (flip == 0 or nup == ndn), 'spin flip needs N_up = N_dn'
        self.cl, self.L, self.nup, self.ndn, self.k, self.irrep, self.flip, self.device = cl, L, nup, ndn, k, irrep, flip, device
        self.twist = self.A = None; self.K_phys = tuple(float(x) for x in k)
        self._spec = dict(bonds=bonds, U=U, U_site=U_site, eps_site=eps_site, V_pairs=V_pairs, Vud_pairs=Vud_pairs, tn_bonds=tn_bonds,
                          tc_bonds=tc_bonds, allow_su2_breaking=allow_su2_breaking, tc_pair_bonds=tc_pair_bonds)
        self.model = _model(L, **self._spec)
        is_emery = getattr(cl, 'kind', None) == 'cuo2'
        if twist is not None and any(float(x) != 0.0 for x in twist):
            if not isinstance(cl, el.Cluster) and not is_emery:
                raise NotImplementedError('twist: square Cluster or cuo2 LatticeCluster only')
            self.twist = (float(twist[0]), float(twist[1]))
            if is_emery:
                self.A = twist_vector(cl, self.twist)
                stab = []
                for op in cl.point_ops():
                    try:
                        _check_invariant(L, [cl.point_perm(op)], self.model)
                    except ValueError:
                        continue
                    stab.append(op)
            else:
                self.A = twist_vector(cl, self.twist)
                stab = twist_stabilizer(cl, self.A)
            point_ops = stab if point_ops is None else [o for o in point_ops if o in stab]
        if is_emery or self.A is not None:
            # Boundary gauge and Emery's staggered orbital gauge give K = k - N A + (N mod 2)(pi, pi).
            A = self.A if self.A is not None else (0.0, 0.0)
            shift = math.pi*((nup+ndn) % 2) if is_emery and cl.is_bipartite() else 0.0
            self.K_phys = tuple(float((kk-(nup+ndn)*aa+shift) % (2*math.pi)) for kk, aa in zip(k, A))
        if hasattr(cl, 'irrep_table'):                     # edc.lattice.clusters: irreps of the (restricted) little group
            perms, chars, ops = cl.group(k, irrep, allowed=point_ops)
        else:
            ops = [o for o in cl.little_group(k) if o in el.IRREPS[irrep] and (point_ops is None or o in point_ops)]
            perms, chars, ops = cl.group(k, irrep, ops)
        ngr = len(perms)
        assert ngr < 65536
        self.ops = list(ops)
        chars = np.array(chars, complex)
        self._cplx = self.model['cplx']
        if self._cplx and not isinstance(cl, el.Cluster) and not is_emery:
            raise NotImplementedError('complex hopping: square Cluster or cuo2 LatticeCluster only')
        if self._cplx or self.twist is not None:
            _check_invariant(L, perms, self.model); self._perms = perms
        self.real = bool(np.all(np.abs(chars.imag) < 1e-12)) and not self._cplx
        self.group_order = ngr*(2 if flip else 1)
        use_tab = tab if tab is not None else math.comb(L, ndn)*ngr*4 <= 4 << 30
        self.tab = bool(use_tab)
        ckey = (L, nup, ndn, tuple(tuple(p) for p in perms), self.tab)
        use_cache = os.environ.get('EDC_HUB_CACHE', '1') != '0'
        cached = _HUB_CACHE.get(ckey) if use_cache else None
        if cached is not None:
            _HUB_CACHE.move_to_end(ckey)
            self.nq, self.dd = cached['nq'], cached['dd']
            self.host = dict(cached['host'])
            self.host['CHR'] = chars.real.copy()
            self.host['CHI_'] = chars.imag.copy()
        else:
            # byte tables for the action of every element, sign masks
            nch = (L+7)//8
            PT = np.zeros((ngr, nch, 256), np.uint32)
            byte = np.arange(256, dtype=np.int64)
            MSK = np.zeros((ngr, L), np.uint32)
            for g, p in enumerate(perms):
                for c in range(nch):
                    v = np.zeros(256, np.int64)
                    for bi in range(8):
                        a = 8*c+bi
                        if a < L:
                            v |= ((byte >> bi) & 1) << p[a]
                    PT[g, c] = v
                for a in range(L):
                    MSK[g, a] = sum(1 << b for b in range(a+1, L) if p[b] < p[a])
            # species tables
            su = species_strings(L, nup)
            sd = su if nup == ndn else species_strings(L, ndn)
            imgs = np.empty((len(su), ngr), np.int64)
            for g, p in enumerate(perms):
                imgs[:, g] = apply_perm(p, su)
            umin = imgs.min(axis=1); g0 = imgs.argmin(axis=1)
            urep = np.unique(umin)
            repu = np.searchsorted(urep, umin).astype(np.int32)
            stab = [np.flatnonzero(imgs[np.searchsorted(su, r)] == r) for r in urep]
            sp = np.zeros(len(urep)+1, np.int32); sp[1:] = np.cumsum([len(x) for x in stab])
            si = np.concatenate(stab).astype(np.uint16)
            assert np.all(g0[np.searchsorted(su, urep)] == 0)    # a minimum is reached by the identity first
            # parity of g0(u) acting on u itself, one byte per up string
            sga = np.zeros(len(su), np.uint8)
            for g in np.unique(g0):
                sel = np.flatnonzero(g0 == g); S = su[sel]; parity = np.zeros(len(S), np.int64)
                for a in range(L):
                    parity += ((S >> a) & 1)*np.bitwise_count(S & np.int64(MSK[g, a]))
                sga[sel] = (parity & 1).astype(np.uint8)
            _, _, jau, jb, du = edc.lin_tables(L, nup)
            if nup == ndn:
                jad, dd = jau, du
            else:
                _, _, jad, _, dd = edc.lin_tables(L, ndn)
            assert du == len(su) and dd == len(sd)
            self.nq, self.dd = len(urep), dd
            # rank tables of the group action on the second species: APPR[g][rank s] = rank(g s) | sign(g, s) << 31
            if self.tab:
                appr = np.empty((ngr, len(sd)), np.uint32)
                for g, p in enumerate(perms):
                    img = apply_perm(p, sd); parity = np.zeros(len(sd), np.int64)
                    for a in range(L):
                        parity += ((sd >> a) & 1)*np.bitwise_count(sd & np.int64(MSK[g, a]))
                    appr[g] = np.searchsorted(sd, img).astype(np.uint32) | ((parity & 1).astype(np.uint32) << np.uint32(31))
                sis = np.zeros(len(si), np.uint8)
                for qq in range(len(urep)):
                    for pp in range(sp[qq], sp[qq+1]):
                        h = si[pp]; S = int(urep[qq])
                        sis[pp] = sum(bin(S & int(MSK[h, a])).count('1') for a in range(L) if (S >> a) & 1) & 1
            else:
                appr, sis = np.zeros(1, np.uint32), np.zeros(1, np.uint8)
            base_host = dict(PT=PT.ravel(), MSK=MSK.ravel(), JAU=jau, JAD=jad,
                             JB=jb, REPU=repu, G0=g0.astype(np.uint16), UREP=urep.astype(np.uint32), SP=sp, SI=si,
                             DSTR=sd.astype(np.uint32), SGA=sga, APPR=appr.ravel(), SIS=sis)
            if use_cache:
                _HUB_CACHE[ckey] = dict(nq=self.nq, dd=self.dd, host=base_host)
                while len(_HUB_CACHE) > 4:
                    _HUB_CACHE.popitem(last=False)
            self.host = dict(base_host)
            self.host['CHR'] = chars.real.copy()
            self.host['CHI_'] = chars.imag.copy()
        nch = (L+7)//8
        self._ngr, self._nch, self._fs, self._sflip = ngr, nch, (float(flip) if flip else 1.0), (nup*ndn) & 1
        self._nstc = 2*ngr + 1
        self.src = self._make_source()
        self.host.update(self._coupling_tables())
        self.cpu_tables_seconds = time.perf_counter()-t0
        nbits = self.nq*self.dd
        nw = (nbits+63)//64
        if device == 'gpu':
            self._setup_gpu(nbits, nw, block)
        else:
            self._setup_cpu(nbits, nw)
        self._st = None; self.stored_bytes = None; self.nnz = None
        if stored and device == 'cpu':                         # stored connections (CPU): True must fit, 'auto' (the
                                                               # default) stores within the memory budget, else on the fly
            ok = self.build_stored()
            assert ok or stored == 'auto', 'stored connections do not fit in the memory budget'
        self.setup_seconds = time.perf_counter()-t0

    def _make_source(self):
        m = self.model
        self._fams = hop_families({pr: 0.0 for pr in m['topo']})
        self._tcf = hop_families({pr: 0.0 for pr in m['tctopo']})
        self.has_tn = bool(m['tns'])
        self._struct = (tuple(m['topo']), self.has_tn, tuple(m['tctopo']), tuple((n, kd, st) for n, kd, _, st in m['diag']))
        return source(self.L, self.nup, self.ndn, self._fams, m['diag'], self._ngr, self._nch, self.flip != 0, self.real,
                      'cuda' if self.device == 'gpu' else 'c', self._fs, self._sflip, self.tab, tn=self.has_tn, tcf=self._tcf,
                      **(dict(cplx=True) if self.model['cplx'] else {}))

    def _hop_tabs(self, model):
        """The run-time hopping tables of a model with this engine's structure: HA (real), or HA, HAM, TPR, TPI (complex)."""
        if self._cplx:
            return _hop_tables_c(self.L, self._fams, model, tcf=self._tcf)
        return dict(HA=_hop_tables(self.L, self._fams, model, tcf=self._tcf))

    def _coupling_tables(self):
        """CPL, HA, HAI for the current model; also the distinct |amplitudes| of the stored codes (zero included)."""
        hop = self._hop_tabs(self.model); HA = hop['HA']
        sl = _slots(self.L, self._fams, self.has_tn, self._tcf)
        self._amps = sorted({abs(float(HA[s])) for s in sl})
        HAI = np.zeros(len(HA), np.uint16)
        for s in sl:
            HAI[s] = self._amps.index(abs(float(HA[s])))
        CPL = np.array([v for _, _, v, _ in self.model['diag']] or [0.0], np.float64)
        return dict(CPL=CPL, HAI=HAI, **hop)

    def terms(self):
        """Names of the model's terms (hopping first, then diagonal), as returned by term_expectations."""
        m = self.model; names = list(m['hops'])+list(m['tns'])+list(m['tcs'])
        for n, _, _, _ in m['diag']:
            if n not in names:
                names.append(n)
        return names

    def retune(self, **kw):
        """New coupling values (keywords of the constructor: bonds, U, U_site, eps_site, V_pairs, Vud_pairs, tn_bonds,
        tc_bonds, allow_su2_breaking, tc_pair_bonds) on the same basis (a complex model stays complex, a real one real).  If the structure (bond pairs, diagonal classes, tn or not, t_c
        pairs) is unchanged only the run-time tables change; otherwise the product is generated and compiled again.
        Stored connections: kept when the hopping did not change; with coefficient codes, only the small value table VT
        is recomputed when every slot keeps its amplitude index and sign; otherwise rebuilt.  Returns True when a new
        product was compiled."""
        bad = set(kw)-set(self._spec)
        assert not bad, f'retune: unknown {bad}'
        old_struct, old_ha, old_hai = self._struct, self.host['HA'].copy(), self.host['HAI'].copy()
        hopn = [nm for nm in ('HA', 'HAM', 'TPR', 'TPI') if nm in self.host]
        old_hop = {nm: self.host[nm].copy() for nm in hopn}
        old_spec = dict(self._spec)
        self._spec.update(kw)
        model = _model(self.L, **self._spec)
        if model['cplx'] != self._cplx:
            self._spec = old_spec
            raise ValueError('retune: the model would change between real and complex hopping; build a new engine')
        if self._cplx or self.twist is not None:
            try:
                _check_invariant(self.L, self._perms, model)
            except ValueError:
                self._spec = old_spec; raise
        self.model = model
        src = self._make_source()
        new = src != self.src
        tabs = self._coupling_tables()
        if new:
            self.src = src
            self.host.update(tabs)
            if self.device == 'gpu':
                import cupy as cp
                self.mod = cp.RawModule(code=self.src, options=('-std=c++17',))
                for nm in tabs:
                    self.dev[nm] = cp.asarray(tabs[nm])
                self._bind_gpu(); self.kern = self.mod.get_function('mv')
            else:
                self.lib, dt, _ = edc.compile_source(self.src, 'hubsym'); self.compile_seconds += dt
                self.arrs.update(tabs); self._bind_cpu()
        else:
            self._set_tables(tabs)
        if self._st is not None and (new or any(not np.array_equal(old_hop[nm], self.host[nm]) for nm in hopn)):
            ha, hai = self.host['HA'], self.host['HAI']
            if (not new and len(self._st) == 4 and self._codes_ok() and np.array_equal(old_hai, hai)
                    and np.array_equal(np.signbit(old_ha), np.signbit(ha)) and np.array_equal(old_ha == 0.0, ha == 0.0)):
                self._st = self._st[:3]+(self._code_table(),); self.stored_vt_only = True
            else:
                self._st = None; self.build_stored(budget=1e30); self.stored_vt_only = False
        return new

    def _set_tables(self, tabs):
        for nm, a in tabs.items():
            self.host[nm][...] = a
            if self.device == 'gpu':
                self.dev[nm][...] = self.xp.asarray(a)
            else:
                self.arrs[nm][...] = a
        if self.device != 'gpu':
            self._bind_cpu()

    def _mv_fly(self, x, y):
        """The product on the fly (never the stored table): reads the current run-time couplings."""
        self._ensure_bound()
        if self.device == 'gpu':
            self.kern((self.grid,), (self.block,), (x, y, np.int64(self.dim), np.int32(0)))
        else:
            self.lib.mv(x.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(self.dim), ctypes.c_int(0))
        return y

    def _diag_counts(self, psi):
        """sum_i |psi_i|^2 count_k(i) for every diagonal class k (generated C / CUDA)."""
        K = len(self.model['diag']); self._ensure_bound()
        cplx = 0 if self.real else 1
        if K == 0:
            return np.zeros(0)
        if self.device == 'gpu':
            cp = self.xp; w = cp.empty(self.dim, cp.float64); f = self.mod.get_function('dterm'); out = []
            xv = psi.view(cp.float64)
            for k in range(K):
                f((self.grid,), (self.block,), (np.int32(k), xv, w, np.int64(self.dim), np.int32(cplx))); out.append(float(w.sum()))
            return np.array(out)
        out = np.zeros(K); xv = np.ascontiguousarray(psi).view(np.float64)
        self.lib.dterms(xv.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(self.dim), ctypes.c_int(cplx))
        return out

    def term_expectations(self, psi):
        return term_expectations(self, psi)

    # -------------------------------------------------- GPU
    def _bind_gpu(self):
        import cupy as cp
        for nm, a in self.dev.items():
            gp = self.mod.get_global(nm)
            gp.copy_from_host(np.array([a.data.ptr], np.uint64).ctypes.data, 8)
        gp = self.mod.get_global('DD'); gp.copy_from_host(np.array([self.dd], np.int64).ctypes.data, 8)
        _BOUND[self._bind_key()] = id(self)

    def _setup_gpu(self, nbits, nw, block):
        import cupy as cp
        self.xp = cp
        self.mod = cp.RawModule(code=self.src, options=('-std=c++17',))
        self.dev = {nm: cp.asarray(a) for nm, a in self.host.items()}
        self.dev['BITS'] = cp.zeros(1, cp.uint64); self.dev['RANK'] = cp.zeros(1, cp.uint64)
        self.dev['STU'] = cp.zeros(1, cp.uint32); self.dev['STD'] = cp.zeros(1, cp.uint32)
        bits = cp.empty(nw, cp.uint64)
        self._bind_gpu()
        self.mod.get_function('rep_bits')(((nw+block-1)//block,), (block,), (bits, np.int64(nw), np.int64(nbits)))
        cnt = cp.zeros(nw, cp.uint64)
        cnt[:] = cp.asarray(_popcount64(bits))
        incl = cp.cumsum(cnt)
        self.dim = n = int(incl[-1]) if nw else 0
        rank = incl-cnt; del incl, cnt
        stu, std = cp.empty(max(n, 1), cp.uint32), cp.empty(max(n, 1), cp.uint32)
        self.dev.update(BITS=bits, RANK=rank)
        self._bind_gpu()
        self.mod.get_function('make_reps')(((nw+block-1)//block,), (block,), (stu, std, np.int64(nw)))
        self.dev.update(STU=stu, STD=std)
        self._bind_gpu()
        self.kern = self.mod.get_function('mv')
        self.block, self.grid = block, (max(n, 1)+block-1)//block
        cp.cuda.Stream.null.synchronize()
        self.device_gib = sum(a.nbytes for a in self.dev.values())/2**30

    # -------------------------------------------------- CPU
    def _setup_cpu(self, nbits, nw):
        self.xp = np
        lib, self.compile_seconds, _ = edc.compile_source(self.src, 'hubsym')
        self.lib = lib
        self.arrs = dict(self.host)
        self.arrs.update(BITS=np.zeros(1, np.uint64), RANK=np.zeros(1, np.uint64), STU=np.zeros(1, np.uint32),
                         STD=np.zeros(1, np.uint32))
        bits = np.zeros(nw, np.uint64)
        self._bind_cpu()
        lib.rep_bits(bits.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(nw), ctypes.c_int64(nbits))
        cnt = _popcount64(bits).astype(np.uint64)
        incl = np.cumsum(cnt)
        self.dim = n = int(incl[-1]) if nw else 0
        rank = (incl-cnt).astype(np.uint64)
        self.arrs.update(BITS=bits, RANK=rank)
        stu, std = np.zeros(max(n, 1), np.uint32), np.zeros(max(n, 1), np.uint32)
        stab = np.zeros(max(n, 1), np.uint16)
        self._bind_cpu()
        lib.make_reps_stab(stu.ctypes.data_as(ctypes.c_void_p), std.ctypes.data_as(ctypes.c_void_p),
                           stab.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(nw))
        self.arrs.update(STU=stu, STD=std)
        self._stab = stab
        self._bind_cpu()
        for nm in ('BITS', 'RANK', 'STU', 'STD', 'APPR'):
            edc.advise_hugepage(self.arrs[nm])
        edc.advise_hugepage(self._stab)
        self.device_gib = sum(a.nbytes for a in self.arrs.values())/2**30

    def _bind_cpu(self):
        order = ['PT', 'MSK', 'CHR', 'CHI_', 'JAU', 'JAD', 'JB', 'REPU', 'G0', 'UREP', 'SP', 'SI', 'DSTR', 'BITS', 'RANK', 'STU', 'STD', 'SGA',
                 'APPR', 'SIS', 'CPL', 'HA', 'HAI'] + (['HAM', 'TPR', 'TPI'] if self._cplx else [])
        self.arrs = {k: np.ascontiguousarray(v) for k, v in self.arrs.items()}
        ptrs = (ctypes.c_void_p*len(order))(*[self.arrs[k].ctypes.data for k in order])
        self._ptrs = ptrs
        self.lib.bind(ptrs, ctypes.c_longlong(self.dd))
        if hasattr(self.lib, 'bind_stab'):
            st = getattr(self, '_stab', None)
            self.lib.bind_stab(st.ctypes.data_as(ctypes.c_void_p) if st is not None else 0)
        _BOUND[('cpu', self.lib._name)] = id(self)

    # -------------------------------------------------- stored connections (CPU)
    def build_stored(self, budget=None):
        """Store every connection (column, coefficient) of every row once; the product then reads the table instead of
        searching representatives.  Same terms in the same order as the on-the-fly product, so the results are the
        same bits.  Returns False (nothing stored) when the table would exceed `budget` bytes, by default half of the
        job's memory (edc.host_memory()) less three vectors."""
        assert self.device == 'cpu'
        self._ensure_bound()
        n = self.dim; vs = 8 if self.real else 16
        assert n < (1 << 32)
        cnt = np.empty(max(n, 1), np.int64)
        self.lib.scnt(cnt.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(n))
        RP = np.zeros(n+1, np.uint64); edc.interleave(RP); RP[1:] = np.cumsum(cnt[:n]); del cnt
        nnz = int(RP[-1])
        codes = self._codes_ok() and os.environ.get('EDC_HUB_CODES', '1') != '0'
        need = nnz*(4+(2 if codes else vs)) + (n+1)*8
        if budget is None:
            budget = 0.5*edc.host_memory() - 3*n*vs
        if need > budget:
            return False
        if codes:                                              # 2-byte coefficient codes into a small table
            JJ = np.empty(max(nnz, 1), np.uint32); MM = np.empty(max(nnz, 1), np.uint16)
            edc.interleave(JJ); edc.interleave(MM)
            self.lib.sfill16(RP.ctypes.data_as(ctypes.c_void_p), JJ.ctypes.data_as(ctypes.c_void_p), MM.ctypes.data_as(ctypes.c_void_p),
                             ctypes.c_int64(n))
            for a in (JJ, MM):
                edc.advise_hugepage(a)
            self._st = (RP, JJ, MM, self._code_table()); self.stored_bytes = need; self.nnz = nnz
            return True
        JJ = np.empty(max(nnz, 1), np.uint32); VV = np.empty(max(nnz, 1), np.float64 if self.real else np.complex128)
        edc.interleave(JJ); edc.interleave(VV)                 # before the fill: pages spread over the NUMA nodes
        self.lib.sfill(RP.ctypes.data_as(ctypes.c_void_p), JJ.ctypes.data_as(ctypes.c_void_p), VV.ctypes.data_as(ctypes.c_void_p),
                       ctypes.c_int64(n))
        for a in (JJ, VV):
            edc.advise_hugepage(a)
        self._st = (RP, JJ, VV); self.stored_bytes = need; self.nnz = nnz
        return True

    def _codes_ok(self):
        """Coefficient codes are exact when the sector is real and every character is +-1 (then each coefficient is
        +-|t| sqrt(stabiliser size)) and the codes fit in 16 bits."""
        chr_ = np.asarray(self.host['CHR'])
        return (self.real and bool(np.all((chr_ == 1.0) | (chr_ == -1.0))) and hasattr(self.lib, 'smv16')
                and 2*len(self._amps)*self._nstc <= _CODE_LIMIT)

    def _code_table(self):
        """VT[code] for code = ((|t| index * NSTC + st) << 1) | sign: the same double the on-the-fly product forms,
        (|t| * sqrt(st)) with the sign of the term (sqrt of an integer and a product: correctly rounded in C and here)."""
        VT = np.zeros(2*len(self._amps)*self._nstc)
        for ia, t in enumerate(self._amps):
            for st in range(1, self._nstc):
                v = t*float(repr(math.sqrt(st)) if st < 1024 else math.sqrt(float(st)))
                c = (ia*self._nstc + st) << 1
                VT[c], VT[c | 1] = v, -v
        return VT

    # -------------------------------------------------- products and Lanczos
    def _ensure_bound(self):
        key = self._bind_key()
        if _BOUND.get(key) != id(self):
            self._bind_gpu() if self.device == 'gpu' else self._bind_cpu()

    def _bind_key(self):
        return ('gpu', int(self.mod.get_global('ST' if 'ST' in self.dev else 'STU').ptr)) if self.device == 'gpu' else ('cpu', self.lib._name)

    def matvec(self, x, y, accumulate=False):
        self._ensure_bound()
        if self.device == 'gpu':
            self.kern((self.grid,), (self.block,), (x, y, np.int64(self.dim), np.int32(1 if accumulate else 0)))
        elif self._st is not None:
            P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
            if len(self._st) == 4:
                RP, JJ, MM, VT = self._st
                self.lib.smv16(P(x), P(y), ctypes.c_int64(self.dim), ctypes.c_int(1 if accumulate else 0), P(RP), P(JJ), P(MM), P(VT))
            else:
                RP, JJ, VV = self._st
                self.lib.smv(P(x), P(y), ctypes.c_int64(self.dim), ctypes.c_int(1 if accumulate else 0), P(RP), P(JJ), P(VV))
        else:
            self.lib.mv(x.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(self.dim),
                        ctypes.c_int(1 if accumulate else 0))
        return y

    def time_matvec(self, reps=3):
        xp = self.xp
        dt = np.float64 if self.real else np.complex128
        x = xp.asarray(np.random.default_rng(0).standard_normal(self.dim).astype(dt)); y = xp.empty_like(x)
        best = np.inf
        for _ in range(reps+1):
            if xp is not np:
                xp.cuda.Stream.null.synchronize()
            t = time.perf_counter(); self.matvec(x, y)
            if xp is not np:
                xp.cuda.Stream.null.synchronize()
            best = min(best, time.perf_counter()-t)
        return best

    def ground_energy(self, tol=1e-12, maxit=1000, seed=42, nev=1, stable=3):
        return lanczos(self, tol, maxit, seed, nev, stable)


def term_expectations(eng, psi):
    """<psi|H_term|psi> / <psi|psi> for every named term of a HubbardSym engine ({name: value}), plus 'sum' (of the
    terms) and 'H' (<psi|H|psi> / <psi|psi> from the engine's product, stored or not).  Diagonal terms: summed in the
    generated code; hopping terms: one on-the-fly product each with only that term switched on (run-time tables)."""
    xp = eng.xp
    dot = (lambda a, b: float(xp.vdot(a, b).real))
    nrm = dot(psi, psi)
    out = {n: 0.0 for n in eng.terms()}
    for (n, _, g, _), c in zip(eng.model['diag'], eng._diag_counts(psi)):
        out[n] += g*c/nrm
    keep = {nm: eng.host[nm].copy() for nm in ('CPL', 'HA', 'HAI', 'HAM', 'TPR', 'TPI') if nm in eng.host}
    y = xp.empty_like(psi)
    try:
        m = eng.model
        for n in list(m['hops'])+list(m['tns'])+list(m['tcs']):
            tabs = dict(keep); tabs['CPL'] = np.zeros_like(keep['CPL'])
            one = {kd: {k: (d if k == n else {}) for k, d in m[kd].items()} for kd in ('hops', 'tns', 'tcs', 'tcp')}
            tabs.update(eng._hop_tabs(dict(m, **one)))
            eng._set_tables(tabs); eng._mv_fly(psi, y)
            out[n] += dot(psi, y)/nrm
    finally:
        eng._set_tables(keep)
    out['sum'] = sum(out[n] for n in eng.terms())
    eng.matvec(psi, y); out['H'] = dot(psi, y)/nrm
    return out


def _popcount64(a):
    a = a.astype(np.uint64) if hasattr(a, 'astype') else a
    xp = __import__('cupy') if type(a).__module__.startswith('cupy') else np
    v = a.copy()
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint64)


_DOT32 = None


def _vec_ops(xp, real, fp32=False):
    """In-place AXPY and dot products without full-size temporaries (CuPy's vdot copies a conjugated complex
    vector; numpy's a -= c*b allocates c*b).  fp32: single-precision vectors, dot products accumulated in double
    (only the real part of <a|b> is returned for complex vectors)."""
    global _DOT32
    if fp32:
        if xp is np:
            from scipy.linalg import blas
            ax = blas.saxpy if real else blas.caxpy
            def axpy(a, x, y):
                ax(x, y, a=a)
            def dot(a, b):
                fa, fb = a.view(np.float32), b.view(np.float32)
                return float(sum(np.dot(fa[i:i+1 << 22].astype(np.float64), fb[i:i+1 << 22].astype(np.float64))
                                 for i in range(0, fa.size, 1 << 22)))
            return axpy, dot
        import cupy as cp
        if _DOT32 is None:
            # two stages: each thread sums 1024 products in double (a warp reads 32 neighbouring entries per step), then the
            # partial sums are added.  A library reduction to one number runs on a single block of 512 threads.
            _DOT32 = cp.RawKernel(r'''
extern "C" __global__ void dot32(const float* __restrict__ x, const float* __restrict__ y, double* __restrict__ part, long long n) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; long long f = (t >> 5) * 32768 + (t & 31); double s = 0.0;
    for (int k = 0; k < 1024 && f < n; k++, f += 32) s += (double)x[f] * (double)y[f];
    part[t] = s;
}''', 'dot32')
        kr = cp.ElementwiseKernel('float32 x, float64 a', 'float32 y', 'y = (float)((double)y + a * (double)x)', 'axpy32')
        kc = cp.ElementwiseKernel('complex64 x, float32 a', 'complex64 y', 'y = y + a * x', 'axpy64c')
        def axpy(a, x, y):
            (kr(x, a, y) if real else kc(x, np.float32(a), y))
        def dot(a, b):
            fa, fb = a.view(cp.float32), b.view(cp.float32); nt = ((fa.size+32767)//32768)*32
            part = cp.empty(((nt+255)//256)*256, cp.float64)
            _DOT32((part.size//256,), (256,), (fa, fb, part, np.int64(fa.size)))
            return float(part.sum())
        return axpy, dot
    if xp is np:
        from scipy.linalg import blas
        ax = blas.daxpy if real else blas.zaxpy
        def axpy(a, x, y):                                    # y += a x
            ax(x, y, a=a)
        dot = (lambda a, b: float(np.dot(a, b))) if real else (lambda a, b: complex(np.vdot(a, b)))
        return axpy, dot
    import cupy as cp
    from edc.ed.gpu import _dotc
    k = cp.ElementwiseKernel('T x, float64 a', 'T y', 'y = y + a * x', 'hubsym_axpy')
    def axpy(a, x, y):
        k(x, a, y)
    from edc.ed.gpu import _ddot
    dot = _ddot if real else (lambda a, b: complex(_dotc(a, b)))
    return axpy, dot


def _random_vector(xp, n, real, seed, fp32=False):
    dt = (np.float32 if real else np.complex64) if fp32 else (np.float64 if real else np.complex128)
    v = xp.empty(n, dt)
    if xp is np:
        edc.interleave(v)                                     # before the single-threaded fill below
    rng = (np.random.default_rng(seed) if xp is np else xp.random.default_rng(seed))
    ch = 1 << 26
    for i in range(0, n, ch):                                # in chunks: no host- or device-sized temporaries
        c = min(ch, n-i)
        v[i:i+c] = rng.standard_normal(c) if real else rng.standard_normal(c)+1j*rng.standard_normal(c)
    return v


class _HostRitzSums:
    """Host sums of a replay.  stage (default): v copied once per step into a pinned vector by the caller, added into the sums by
    worker threads during the next product.  stream: one reader of v on its own stream, two pinned chunks; the product can read v
    until wait() returns."""
    def __init__(self, xp, sums, overlap, stats):
        from concurrent.futures import ThreadPoolExecutor
        self.xp = xp; self.sums = sums; self.stats = stats; self.chunk = stats['chunk_elements']; self.device = xp.cuda.Device().id
        self.mem = [xp.cuda.alloc_pinned_memory(self.chunk*sums[0].dtype.itemsize) for _ in range(2)]
        sub = int(stats.get('subblock', 1 << 20)); self.threads = int(stats.get('acc_threads', 1))
        self.buf = [np.frombuffer(m, sums[0].dtype, self.chunk) for m in self.mem]; self.tmps = [np.empty(min(sub, self.chunk), sums[0].dtype) for _ in range(self.threads)]
        self.tmp = self.tmps[0]
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='edc-ritz-host') if overlap else None
        self.accpool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix='edc-ritz-acc') if self.threads > 1 else None
        self.trace = stats.get('trace'); self.future = None; self.stream = None   # trace (a list in _stats): per-step timestamps for profiling
        self.raw = bool(stats.get('raw_copy', False))
        self.fast = bool(stats.get('fast_events', False)); self.events = None
        # host_mode 'stage' (default): the main thread copies v into one pinned staging vector while the card is idle (right after
        # the step's reductions), worker threads only add it into the sums during the next product.  'stream': the worker copies
        # chunks on its own stream during the product; a test run: every CUDA call of that thread then waited for the product's
        # kernels (6.8 s of a 7.5 s product), so the sums finished 2 s after it (the 471.5 s of a test run).
        self.mode = stats.get('host_mode', 'stage') if overlap else 'stream'; self.acc_jobs = []; self.stage = None
        if self.mode == 'stage':
            n = sums[0].size; self.stage_mem = xp.cuda.alloc_pinned_memory(n*sums[0].dtype.itemsize); self.stage = np.frombuffer(self.stage_mem, sums[0].dtype, n)
            if self.accpool is None:                           # the sums are only host arithmetic now: spread them over a few cores
                self.threads = int(stats.get('acc_threads', 4)); self.tmps = [np.empty(min(sub, n), sums[0].dtype) for _ in range(self.threads)]
                self.accpool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix='edc-ritz-acc')
            stats.update(host_mode='stage', acc_threads=self.threads, stage_bytes=int(n*sums[0].dtype.itemsize))

    def _acc_range(self, h, start, coef, a0, a1, tmp):
        for a in range(a0, a1, tmp.size):                     # ufuncs release the GIL; no vector-sized arithmetic temporaries
            b = min(a1, a+tmp.size); t = tmp[:b-a]
            for c, psi in zip(coef, self.sums):
                np.multiply(h[a:b], float(c), out=t); np.add(psi[start+a:start+b], t, out=psi[start+a:start+b])

    def accumulate(self, h, start, coef):
        if self.accpool is None:
            return self._acc_range(h, start, coef, 0, h.size, self.tmp)
        n = h.size; k = self.threads; step = -(-n//k)
        jobs = [self.accpool.submit(self._acc_range, h, start, coef, i*step, min(n, (i+1)*step), self.tmps[i]) for i in range(k) if i*step < n]
        for j in jobs:
            j.result()

    def copy(self, v, ready, coef):
        xp = self.xp; P = time.perf_counter
        with xp.cuda.Device(self.device):
            if self.stream is None:
                self.stream = xp.cuda.Stream(non_blocking=True)
                if self.fast:                                 # reused, without timing: no event creation or elapsed-time query per chunk
                    self.events = [xp.cuda.Event(disable_timing=True) for _ in range(2)]
            stream = self.stream; pending = None
            tr = None if self.trace is None else dict(start=P(), wait_event=0.0, events=0.0, issue=0.0, sync=0.0, elapsed=0.0, acc=0.0, acc_cpu=0.0, chunks=0)
            try:
                with stream:
                    t0 = P(); stream.wait_event(ready)
                    if tr is not None:
                        tr['wait_event'] += P()-t0
                    for i, a in enumerate(range(0, v.size, self.chunk)):
                        b = min(v.size, a+self.chunk); h = self.buf[i % 2][:b-a]
                        t0 = P()
                        if self.fast:
                            begin = None
                        else:
                            begin = xp.cuda.Event(); begin.record(stream)
                        t1 = P()
                        if self.raw:                                  # the runtime call itself: enqueue only, never a host-side wait
                            xp.cuda.runtime.memcpyAsync(h.ctypes.data, v.data.ptr + a*v.itemsize, (b-a)*v.itemsize, xp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
                        else:
                            v[a:b].get(out=h, stream=stream, blocking=False)
                        t2 = P()
                        if self.fast:
                            done = self.events[i % 2]; done.record(stream)
                        else:
                            done = xp.cuda.Event(); done.record(stream)
                        t3 = P()
                        if tr is not None:
                            tr['events'] += (t1-t0)+(t3-t2); tr['issue'] += t2-t1
                        if pending is not None:
                            self._finish(pending, coef, tr)
                        pending = h, a, begin, done
                    if pending is not None:
                        self._finish(pending, coef, tr)
                if tr is not None:
                    tr['end'] = P(); self.trace.append(tr)
            finally:
                stream.synchronize()                       # also drain DMA when accumulation raises, before v or pinned memory can be freed
                pending = None

    def _finish(self, pending, coef, tr):
        """Wait for one chunk's copy and add it into every sum."""
        P = time.perf_counter; h, start, first, event = pending
        t0 = P(); event.synchronize(); t1 = P()
        if first is not None:
            self.stats['seconds_copy'] += self.xp.cuda.get_elapsed_time(first, event)*1e-3
        t2 = P(); c0 = time.thread_time(); self.accumulate(h, start, coef); t3 = P(); self.stats['seconds_accumulate'] += t3-t2
        if tr is not None:
            tr['sync'] += t1-t0; tr['elapsed'] += t2-t1; tr['acc'] += t3-t2; tr['acc_cpu'] += time.thread_time()-c0; tr['chunks'] += 1

    def _drain(self):
        t = time.perf_counter()
        try:
            for j in self.acc_jobs:
                j.result()
        finally:
            self.acc_jobs = []; dt = time.perf_counter()-t; self.stats['seconds_wait'] += dt
        return dt

    def submit(self, v, coef):
        if self.mode == 'stage':                               # main thread, card idle: wait for the last sums, copy v, start the next sums
            t0 = time.perf_counter(); dw = self._drain(); t1 = time.perf_counter()
            v.get(out=self.stage); t2 = time.perf_counter(); self.stats['seconds_copy'] += t2-t1
            n = self.stage.size; k = self.threads; step = -(-n//k)
            self.acc_jobs = [self.accpool.submit(self._acc_range, self.stage, 0, coef, i*step, min(n, (i+1)*step), self.tmps[i]) for i in range(k) if i*step < n]
            if self.trace is not None:
                self.trace.append(dict(submit=t0, drain=dw, copy=t2-t1))
            return
        if self.trace is not None:
            self.trace.append(dict(submit=time.perf_counter()))
        ready = self.xp.cuda.Event(); ready.record(self.xp.cuda.get_current_stream())
        if self.pool is None:
            self.copy(v, ready, coef)
        else:
            self.future = self.pool.submit(self.copy, v, ready, coef)

    def wait(self, final=False):
        if self.mode == 'stage':                               # v was copied in submit(): it may be overwritten now; the sums are needed only at the end
            if final:
                self._drain()
            return
        if self.future is not None:
            t = time.perf_counter()
            try:
                self.future.result()
            finally:
                self.stats['seconds_wait'] += time.perf_counter()-t; self.future = None
                if self.trace is not None:
                    self.trace.append(dict(wait_start=t, wait_end=time.perf_counter()))

    def close(self):
        try:
            self.wait(final=True)
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            if self.accpool is not None:
                self.accpool.shutdown(wait=True)
            self.buf.clear(); self.mem.clear(); self.tmp = None; self.tmps = []; self.stage = None; self.stage_mem = None


def _replay_columns(eng, coef, v, u, axpy, dot, scale2, host, overlap, stats):
    xp = eng.xp; host = host and xp is not np; sums = [(np if host else xp).zeros(eng.dim, v.dtype) for _ in range(coef.shape[1])]
    stats.update(steps=0, seconds_wait=0.0, seconds_copy=0.0, seconds_accumulate=0.0, chunk_elements=min(int(stats.get('chunk', 1 << 23)), eng.dim))
    worker = _HostRitzSums(xp, sums, overlap, stats) if host else None
    try:
        for it, row in enumerate(coef):
            if worker is not None:
                worker.submit(v, row)
            else:
                for c, psi in zip(row, sums):
                    axpy(float(c), v, psi)
            stats['steps'] = it+1
            if it+1 == len(coef):
                if worker is not None:
                    worker.wait(final=True)
                return sums
            eng.matvec(v, u, accumulate=True); al = dot(v, u).real; axpy(-al, v, u); be = math.sqrt(dot(u, u).real)
            if worker is not None:
                worker.wait()                               # the product only reads v; scale2 below is its first writer
            if scale2 is not None:
                scale2(u, 1.0/be, v, -be)
            else:
                u *= 1.0/be; v *= -be
            v, u = u, v
    finally:
        if worker is not None:
            worker.close()


def lanczos(eng, tol=1e-12, maxit=1000, seed=42, nev=1, stable=3, small=400, _coef=None, v0=None, keep=False, rtol=None, etol=None, _host=False, _overlap=True, _stats=None, residual_atol=None, iteration_times=None):
    """Lanczos with two vectors (Paige form, matvec accumulates into u):  u <- u + H v;  alpha = <v|u>;
    u <- u - alpha v;  beta = |u|;  (v, u) <- (u / beta, -beta v).  The lowest level (nev = 1) or the lowest nev
    distinct levels; stops when they change by less than tol for `stable` consecutive steps.  Sectors up to `small`
    states are diagonalised densely.  The run is recorded in eng._lanczos (coefficients and seed, or the dense lowest
    vector) for ground_state_vector; with _coef (Ritz coefficients) the same run is replayed and sum_k c_k v_k returned.
    A 2-D _coef returns one vector per column from one replay; GPU _host sums live on the host, with copies and ufunc
    accumulation overlapped with products unless _overlap=False.  _stats receives replay steps and worker timings.
    v0: start vector (e.g. the ground state of a nearby parameter point) instead of a random one.
    keep: also keep the Lanczos vectors and form the lowest Ritz vector at the end (no replay; memory m vectors).  An
    integer keeps at most that many; a longer run drops them and ground_state_vector replays it.
    rtol (nev = 1): also require the residual of the lowest Ritz pair, beta_m |s_m| (last component of the lowest
    eigenvector of the tridiagonal matrix), below rtol max(1, |E|).  The energy criterion alone stops too early when
    the next level of the sector is close: the energy then moves by less than tol per step long before the vector
    is converged (seen once: residual 5e-6 with a gap of 1e-3).
    residual_atol (nev = 1): additional absolute projected residual threshold in energy units.
    Check the true residual independently after reconstruction. iteration_times is an optional list
    receiving wall seconds per Krylov update through the stopping test (excludes reconstruction).
    etol (nev = 1): also require the energy-error estimate 2 r^2 / (theta_1 - theta_0) of that pair below
    etol max(1, |E|) (r the residual above, theta the two lowest Ritz values): the same condition as rtol, but only as
    strict as the gap of the sector demands."""
    from scipy.linalg import eigvalsh_tridiagonal
    if residual_atol is not None and (nev != 1 or not math.isfinite(residual_atol) or residual_atol <= 0):
        raise ValueError('residual_atol requires nev=1 and a finite positive threshold')
    xp, n = eng.xp, eng.dim
    fp32 = getattr(eng, 'fp32', False)
    dt = (np.float32 if eng.real else np.complex64) if fp32 else (np.float64 if eng.real else np.complex128)
    t0 = time.perf_counter()
    if n == 0:
        return None, 0, 0.0
    columns = _coef is not None and np.ndim(_coef) == 2
    if columns and (len(_coef) == 0 or _coef.shape[1] == 0 or maxit < len(_coef)):
        raise ValueError('2-D replay needs nonempty coefficients and maxit >= their number of rows')
    if n <= small and not columns and not getattr(eng, 'antiunitary', False) and not hasattr(eng, 'global_dim'):  # distributed unit vectors need a global basis
        H = np.zeros((n, n), dt); x = xp.zeros(n, dt); y = xp.empty(n, dt)
        for c in range(n):
            x[:] = 0; x[c] = 1; eng.matvec(x, y); H[:, c] = y.get() if xp is not np else y
        w, V = np.linalg.eigh((H+H.conj().T)/2)
        eng._lanczos = dict(dense=V[:, 0].copy())
        return (float(w[0]) if nev == 1 else _distinct(w, nev, 3e-6 if fp32 else 1e-9)), n, time.perf_counter()-t0
    axpy, dot = _vec_ops(xp, eng.real, fp32)
    dot = getattr(eng, 'dot', dot)
    v = xp.array(v0, dtype=dt, copy=True) if v0 is not None else (eng.random_vector(seed, fp32) if hasattr(eng, 'random_vector') else _random_vector(xp, n, eng.real, seed, fp32))
    if hasattr(eng, 'project'):
        eng.project(v)                                        # engines whose vectors live in a subspace of the stored numbers
    v *= 1.0/math.sqrt(dot(v, v).real)
    u = xp.zeros(n, dt)
    if xp is np:
        edc.interleave(u)
    scale2 = None
    if xp is np and hasattr(eng, 'lib'):       # threaded loops from the generated library
        lib, m = eng.lib, n*(1 if eng.real else 2)
        P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        if not fp32 and hasattr(lib, 'vdot_re'):
            lib.vdot_re.restype = ctypes.c_double
            dot = getattr(eng, 'dot', lambda a, b: lib.vdot_re(P(a), P(b), ctypes.c_int64(m)))
            axpy = lambda c, x, y: lib.axpy(ctypes.c_double(c), P(x), P(y), ctypes.c_int64(m))
            scale2 = lambda a, ca, b, cb: lib.scale2(P(a), ctypes.c_double(ca), P(b), ctypes.c_double(cb), ctypes.c_int64(m))
        elif fp32 and hasattr(lib, 'vdot_re_f32'):
            lib.vdot_re_f32.restype = ctypes.c_double
            dot = getattr(eng, 'dot', lambda a, b: lib.vdot_re_f32(P(a), P(b), ctypes.c_int64(m)))
            axpy = lambda c, x, y: lib.axpy_f32(ctypes.c_double(c), P(x), P(y), ctypes.c_int64(m))
            scale2 = lambda a, ca, b, cb: lib.scale2_f32(P(a), ctypes.c_double(ca), P(b), ctypes.c_double(cb), ctypes.c_int64(m))
    A, B = [], []; e_old = None; hits = 0
    if columns:
        return _replay_columns(eng, _coef, v, u, axpy, dot, scale2, _host, _overlap, _stats if _stats is not None else {})
    if _coef is not None:
        _host = _host and xp is not np                        # GPU: the sum is kept in host memory, the device holds v and u only
        psi = np.zeros(n, dt) if _host else xp.zeros(n, dt)
        if _host:                                             # pieces cross the bus through one page-locked buffer
            hch = 1 << 26; haxpy = _vec_ops(np, eng.real, fp32)[0]
            try:
                hmem = xp.cuda.alloc_pinned_memory(hch*np.dtype(dt).itemsize); hbuf = np.frombuffer(hmem, dt, hch)
            except Exception:
                hbuf = np.empty(hch, dt)
    kept = [] if keep else None
    kmax = None if keep is True else int(keep or 0)
    for it in range(1, maxit+1):
        if iteration_times is not None:
            tick = time.perf_counter()
        if kept is not None and kmax is not None and len(kept) >= kmax:
            kept = None                                       # too long to keep: the vector comes from a replay
        if kept is not None:
            kept.append(v.copy())
        if _coef is not None:
            if _host:
                for a0 in range(0, n, hch):
                    c = min(hch, n-a0); v[a0:a0+c].get(out=hbuf[:c]); haxpy(float(_coef[it-1]), hbuf[:c], psi[a0:a0+c])
            else:
                axpy(float(_coef[it-1]), v, psi)
            if it == len(_coef):
                return psi
        eng.matvec(v, u, accumulate=True)
        al = dot(v, u).real
        axpy(-al, v, u)
        be = math.sqrt(dot(u, u).real)
        A.append(al); B.append(be)
        if _coef is None:
            eng._lanczos = dict(A=A, B=B, seed=seed, v0=v0)
            if nev == 1:
                e = eigvalsh_tridiagonal(np.array(A), np.array(B[:-1]), select='i', select_range=(0, 0))[0] if it > 1 else al
                ok = e_old is not None and abs(e-e_old) < tol*max(1.0, abs(e))
                if residual_atol is not None and it <= 2:
                    ok = False
                if ok and (rtol is not None or etol is not None or residual_atol is not None) and it > 2:
                    from scipy.linalg import eigh_tridiagonal
                    th, U = eigh_tridiagonal(np.array(A), np.array(B[:it-1]), select='i', select_range=(0, 1))
                    r = be*abs(U[-1, 0]); sc = max(1.0, abs(e))
                    ok = ((residual_atol is None or r <= residual_atol) and
                          (rtol is None or r < rtol*sc) and
                          (etol is None or 2*r*r/max(th[1]-th[0], 1e-6*sc) < etol*sc))
            else:
                ev = eigvalsh_tridiagonal(np.array(A), np.array(B[:-1]), select='i', select_range=(0, min(it-1, 3*nev+2))) if it > 1 else np.array([al])
                e = _distinct(ev, nev, 3e-6 if fp32 else 1e-9)   # single precision: copies of a level differ by 1e-7
                ok = (e_old is not None and len(e) == nev and len(e_old) == nev and
                      all(abs(a-b) < tol*max(1.0, abs(a)) for a, b in zip(e, e_old)))
            if iteration_times is not None:
                iteration_times.append(time.perf_counter() - tick)
            hits = hits+1 if ok else 0
            if hits >= stable or be < 1e-12:
                if kept is not None:
                    from scipy.linalg import eigh_tridiagonal
                    _, U = eigh_tridiagonal(np.array(A), np.array(B[:it-1]), select='i', select_range=(0, 0))
                    psi = xp.zeros(n, dt)
                    for c, vk in zip(U[:, 0], kept):
                        axpy(float(c), vk, psi)
                    eng._lanczos['psi'] = psi
                    del kept
                return e, it, time.perf_counter()-t0
            e_old = e
        if scale2 is not None:
            scale2(u, 1.0/be, v, -be)
        else:
            u *= 1.0/be; v *= -be
        v, u = u, v
    return e_old, it, time.perf_counter()-t0


def ground_state_vector(eng, refine=3, host=False, psi=None):
    """Lowest Ritz vector of the last lanczos() run on eng (replayed with the same seed and operations), normalised.
    Needs three vectors of the sector, a fourth for the check.  Returns (psi, <psi|H|psi>, |H psi - E psi|).

    The replay rebuilds the Lanczos basis; it gives the vector of the run only if every operation rounds as it did in the
    run.  A long run makes copies of converged levels (the highest level first), and from then on a replay that rounds
    one sum differently (threaded reductions, atomic additions on a GPU) builds another basis: the vector comes out with
    a residual of 1e-2 instead of 1e-7 while the energy of the run is right.  So the true residual is compared
    with the estimate of the run; while it is more than ten times larger, the vector starts a short new run that is
    replayed in turn (at most `refine` times; refine=0: no check).
    host (GPU): the vector is summed in host memory during the replay and moved to the device afterwards, so the device
    never holds more than two vectors (the replay then moves one vector over the bus per step).
    psi: an already replayed lowest Ritz vector; skip that replay, keeping the same estimate, check and refinement."""
    from scipy.linalg import eigh_tridiagonal
    xp, n = eng.xp, eng.dim
    L = eng._lanczos; est = None; eng._ground_replay_seconds = 0.0
    if psi is not None:
        if 'A' in L:
            A, B = np.array(L['A']), np.array(L['B']); m = len(A)
            _, U = eigh_tridiagonal(A, B[:m-1], select='i', select_range=(0, 0)); est = float(B[m-1]*abs(U[-1, 0]))
        if isinstance(psi, np.ndarray) and xp is not np:
            xp.get_default_memory_pool().free_all_blocks(); psi = xp.asarray(psi)
    elif 'psi' in L:
        psi = L['psi']
    elif 'dense' in L:
        psi = xp.asarray(L['dense'].astype(eng.dtype if (getattr(eng, 'fp32', False) and hasattr(eng, 'rayleigh')) else
                                           (np.float64 if eng.real else np.complex128)))
    else:
        A, B = np.array(L['A']), np.array(L['B'])
        m = len(A)
        _, U = eigh_tridiagonal(A, B[:m-1], select='i', select_range=(0, 0)); est = float(B[m-1]*abs(U[-1, 0]))
        t = time.perf_counter(); psi = lanczos(eng, maxit=m, seed=L['seed'], small=0, _coef=U[:, 0], v0=L.get('v0'), _host=host)
        eng._ground_replay_seconds = time.perf_counter()-t
        if isinstance(psi, np.ndarray) and xp is not np:
            xp.get_default_memory_pool().free_all_blocks(); psi = xp.asarray(psi)
    fp32 = getattr(eng, 'fp32', False) and psi.dtype in (np.float32, np.complex64)
    axpy, dot = _vec_ops(xp, eng.real, fp32)
    dot = getattr(eng, 'dot', dot)
    floor = 3e-6 if fp32 else 1e-12                           # single-precision vectors: the residual stops near 1e-6

    def check(psi):
        psi *= 1.0/math.sqrt(dot(psi, psi).real)
        hp = xp.zeros_like(psi); eng.matvec(psi, hp)
        E = dot(psi, hp).real
        axpy(-E, psi, hp); res = math.sqrt(dot(hp, hp).real); del hp
        if fp32 and hasattr(eng, 'rayleigh'):                # the quotient summed in double from rows that are not rounded
            E = eng.rayleigh(psi)
        return E, res
    E, res = check(psi); passes = 0
    while est is not None and passes < refine and res > max(10*est, floor*max(1.0, abs(E))):
        passes += 1; sc = max(1.0, abs(E)); goal = max(est, 1e-13*sc)
        if host and xp is not np:                             # the start vector of the short run waits in host memory
            ph = psi.get(); del psi; xp.get_default_memory_pool().free_all_blocks(); psi = ph; del ph
        lanczos(eng, tol=1e-13, maxit=max(20, m), small=0, v0=psi, rtol=goal/sc)          # psi is close: a short run
        L2 = eng._lanczos; A2, B2 = np.array(L2['A']), np.array(L2['B']); m2 = len(A2)
        _, U2 = eigh_tridiagonal(A2, B2[:m2-1], select='i', select_range=(0, 0)) if m2 > 1 else (None, np.ones((1, 1)))
        est = max(float(B2[m2-1]*abs(U2[-1, 0])), 1e-13*sc)
        psi = lanczos(eng, maxit=m2, seed=L2['seed'], small=0, _coef=U2[:, 0], v0=L2.get('v0'), _host=host)
        if isinstance(psi, np.ndarray) and xp is not np:
            xp.get_default_memory_pool().free_all_blocks(); psi = xp.asarray(psi)
        E, res = check(psi)
    return psi, E, res


def _distinct(w, nev, merge=1e-9):
    out = []
    for e in w:
        if not out or abs(e-out[-1]) > merge*max(1.0, abs(e)):
            out.append(float(e))
        if len(out) == nev:
            break
    return out


# ------------------------------------------------------------------ complete sector lists
ROTATIONS = ('E', 'C4', 'C2', 'C4^3')


def sectors(cl, nup, ndn, spin_flip=True, twist=None, bonds=None):
    """(k, irrep, flip, point_ops, multiplicity) covering the whole (N_up, N_dn) space: one momentum per point-group
    orbit (multiplicity = orbit size), all 1D irreps of the little group; where the little group is not abelian (D4
    at Gamma or M) only its rotation subgroup C4 is used, which is abelian, so every irrep is 1D and nothing is missed.
    twist (theta_1, theta_2), not zero: the point group is the twist's stabiliser (twist_stabilizer); point_ops is then
    that stabiliser where the little group is abelian, so pass the same twist to HubbardSym. For cuo2, optionally pass
    the model's bonds to use their actual amplitude stabilizer; otherwise a conservative geometric subgroup is used."""
    if hasattr(cl, 'irrep_table'):
        stab = None
        if twist is not None and any(float(x) != 0.0 for x in twist):
            if getattr(cl, 'kind', None) == 'cuo2' and bonds is not None:
                model = _model(cl.N, bonds, 0.0)
                stab = []
                for op in cl.point_ops():
                    try:
                        _check_invariant(cl.N, [cl.point_perm(op)], model)
                    except ValueError:
                        continue
                    stab.append(op)
            else:
                stab = twist_stabilizer(cl, twist_vector(cl, twist))
        return _sectors_lattices(cl, nup, ndn, spin_flip, stab)
    G = 2*math.pi*np.linalg.inv(cl.M.astype(float)).T
    ops = cl.point_ops()
    stab = None
    if twist is not None and any(float(x) != 0.0 for x in twist):
        stab = twist_stabilizer(cl, twist_vector(cl, twist)); ops = [o for o in ops if o in stab]
    def key(k):
        n = np.linalg.solve(G, np.array(k)); n = np.round(n).astype(int)
        # reduce modulo the reciprocal lattice of Z^2 expressed in the cluster basis
        k2 = G @ n
        return (round((k2[0] % (2*math.pi))/(2*math.pi)*4*cl.N) % (4*cl.N), round((k2[1] % (2*math.pi))/(2*math.pi)*4*cl.N) % (4*cl.N))
    seen, out = set(), []
    for k in cl.momenta():
        if key(k) in seen:
            continue
        orbit = {key(np.array(el.D4[o], float) @ np.array(k)) for o in ops}
        seen |= orbit
        lg = [o for o in cl.little_group(k) if stab is None or o in stab]
        abelian = not (any(o in lg for o in ('C4', 'C4^3')) and any(o in lg for o in ('Mx', 'My', 'Md', "Md'")))
        pops = (None if stab is None else tuple(stab)) if abelian else ROTATIONS
        lgu = [o for o in lg if pops is None or o in pops]
        chars = set()
        for ir in el.IRREPS:
            if [o for o in lgu if o in el.IRREPS[ir]] != lgu:
                continue
            c = tuple(complex(el.IRREPS[ir][o]) for o in lgu)
            if c in chars:
                continue
            chars.add(c)
            for fl in ((1, -1) if (spin_flip and nup == ndn) else (0,)):
                out.append((tuple(float(x) for x in k), ir, fl, pops, len(orbit)))
    return out


def sectors_named(cl, nup, ndn, spin_flip=True):
    """A complete block decomposition that resolves every irrep of the little group, in one pass and without solving
    anything twice (real Hamiltonians; clusters of edc.lattice.clusters).
    Per momentum star, with little group G_k:
      G_k abelian      : every irrep of G_k, as in sectors(); of a pair of complex-conjugate irreps only one is listed,
                         with degeneracy 2 (see conjugate_partners);
      G_k not abelian  : every one-dimensional irrep of the full G_k (A1, A2, B1, B2 of C6v; A1, A2 of C3v: the mirror
                         parity is resolved), and each two-dimensional irrep through ONE of the two conjugate irreps of
                         the rotation subgroup that it contains (a level of that block is a doublet), degeneracy 2.
    Returns a list of dicts: k, irrep (name in cl.irrep_table(k, allowed)), flip, allowed (None = all of G_k, else the
    rotations), star (size of the momentum star), degeneracy (1 or 2), dimension_of_irrep (1 or 2), chars ({operation:
    character}).  Each level of a block stands for star * degeneracy states; the dimensions of the blocks times these
    factors add up to the dimension of the (N_up, N_dn) space (checked in test_sectors_named.py)."""
    ops = cl.point_ops()
    def key(k):
        return tuple(round((float(v) % (2*math.pi))/(2*math.pi)*4*cl.Nc) % (4*cl.Nc) for v in k)
    flips = (1, -1) if (spin_flip and nup == ndn) else (0,)
    seen, out = set(), []
    for k in cl.momenta():
        if key(k) in seen:
            continue
        orbit = {key(cl.act_k(o, k)) for o in ops}; seen |= orbit
        lg = cl.little_group(k); kk = tuple(float(x) for x in k)
        abelian = all(cl._mul(a, b) == cl._mul(b, a) for a in lg for b in lg)
        cases = [(None, 1)] if abelian else [(None, 1), (cl.rotations(), 2)]
        for allowed, dim_ir in cases:
            tab = cl.irrep_table(k, allowed); H = [o for o in lg if allowed is None or o in allowed]
            secs = [(kk, ir, flips[0], allowed, len(orbit)) for ir in tab]
            partner = conjugate_partners(cl, secs)
            for i, ir in enumerate(tab):
                cplx = max(abs(complex(tab[ir][o]).imag) for o in H) > 1e-9
                if dim_ir == 2 and not cplx:
                    continue                                     # real irreps of the rotations: covered by the 1D irreps of G_k
                if partner[i] is not None:
                    continue                                     # the conjugate of an irrep already listed
                has_partner = any(p == i for p in partner)
                assert not (dim_ir == 2 and not has_partner), 'a complex rotation irrep without its conjugate'
                for fl in flips:
                    out.append(dict(k=kk, irrep=ir, flip=fl, allowed=allowed, star=len(orbit), degeneracy=2 if has_partner else 1,
                                    dimension_of_irrep=dim_ir, chars={o: complex(tab[ir][o]) for o in H}))
    return out


def conjugate_partners(cl, secs):
    """Blocks of a list from sectors() that need not be solved when the Hamiltonian is real in the occupation basis (real
    couplings; every model of this package).  Complex conjugation then commutes with H and maps the block (k, chi) onto
    (-k, chi*).  If -k is k (modulo the reciprocal lattice), or a point operation of the cluster that commutes with every
    operation of the block's group brings -k back to k, the block with the conjugate characters at the same k has the
    same spectrum (and conjugate eigenvectors).
    Returns a list `partner`: partner[i] = j < i if block i is the conjugate of block j (solve j, count it twice),
    else None.  Clusters of edc.lattice.clusters only; other clusters get no pairs."""
    partner = [None]*len(secs)
    if not hasattr(cl, 'irrep_table'):
        return partner
    def key(k):
        return tuple(round((float(v) % (2*math.pi))/(2*math.pi)*4*cl.Nc) % (4*cl.Nc) for v in k)
    tables = {}
    for i, (k, ir, fl, allowed, mult) in enumerate(secs):
        tk = (key(k), None if allowed is None else tuple(allowed))
        if tk not in tables:
            tab = cl.irrep_table(k, allowed); H = [o for o in cl.little_group(k) if allowed is None or o in allowed]
            mk = tuple(-float(v) for v in k)
            back = key(mk) == key(k) or any(key(cl.act_k(g, mk)) == key(k) and all(cl._mul(g, h) == cl._mul(h, g) for h in H)
                                            for g in cl.point_ops())
            tables[tk] = (tab, H, back)
        tab, H, back = tables[tk]
        if not back:
            continue
        chi = [complex(tab[ir][o]) for o in H]
        if max(abs(c.imag) for c in chi) < 1e-9:
            continue                                             # real characters: its own conjugate
        for j in range(i):
            kj, irj, flj, allowedj, _ = secs[j]
            if partner[j] is None and key(kj) == key(k) and flj == fl and allowedj == allowed and \
                    max(abs(complex(tab[irj][o])-c.conjugate()) for o, c in zip(H, chi)) < 1e-9:
                partner[i] = j; break
    return partner


def _sectors_lattices(cl, nup, ndn, spin_flip=True, allowed_ops=None):
    """sectors() for edc.lattice.clusters clusters: momentum orbits under the point group, all 1D irreps of the little group,
    restricted to its rotation subgroup where the little group is not abelian."""
    ops = [o for o in cl.point_ops() if allowed_ops is None or o in allowed_ops]
    def key(k):
        return tuple(round((float(v) % (2*math.pi))/(2*math.pi)*4*cl.Nc) % (4*cl.Nc) for v in k)
    seen, out = set(), []
    for k in cl.momenta():
        if key(k) in seen:
            continue
        orbit = {key(cl.act_k(o, k)) for o in ops}
        seen |= orbit
        lg = [o for o in cl.little_group(k) if o in ops]
        abelian = all(cl._mul(a, b) == cl._mul(b, a) for a in lg for b in lg)
        allowed = (None if allowed_ops is None else ops) if abelian else [o for o in cl.rotations() if o in ops]
        for ir in cl.irrep_table(k, allowed):
            for fl in ((1, -1) if (spin_flip and nup == ndn) else (0,)):
                out.append((tuple(float(x) for x in k), ir, fl, allowed, len(orbit)))
    return out
