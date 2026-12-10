"""Real-space fermion lattice models for edc.qcdmrg: the single-band (Lange) Hubbard model on a square cylinder or torus
and the three-band Emery cylinder, as a list of fermion terms and their U(1)_up x U(1)_down MPO.

    m = RealSpaceHubbardModel(Lx, Ly, t=1, tp=-0.25, tn=0.54, U=12.93, Vud=0.09, tc=0.09, pbc_x=False, pbc_y=True)
    eng = QCDMRG(m, n_up, n_down, 0, order='snake')                  # the engine takes the model's chain order and MPO
    eng.init_determinants(m.neel(n_up, n_down), mix=1e-3)            # a Neel product state with holes, plus a little noise

The model is given in two steps.  `terms()` lists FermionTerm(coef, ops, kind): a coefficient times a product of
single-mode operators (site, spin, dagger) in written order (the last one acts first), one entry per term as in the
definition, Hermitian conjugates listed explicitly.  `build_mpo` assembles any such list (one- and two-site products)
into the MPO of the engine; a later SU(2) assembler can take the same list.

Conventions (as edc.hubbard: H = -sum t_ab (c+_a,s c_b,s + h.c.) per bond, t_ab the sum over the images of the bond):
  single band  H = -sum_<ab>,s [t + tn (n_a,-s + n_b,-s)] (c+_a,s c_b,s + h.c.)   (also t', t'_n on (1, +-1) and t'',
               t''_n on (2, 0), (0, 2)) + U sum n_up n_dn + V sum_<ab> n_a n_b + Vud sum_<ab> (n_a,up n_b,dn + n_b,up
               n_a,dn) + tc sum_<ab> (c+_a,up c_b,up c+_b,dn c_a,dn + c+_a,up c_b,up c+_a,dn c_b,dn + h.c.) + sum eps_a n_a;
               the parameter names and the meaning of every term are those of edc.hubbard.sym.hubbard_model (tpp, tnpp
               included).  Every bond vector is taken once per site and direction, and bonds that land on the same pair
               of sites add up (as edc.hubbard.sym.vector_bonds): on L_y = 4 the t'' of (0, 2) and (0, -2) fall on the
               same pair and give 2 t''; with pbc_x the x direction alike.  A vector that maps a site to itself raises.
               tc has to equal Vud pair by pair (SU(2)) unless allow_su2_breaking=True.  theta_y in {0, pi}: the flux
               through the cylinder, a sign (-1)^w on the one-body hops (t, t_n) that cross the y seam w times (tc and the
               densities do not change); other values need complex hopping (later milestone).
  Emery        the uniform or physical gauge of edc.hubbard.emery (the bond list of physical_hoppings around every Cu,
               restricted to the cylinder): -t_ab = +tpd, +tpp, -tpp2 in the uniform gauge (which needs even L_y, and
               even L_x with pbc_x); Ud on Cu, Up and Delta_pd on O, Vpd n_Cu n_O on the Cu-O bonds.  Three sites per
               cell (x, y): Cu, O_y (at y + 1/2), O_x (at x + 1/2), site index 3 (x L_y + y) + (0, 1, 2).  Open x: the
               bonds to O_x(-1, y) are dropped, O_x(L_x - 1, y) keeps its bond to Cu(L_x - 1, y) only.
Site index of the single band: x L_y + y.  Chain orders: 'col' (x major, the site index) and 'snake' (y reversed on odd
columns); any permutation works.

MPO.  Jordan-Wigner along the chain, up before down on each site, local basis |0>, |u>, |d>, |ud> = c+_u c+_d |0> (as
edc.qcdmrg.model).  A term is brought to chain order (the sign of the permutation of its odd single-mode operators), the
operators of one site multiplied into one local matrix, so every term is either on one site or a product A_i B_j of
two local operators at chain positions i < j.  The two-site terms form a bipartite graph (left vertices (i, A), right
vertices (j, B), edge weight m) per charge class of A.  At every cut c a minimum vertex cover of the edges that cross it
(Koenig's theorem, the cover found from the unmatched left vertices, which uses left vertices where it can) gives the
channels: ('L', i, A) carries A_i itself, ('R', j, B) carries sum_i m_ij A_i (the complementary operator of B_j).  The
covers are monotone along the chain: an R channel stays until its site j, and a left vertex that leaves the cover never
comes back (its remaining edges are carried by R channels), so an edge enters its R channel once, from I at site i or
from its L channel at the first cut where that leaves the cover.  The covers of a class and of its adjoint class
(charge -q) are mirror images (vertex (i, A) <-> (i, A+)), so every channel has its adjoint at the same cut.
Hermitian folding (L[adj(a)] = eta_a L[a]^T, eta = -1 for odd channels, the law the GPU engine uses with fold=True):
L channels hold A_i and A_i^+; an R channel of an odd B with charge(B) > 0 enters with -m and closes into H with -B,
the other one of the pair with +m and +B, so that the two R channels of a pair hold X and -X^+ (r_sgn on the closing edge
R -> H and on every coefficient into R, never on I -> R alone).  The MPO always carries adj and eta.  Channel tags: I, H,
T+, T- (the engine's own) and L, R (no name of edc.qcdmrg.model's active-space channels).
"""
import math
from dataclasses import dataclass

import numpy as np

from .model import MPO, Momentum, SiteW, local_ops

_C, _CD, _N, _I4, _P = local_ops()
_PAR = np.array([0, 1, 1, 0])                                         # fermion parity of |0>, |u>, |d>, |ud>
_NU = np.array([0, 1, 0, 1])
_ND = np.array([0, 0, 1, 1])
_NAME = {(0, True): 'cdu', (1, True): 'cdd', (0, False): 'cu', (1, False): 'cd'}


@dataclass(frozen=True)
class FermionTerm:
    """coef * prod(ops), ops = ((site, spin 0 up / 1 down, dagger), ...) in written order (the last one acts first)."""
    coef: float
    ops: tuple
    kind: str = ''


def hc(ops):
    """The single-mode operators of the Hermitian conjugate of prod(ops)."""
    return tuple((s, sp, not d) for (s, sp, d) in reversed(ops))


def mode_matrix(spin, dag):
    return _CD[spin] if dag else _C[spin]


def chain_form(ops, pos):
    """prod(ops) in chain order: (sign, [(p, local matrix, name), ...]) with p ascending, the operators of one site
    multiplied in their written order (a stable sort keeps it), sign = the parity of the permutation (all operators are
    odd)."""
    p = [int(pos[s]) for s, _, _ in ops]
    perm = sorted(range(len(ops)), key=lambda k: p[k])
    inv = sum(1 for a in range(len(perm)) for b in range(a+1, len(perm)) if perm[a] > perm[b])
    groups = []
    for k in perm:
        s, sp, d = ops[k]
        if groups and groups[-1][0] == p[k]:
            g = groups[-1]
            groups[-1] = (g[0], g[1] @ mode_matrix(sp, d), g[2] + '*' + _NAME[sp, bool(d)])
        else:
            groups.append((p[k], mode_matrix(sp, d), _NAME[sp, bool(d)]))
    return (-1.0 if inv % 2 else 1.0), groups


def local_charge(y):
    """(d n_up, d n_down, odd) of a nonzero local operator with a definite charge."""
    so, si = np.nonzero(y)
    if len(so) == 0:
        raise ValueError('zero local operator')
    du, dd = _NU[so] - _NU[si], _ND[so] - _ND[si]
    if np.any(du != du[0]) or np.any(dd != dd[0]):
        raise ValueError('local operator without a definite charge')
    return int(du[0]), int(dd[0]), bool((du[0] + dd[0]) % 2)


class _OpTable:
    """The local operators of an MPO: one name per matrix up to its sign (so that c+_d c_u and c_u c+_d share their
    channels), with the adjoint (exactly the transpose of the stored matrix), charge and parity."""

    def __init__(self):
        self.mat, self.adj, self.q, self.odd, self._by = {}, {}, {}, {}, {}

    def add(self, y, name):
        """(name, sign) with sign * mat[name] = y; y registered (with a sign that makes its first nonzero element
        positive, and its transpose) if new."""
        y = np.array(y, dtype=np.float64) + 0.0                         # no -0.0 in the keys
        for sg in (1.0, -1.0):
            hit = self._by.get((sg*y + 0.0).tobytes())
            if hit is not None:
                return hit, sg
        sg = 1.0 if y.ravel()[np.flatnonzero(y)[0]] > 0 else -1.0
        y = sg*y + 0.0
        du, dd, odd = local_charge(y)
        self._by[y.tobytes()] = name
        self.mat[name], self.q[name], self.odd[name] = y, (du, dd), odd
        yt = y.T.copy()
        if np.array_equal(yt, y):
            self.adj[name] = name
        else:
            aname = '*'.join(_adj_name(x) for x in reversed(name.split('*')))
            while aname in self.mat:
                aname += "'"
            self._by[yt.tobytes()] = aname
            self.mat[aname], self.q[aname], self.odd[aname] = yt, (-du, -dd), odd
            self.adj[name], self.adj[aname] = aname, name
        return name, sg


def _adj_name(n):
    return {'cdu': 'cu', 'cu': 'cdu', 'cdd': 'cd', 'cd': 'cdd'}.get(n, n + '+')


def _positive(q):
    return q > (0, 0)


def _konig(edges):
    """A minimum vertex cover (Lc, Rc) of the bipartite graph `edges` [(u, v)]: maximum matching by augmenting paths,
    then Koenig's construction from the unmatched left vertices (the cover takes left vertices where it can)."""
    if not edges:
        return set(), set()
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    U = sorted(adj)
    for u in U:
        adj[u] = sorted(set(adj[u]))
    mu, mv = {}, {}

    def augment(u, seen):
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in mv or augment(mv[v], seen):
                mu[u], mv[v] = v, u
                return True
        return False

    for u in U:
        augment(u, set())
    zu = {u for u in U if u not in mu}
    zv = set()
    stack = list(zu)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in zv or mu.get(u) == v:
                continue
            zv.add(v)
            w = mv.get(v)
            if w is not None and w not in zu:
                zu.add(w)
                stack.append(w)
    Lc, Rc = set(U) - zu, zv
    assert len(Lc) + len(Rc) == len(mu)
    return Lc, Rc


def _covers(edges, K):
    """Monotone minimum covers at the cuts 1..K-1 of one charge class: (L[c], R[c])."""
    Lcov = [set() for _ in range(K+1)]
    Rcov = [set() for _ in range(K+1)]
    by_i = sorted(edges, key=lambda e: e[0][0])
    committed = set()
    for c in range(1, K):
        committed = {v for v in committed if v[0] >= c}
        res = [(u, v) for (u, v) in by_i if u[0] < c <= v[0] and v not in committed]
        Lc, Rn = _konig(res)
        assert not (Lc - Lcov[c-1] - {u for u in Lc if u[0] == c-1}), 'cover not monotone'
        Lcov[c], Rcov[c] = Lc, committed | Rn
        committed = Rcov[c]
    return Lcov, Rcov


_TAG = {'I': 0, 'H': 1, 'T+': 2, 'T-': 3, 'L': 4, 'R': 5}


def assemble(terms, order, h=1.0, s2=0.0, s2_const=0.0, norm=False):
    """The MPO of h sum(terms) + s2 (T- T+) + s2_const on the chain `order` (site p holds lattice site order[p]); norm:
    the identity (output I).  Terms on one or two sites; their sum has to be Hermitian (checked)."""
    order = np.asarray(order, dtype=np.int64)
    K = len(order)
    pos = np.empty(K, dtype=np.int64); pos[order] = np.arange(K)
    ops = _OpTable()
    onsite = [np.zeros((4, 4)) for _ in range(K)]
    edges = {}
    use_h, use_s2 = (h != 0.0) and not norm, (s2 != 0.0) and not norm
    if use_h:
        for t in terms:
            sign, groups = chain_form(t.ops, pos)
            c = h*float(t.coef)*sign
            if c == 0.0:
                continue
            if len(groups) == 1:
                onsite[groups[0][0]] += c*groups[0][1]
            elif len(groups) == 2:
                (i, A, an), (j, B, bn) = groups
                if not (np.any(A) and np.any(B)):
                    continue
                (na, sa), (nb, sb) = ops.add(A, an), ops.add(B, bn)
                u, v = (i, na), (j, nb)
                edges[u, v] = edges.get((u, v), 0.0) + c*sa*sb
            else:
                raise NotImplementedError('terms on more than two sites')
        edges = {e: m for e, m in edges.items() if m != 0.0}
        scale = max([abs(m) for m in edges.values()] + [1.0])
        for (u, v), m in edges.items():                               # Hermitian: (m A_i B_j)^+ = m (-1)^|A| A+_i B+_j
            ua, va = (u[0], ops.adj[u[1]]), (v[0], ops.adj[v[1]])
            mm = -m if ops.odd[u[1]] else m
            if abs(edges.get((ua, va), 0.0) - mm) > 1e-13*scale:
                raise ValueError(f'the terms are not Hermitian: {u} {v} {m} has no adjoint partner')
        for p in range(K):
            if np.max(np.abs(onsite[p] - onsite[p].T)) > 1e-13*max(1.0, np.max(np.abs(onsite[p]))):
                raise ValueError(f'the on-site terms of chain site {p} are not Hermitian')
    # covers per charge class of the left operator; the class -q mirrors the class q
    classes = {}
    for (u, v) in edges:
        classes.setdefault(ops.q[u[1]], []).append((u, v))
    Lcov = [set() for _ in range(K+1)]
    Rcov = [set() for _ in range(K+1)]
    adjv = lambda x: (x[0], ops.adj[x[1]])
    for q, E in classes.items():
        if _positive((-q[0], -q[1])):                                 # done by its mirror
            continue
        Lq, Rq = _covers(E, K)
        for c in range(K+1):
            Lcov[c] |= Lq[c]; Rcov[c] |= Rq[c]
            if q != (0, 0):
                Lcov[c] |= {adjv(u) for u in Lq[c]}; Rcov[c] |= {adjv(v) for v in Rq[c]}
    r_sgn = lambda v: -1.0 if (ops.odd[v[1]] and _positive(ops.q[v[1]])) else 1.0
    T = [{} for _ in range(K)]                                         # site p: (src, dst) -> local matrix

    def add(p, dst, src, coef, y):
        k = (src, dst)
        T[p][k] = T[p].get(k, 0.0) + coef*np.asarray(y, dtype=np.float64)

    I, H = ('I',), ('H',)
    for p in range(K):
        add(p, I, I, 1.0, _I4)
        if not norm:
            add(p, H, H, 1.0, _I4)
        loc = onsite[p].copy()
        if use_s2:
            tp, tm = _CD[0] @ _C[1], _CD[1] @ _C[0]
            add(p, ('T+',), I, 1.0, tp); add(p, ('T-',), I, 1.0, tm)
            add(p, ('T+',), ('T+',), 1.0, _I4); add(p, ('T-',), ('T-',), 1.0, _I4)
            add(p, H, ('T-',), s2, tp); add(p, H, ('T+',), s2, tm)
            loc = loc + s2*(tm @ tp)
        if (use_h or use_s2) and p == 0 and s2_const != 0.0:
            loc = loc + s2_const*_I4
        if (use_h or use_s2) and np.any(loc):
            add(p, H, I, 1.0, loc)
    for c in range(1, K):
        for u in Lcov[c]:
            if u[0] == c-1:
                add(c-1, ('L',) + u, I, 1.0, ops.mat[u[1]])            # open L at its site
            if u in Lcov[c+1]:
                add(c, ('L',) + u, ('L',) + u, 1.0, _I4)
        for v in Rcov[c]:
            if v[0] == c:
                add(c, H, ('R',) + v, r_sgn(v), ops.mat[v[1]])       # close R at its site
            else:
                assert v in Rcov[c+1]
                add(c, ('R',) + v, ('R',) + v, 1.0, _I4)
    for (u, v), m in edges.items():
        i, j = u[0], v[0]
        c = next((c for c in range(i+1, j+1) if u not in Lcov[c]), None)
        if c is None:                                                 # carried as L(u) up to site j
            add(j, H, ('L',) + u, m, ops.mat[v[1]])
        elif c == i+1:                                                # into R(v) at site i
            assert v in Rcov[i+1]
            add(i, ('R',) + v, I, r_sgn(v)*m, ops.mat[u[1]])
        else:                                                         # L(u) at cut c-1 -> R(v) at cut c
            assert u in Lcov[c-1] and v in Rcov[c]
            add(c-1, ('R',) + v, ('L',) + u, r_sgn(v)*m, _I4)

    def info(k):
        if k[0] in ('I', 'H'):
            return (0, 0), False, k
        if k[0] == 'T+':
            return (1, -1), False, ('T-',)
        if k[0] == 'T-':
            return (-1, 1), False, ('T+',)
        q, odd = ops.q[k[2]], ops.odd[k[2]]
        return (q if k[0] == 'L' else (-q[0], -q[1])), odd, (k[0], k[1], ops.adj[k[2]])

    outputs = [I] if norm else [H]
    fwd = [set() for _ in range(K+1)]; fwd[0] = {I}
    for p in range(K):
        fwd[p+1] = {dst for (src, dst), y in T[p].items() if src in fwd[p] and np.any(y)}
    bwd = [set() for _ in range(K+1)]; bwd[K] = {o for o in outputs if o in fwd[K]}
    assert bwd[K], 'the MPO has no output channel'
    for p in range(K-1, -1, -1):
        bwd[p] = {src for (src, dst), y in T[p].items() if src in fwd[p] and dst in bwd[p+1] and np.any(y)}
    order_key = lambda k: (_TAG[k[0]],) + tuple(k[1:])
    keys = [sorted(bwd[c], key=order_key) for c in range(K+1)]
    index = [{k: i for i, k in enumerate(ks)} for ks in keys]
    charges, adj, eta, odd = [], [], [], []
    for c in range(K+1):
        inf = [info(k) for k in keys[c]]
        charges.append(np.array([[q[0], q[1], 0] for q, _, _ in inf], dtype=np.int64).reshape(-1, 3))
        adj.append(np.array([index[c].get(a, -1) for _, _, a in inf], dtype=np.int64))
        eta.append(np.array([-1.0 if o else 1.0 for _, o, _ in inf]))
        odd.append([o for _, o, _ in inf])
    sites = []
    for p in range(K):
        A, B, SO, SI, V = [], [], [], [], []
        for (src, dst), y in sorted(T[p].items(), key=lambda kv: (order_key(kv[0][0]), order_key(kv[0][1]))):
            if src not in index[p] or dst not in index[p+1]:
                continue
            ym = y*_P[None, :] if odd[p+1][index[p+1][dst]] else y        # y P^{parity of the result}
            so, si = np.nonzero(ym)
            A.append(np.full(len(so), index[p][src])); B.append(np.full(len(so), index[p+1][dst]))
            SO.append(so); SI.append(si); V.append(ym[so, si])
        cat = lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t)
        sites.append(SiteW(cat(A, np.int32), cat(B, np.int32), cat(SO, np.int32), cat(SI, np.int32), cat(V, np.float64),
                           len(keys[p]), len(keys[p+1])))
    mpo = MPO(keys, charges, sites, keys[K], adj=adj, eta=eta)
    mpo.ops = ops
    return mpo


class LatticeModel:
    """A real-space model on K sites with Z_1 momentum (all labels k = 0), given by its bond tables; the engine calls
    orbital_order, build_mpo and branch_obs.  Tables: hop {(a, b): t} (H = -t (c+_a c_b + h.c.), both spins), tn
    {(a, b): tn} (-tn (n_a,-s + n_b,-s)(c+_a,s c_b,s + h.c.)), V {(a, b): V n_a n_b}, Vud {(a, b): Vud (n_a,up n_b,dn +
    n_b,up n_a,dn)}, tc {(a, b): tc (pair and spin-flip hopping, edc.hubbard.sym)}, U[a] n_a,up n_a,dn, eps[a] n_a;
    a < b throughout."""
    branch_tol = 0.05

    def __init__(self, K):
        self.K = int(K)
        self.mom = Momentum((1,))
        self.kp = np.zeros(self.K, dtype=np.int64)
        self.hop, self.tn, self.V, self.Vud, self.tc = {}, {}, {}, {}, {}
        self.U, self.eps = np.zeros(self.K), np.zeros(self.K)
        self._terms = None

    @staticmethod
    def _acc(d, a, b, v):
        if a == b:
            raise ValueError(f'a bond from site {a} to itself: the cluster is too small for this vector')
        k = (min(a, b), max(a, b))
        d[k] = d.get(k, 0.0) + float(v)

    def terms(self):
        """The FermionTerm list of H (built once)."""
        if self._terms is not None:
            return self._terms
        out = []
        for a in range(self.K):
            if self.U[a]:
                out.append(FermionTerm(float(self.U[a]), ((a, 0, True), (a, 0, False), (a, 1, True), (a, 1, False)), 'U'))
            if self.eps[a]:
                for s in (0, 1):
                    out.append(FermionTerm(float(self.eps[a]), ((a, s, True), (a, s, False)), 'eps'))
        for (a, b), t in sorted(self.hop.items()):
            if t:
                for s in (0, 1):
                    out.append(FermionTerm(-t, ((a, s, True), (b, s, False)), 't'))
                    out.append(FermionTerm(-t, ((b, s, True), (a, s, False)), 't'))
        for (a, b), t in sorted(self.tn.items()):
            if t:
                for s in (0, 1):
                    for k in (a, b):                                  # -tn n_k,-s (c+_a,s c_b,s + h.c.)
                        nk = ((k, 1-s, True), (k, 1-s, False))
                        out.append(FermionTerm(-t, nk + ((a, s, True), (b, s, False)), 'tn'))
                        out.append(FermionTerm(-t, nk + ((b, s, True), (a, s, False)), 'tn'))
        for (a, b), v in sorted(self.V.items()):
            if v:
                for s in (0, 1):
                    for r in (0, 1):
                        out.append(FermionTerm(v, ((a, s, True), (a, s, False), (b, r, True), (b, r, False)), 'V'))
        for (a, b), v in sorted(self.Vud.items()):
            if v:
                out.append(FermionTerm(v, ((a, 0, True), (a, 0, False), (b, 1, True), (b, 1, False)), 'Vud'))
                out.append(FermionTerm(v, ((a, 1, True), (a, 1, False), (b, 0, True), (b, 0, False)), 'Vud'))
        for (a, b), v in sorted(self.tc.items()):
            if v:
                for x in (((a, 0, True), (b, 0, False), (b, 1, True), (a, 1, False)),    # c+_a,up c_b,up c+_b,dn c_a,dn
                          ((a, 0, True), (b, 0, False), (a, 1, True), (b, 1, False))):   # c+_a,up c_b,up c+_a,dn c_b,dn
                    out.append(FermionTerm(v, x, 'tc'))
                    out.append(FermionTerm(v, hc(x), 'tc'))
        self._terms = out
        return out

    def orbital_order(self, name):
        """'col': the site index; 'snake': columns alternately up and down (cells keep their orbitals together)."""
        if name in ('col', 'default'):
            return np.arange(self.K, dtype=np.int64)
        if name == 'snake':
            per = self.K // (self.Lx*self.Ly)
            cells = [x*self.Ly + (y if x % 2 == 0 else self.Ly-1-y) for x in range(self.Lx) for y in range(self.Ly)]
            return np.array([c*per + o for c in cells for o in range(per)], dtype=np.int64)
        raise ValueError(f"unknown chain order {name!r} (col, snake)")

    def build_mpo(self, order=None, h=1.0, s2=0.0, s2_const=0.0, rdm=False, norm=False):
        """The MPO of h H + s2 (T- T+) + s2_const on the chain `order` (an array, a name of orbital_order or None for
        'col'); norm=True: the identity.  rdm=True raises: the one-body density matrix of a lattice model is
        edc.qcdmrg.obs.green (a contraction of the MPS, no MPO with O(K^2) outputs)."""
        if rdm:
            raise NotImplementedError('lattice models have no 1-RDM MPO: use edc.qcdmrg.obs.green(eng)')
        if isinstance(order, str):
            order = self.orbital_order(order)
        order = np.arange(self.K) if order is None else np.asarray(order, dtype=np.int64)
        assert sorted(order.tolist()) == list(range(self.K))
        return assemble(self.terms(), order, h=h, s2=s2, s2_const=s2_const, norm=norm)

    def branch_obs(self, eng):
        """The rung density n(x) (edc.qcdmrg.obs.rung_density): the observable of the engine's pulse branch check."""
        from .obs import rung_density
        return rung_density(eng)

    def neel(self, n_up, n_down, holes='center'):
        """One determinant (up sites, down sites) for init_determinants: the Neel pattern (x + y even: up) on the sites of
        the cells, singly occupied, with the surplus spins on the other sublattice and holes taken out from the middle
        columns outwards (holes='center') or doubly occupied sites added there (N > number of sites)."""
        xs = self.column_of
        mid = (self.Lx - 1)/2.0
        rank = np.lexsort((np.arange(self.K), np.abs(xs - mid)))         # sites from the middle out
        pref = {int(i): r for r, i in enumerate(rank)}
        a = sorted((i for i in range(self.K) if self.sublattice[i] == 0), key=lambda i: -pref[i])   # edge sites first
        b = sorted((i for i in range(self.K) if self.sublattice[i] == 1), key=lambda i: -pref[i])
        fill = lambda own, other, n: own[:n] + other[::-1][:max(0, n - len(own))]   # holes in the middle; doublons too
        up, dn = fill(a, b, n_up), fill(b, a, n_down)
        if len(up) != n_up or len(dn) != n_down or len(set(up)) != n_up or len(set(dn)) != n_down:
            raise ValueError('neel: more electrons of one spin than sites')
        return [(sorted(up), sorted(dn))]


class RealSpaceHubbardModel(LatticeModel):
    """The single-band model of edc.hubbard.sym.hubbard_model (same parameter names and terms, tpp and tnpp included)
    on an L_x x L_y square cylinder (open x, periodic y) or torus (pbc_x), site x L_y + y; eps: extra on-site energies
    (array over the sites); theta_y in {0, pi}."""

    def __init__(self, Lx, Ly, t=1.0, tp=0.0, tn=0.0, tnp=0.0, U=0.0, V=0.0, Vud=0.0, tc=0.0, allow_su2_breaking=False,
                 tpp=0.0, tnpp=0.0, pbc_x=False, pbc_y=True, theta_y=0.0, eps=None):
        super().__init__(Lx*Ly)
        self.Lx, self.Ly, self.pbc_x, self.pbc_y = int(Lx), int(Ly), bool(pbc_x), bool(pbc_y)
        th = float(theta_y) % (2*math.pi)
        if abs(th) < 1e-12 or abs(th - 2*math.pi) < 1e-12:
            self.apbc = False
        elif abs(th - math.pi) < 1e-12:
            self.apbc = True
        else:
            raise ValueError('theta_y: 0 or pi in real space (other fluxes need complex hopping, a later milestone)')
        if self.apbc and not self.pbc_y:
            raise ValueError('theta_y = pi needs pbc_y')
        self.theta_y = float(theta_y)
        self.params = dict(model='hubbard', Lx=self.Lx, Ly=self.Ly, t=t, tp=tp, tn=tn, tnp=tnp, U=U, V=V, Vud=Vud, tc=tc,
                           allow_su2_breaking=bool(allow_su2_breaking), tpp=tpp, tnpp=tnpp, pbc_x=self.pbc_x,
                           pbc_y=self.pbc_y, theta_y=self.theta_y, eps=None if eps is None else [float(e) for e in eps])
        self.column_of = np.repeat(np.arange(self.Lx), self.Ly)
        self.sublattice = np.array([(x + y) % 2 for x in range(self.Lx) for y in range(self.Ly)])
        nn, dg, th3 = ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((2, 0), (0, 2))
        for vecs, val, d in ((nn, t, self.hop), (dg, tp, self.hop), (th3, tpp, self.hop),
                             (nn, tn, self.tn), (dg, tnp, self.tn), (th3, tnpp, self.tn)):
            self._vector_bonds(d, vecs, val, twist=True)
        for vecs, val, d in ((nn, V, self.V), (nn, Vud, self.Vud), (nn, tc, self.tc)):
            self._vector_bonds(d, vecs, val, twist=False)
        self.U[:] = float(U)
        if eps is not None:
            self.eps[:] = np.asarray(eps, dtype=np.float64)
        if not allow_su2_breaking and self.Vud != self.tc:
            raise ValueError('SU(2) needs tc = Vud on every pair (allow_su2_breaking=True to break it)')

    def site(self, x, y):
        return x*self.Ly + y

    def _vector_bonds(self, d, vecs, value, twist):
        """value on every r -> r + v (each site, each vector), images of the same pair added (edc.hubbard.sym.vector_bonds);
        twist: the sign (-1)^w of theta_y = pi for w crossings of the y seam."""
        if value == 0.0:
            return
        for x in range(self.Lx):
            for y in range(self.Ly):
                for dx, dy in vecs:
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < self.Lx):
                        if not self.pbc_x:
                            continue
                        nx %= self.Lx
                    w = 0
                    if not (0 <= ny < self.Ly):
                        if not self.pbc_y:
                            continue
                        w = (ny - ny % self.Ly)//self.Ly
                        ny %= self.Ly
                    sg = -1.0 if (twist and self.apbc and w % 2) else 1.0
                    self._acc(d, self.site(x, y), self.site(nx, ny), sg*value)


class EmeryCylinderModel(LatticeModel):
    """The three-band Emery model (hole picture) of edc.hubbard.emery on an L_x x L_y cylinder of CuO2 cells (open x,
    periodic y; pbc_x for a torus), sites 3 (x L_y + y) + (Cu 0, O_y 1, O_x 2); gauge 'uniform' (even L_y, even L_x with
    pbc_x) or 'physical'."""

    def __init__(self, Lx, Ly, tpd=1.0, tpp=0.5, tpp2=0.0, Ud=8.0, Up=3.0, Delta_pd=3.0, Vpd=0.0, gauge='uniform',
                 pbc_x=False, pbc_y=True):
        super().__init__(3*Lx*Ly)
        self.Lx, self.Ly, self.pbc_x, self.pbc_y = int(Lx), int(Ly), bool(pbc_x), bool(pbc_y)
        if gauge not in ('uniform', 'physical'):
            raise ValueError(f'gauge: uniform or physical, not {gauge}')
        if gauge == 'uniform' and ((self.pbc_y and self.Ly % 2) or (self.pbc_x and self.Lx % 2)):
            raise ValueError('uniform gauge: the cylinder is not bipartite (odd periodic length)')
        self.params = dict(model='emery', Lx=self.Lx, Ly=self.Ly, tpd=tpd, tpp=tpp, tpp2=tpp2, Ud=Ud, Up=Up,
                           Delta_pd=Delta_pd, Vpd=Vpd, gauge=gauge, pbc_x=self.pbc_x, pbc_y=self.pbc_y)
        self.column_of = np.repeat(np.arange(self.Lx), 3*self.Ly)
        self.sublattice = np.array([((x + y) % 2) if o == 0 else 2 for x in range(self.Lx) for y in range(self.Ly)
                                    for o in range(3)])
        uni = {'pd': -tpd, 'pp': -tpp, 'pp2': +tpp2}
        for a, b, hv, kind in self._physical(tpd, tpp, tpp2):
            if gauge == 'uniform':
                s = self._gauge(a)*self._gauge(b)
                assert abs(s*hv - uni[kind]) < 1e-15*max(1.0, abs(hv))
                hv = uni[kind]
            if hv != 0.0:
                self._acc(self.hop, a, b, -hv)                          # H = -t (c+_a c_b + h.c.), t = -h
        for x in range(self.Lx):
            for y in range(self.Ly):
                cu = self.site(x, y, 0)
                self.U[cu] = Ud
                for o in (1, 2):
                    self.U[self.site(x, y, o)] = Up
                    self.eps[self.site(x, y, o)] = Delta_pd
                if Vpd:
                    for o in self._cu_neighbours(x, y):
                        self._acc(self.V, cu, o, Vpd)
        self.hop = {k: v for k, v in self.hop.items() if v != 0.0}

    def site(self, x, y, orb):
        return 3*(x*self.Ly + y) + orb

    def _cell(self, x, y):
        """The cell (x, y) after the periodic directions, or None (open x or y, outside)."""
        if not (0 <= x < self.Lx):
            if not self.pbc_x:
                return None
            x %= self.Lx
        if not (0 <= y < self.Ly):
            if not self.pbc_y:
                return None
            y %= self.Ly
        return x, y

    def _orb(self, x, y, o):
        c = self._cell(x, y)
        return None if c is None else self.site(c[0], c[1], o)

    def _gauge(self, s):
        cell, o = divmod(s, 3)
        x, y = divmod(cell, self.Ly)
        p = 1 if (x + y) % 2 == 0 else -1
        return p if o in (0, 2) else -p

    def _cu_neighbours(self, x, y):
        return [s for s in (self._orb(x, y, 2), self._orb(x-1, y, 2), self._orb(x, y, 1), self._orb(x, y-1, 1))
                if s is not None]

    def _physical(self, tpd, tpp, tpp2):
        """The bonds of edc.hubbard.emery.physical_hoppings around every Cu (h for c+_a c_b, plus h.c.), those that leave
        an open direction dropped."""
        out = []
        for x in range(self.Lx):
            for y in range(self.Ly):
                cu = self.site(x, y, 0)
                oxp, oxm = self._orb(x, y, 2), self._orb(x-1, y, 2)
                oyp, oym = self._orb(x, y, 1), self._orb(x, y-1, 1)
                cand = [(cu, oxp, -tpd, 'pd'), (cu, oxm, +tpd, 'pd'), (cu, oyp, +tpd, 'pd'), (cu, oym, -tpd, 'pd'),
                        (oxp, oyp, +tpp, 'pp'), (oxm, oyp, -tpp, 'pp'), (oxm, oym, +tpp, 'pp'), (oxp, oym, -tpp, 'pp'),
                        (oxm, oxp, -tpp2, 'pp2'), (oym, oyp, -tpp2, 'pp2')]
                out += [c for c in cand if c[0] is not None and c[1] is not None]
        return out
