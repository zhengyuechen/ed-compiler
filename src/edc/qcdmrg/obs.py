"""Observables of an edc.qcdmrg MPS by direct contraction, for the real-space lattice models (edc.qcdmrg.lattice).

    from edc.qcdmrg import obs
    n = obs.density(eng)                  # <n_{i s}>, shape (2, K), lattice site indices
    nx = obs.rung_density(eng)            # n(x) = (1/L_y) sum_{i in column x} <n_i>  (the engine's branch observable)
    G = obs.green(eng)                    # <c+_{i s} c_{j s}>, shape (2, len(ref), K)
    S = obs.spin_corr(eng)                # <S_i . S_j>
    D = obs.dens_corr(eng)                # <n_i n_j>
    P = obs.pair_corr(eng, a, b)          # <Delta+(a) Delta(b)>, singlet pairs on the bonds a = [(i1, i2)], b = [(j1, j2)]
    x = obs.expect(eng, terms)            # sum of FermionTerm-like (coef, ops) products

No MPO with O(K^2) outputs is built.  Every product of single-mode operators is brought to chain order
(edc.qcdmrg.lattice.chain_form) and contracted as a string: the left environment of the identity at its first site, one
one-channel step per site (the local operator, or the parity P on the sites between while the part so far is odd), then
the right environment of the identity after its last site.  Strings that start alike share their steps (a prefix tree,
walked depth first so that one environment per level is held), so a row <c+_i c_j> over all j costs O(K) steps and a full
matrix O(K^2).  The environments of the identity are built once per call; the result is divided by <psi|psi>, so any
gauge works and the MPS and the engine's environments are not changed.  The cost of a step is that of one channel of
QCDMRG.grow_left.
"""
import numpy as np

from .bond import EnvLayout
from .engine import Env
from .lattice import chain_form, local_charge, FermionTerm
from .model import SiteW, local_ops

_C, _CD, _N, _I4, _P = local_ops()
_ZERO = np.zeros((1, 3), dtype=np.int64)


class _View:
    """What QCDMRG.grow_left(L, p, mpo) / grow_right(R, p, mpo) read of an MPO: W[p], q[p], q[p+1]."""

    def __init__(self, p, W, qa, qb):
        self.W, self.q = {p: W}, {p: qa, p+1: qb}


class _Step:
    """A one-channel piece of an MPO: local matrix y (times P when the result is odd) from a channel of charge qa to one
    of charge qb, the same at every site."""

    def __init__(self, y, qa, qb, odd_out):
        y = y*_P[None, :] if odd_out else y
        so, si = np.nonzero(y)
        z = np.zeros(len(so), dtype=np.int32)
        self.W = SiteW(z, z, so, si, y[so, si], 1, 1)
        self.qa = np.array([[qa[0], qa[1], 0]], dtype=np.int64)
        self.qb = np.array([[qb[0], qb[1], 0]], dtype=np.int64)

    def at(self, p):
        return _View(p, self.W, self.qa, self.qb)


_IDENT = _Step(_I4, (0, 0), (0, 0), False)
_PASS_ODD = {}


def _norm_envs(eng):
    """Left and right environments of the identity at every cut, and <psi|psi>."""
    K = eng.K
    L = [None]*(K+1); R = [None]*(K+1)
    lay = EnvLayout(eng.bonds[0], _ZERO); d = np.zeros(lay.size); d[lay.off[lay.off >= 0]] = 1.0
    L[0] = Env(lay, d)
    for p in range(K):
        L[p+1] = eng.grow_left(L[p], p, _IDENT.at(p))
    lay = EnvLayout(eng.bonds[K], _ZERO); d = np.zeros(lay.size); d[lay.off[lay.off >= 0]] = 1.0
    R[K] = Env(lay, d)
    for p in range(K-1, -1, -1):
        R[p] = eng.grow_right(R[p+1], p, _IDENT.at(p))
    nrm = _close(L[K], R[K])
    return L, R, nrm


def _close(Lenv, Renv):
    """<psi| X |psi> of a charge-0 left environment closed by the identity on the right."""
    assert Lenv.lay.size == Renv.lay.size and np.array_equal(Lenv.lay.off, Renv.lay.off)
    return float(np.dot(Lenv.data, Renv.data))


def _strings(eng, items):
    """[(coef, ops)] -> [(coef, ((p, key, y), ...))] in chain order (key identifies y for the prefix tree)."""
    pos = np.empty(eng.K, dtype=np.int64); pos[eng.order] = np.arange(eng.K)
    out = []
    for coef, ops in items:
        sign, groups = chain_form(ops, pos)
        if any(not np.any(y) for _, y, _ in groups):                   # a local product that vanishes: <.> = 0
            out.append(None)
            continue
        out.append((coef*sign, tuple((p, y.tobytes(), y) for p, y, _ in groups)))
    return out


def evaluate(eng, items, envs=None):
    """<prod(ops)> for every (coef, ops) of items (coef included), ops single-mode operators (site, spin, dagger) in
    written order.  envs: the result of _norm_envs (reused across calls on the same MPS)."""
    L, R, nrm = envs if envs is not None else _norm_envs(eng)
    strings = _strings(eng, items)
    res = np.zeros(len(strings))
    root = {}
    for idx, st in enumerate(strings):
        if st is None:
            continue
        coef, groups = st
        node = root
        for p, key, y in groups:
            node = node.setdefault((p, key), {'y': y, 'kids': {}, 'ends': []})
            last = node
            node = node['kids']
        last['ends'].append((idx, coef))

    def walk(kids, env, cut, q, odd):
        for (p, key), child in sorted(kids.items(), key=lambda kv: kv[0][0]):
            while cut < p:                                            # the sites between: I or P
                env = eng.grow_left(env, cut, _passer(q, odd).at(cut))
                cut += 1
            du, dd, o = local_charge(child['y'])
            q2, odd2 = (q[0] + du, q[1] + dd), odd != o
            new = eng.grow_left(env, p, _Step(child['y'], q, q2, odd2).at(p))
            if q2 == (0, 0):
                v = _close(new, R[p+1])
                for idx, coef in child['ends']:
                    res[idx] += coef*v
            if child['kids']:
                walk(child['kids'], new, p+1, q2, odd2)

    for (p, key), child in sorted(root.items(), key=lambda kv: kv[0][0]):
        walk({(p, key): child}, L[p], p, (0, 0), False)
    return res/nrm


def _passer(q, odd):
    k = (q, odd)
    if k not in _PASS_ODD:
        _PASS_ODD[k] = _Step(_I4, q, q, odd)
    return _PASS_ODD[k]


def expect(eng, terms, envs=None):
    """sum over terms (FermionTerm or (coef, ops)) of coef <prod(ops)>."""
    items = [(t.coef, t.ops) if isinstance(t, FermionTerm) else (t[0], t[1]) for t in terms]
    return float(np.sum(evaluate(eng, items, envs)))


def _n(i, s):
    return ((i, s, True), (i, s, False))


def density(eng, envs=None):
    """<n_{i s}>, shape (2, K), lattice site indices."""
    K = eng.K
    v = evaluate(eng, [(1.0, _n(i, s)) for s in (0, 1) for i in range(K)], envs)
    return v.reshape(2, K)


def rung_density(eng, envs=None):
    """n(x) = (1/L_y) sum over the sites of column x of <n_i> (eng.model.column_of, eng.model.Ly)."""
    m = eng.model
    n = density(eng, envs).sum(0)
    return np.bincount(m.column_of, weights=n, minlength=m.Lx)/m.Ly


def _rows(ref, K):
    return np.arange(K) if ref is None else np.asarray(ref, dtype=np.int64)


def green(eng, ref=None, envs=None):
    """<c+_{i s} c_{j s}> for i in ref (all sites if None) and all j: shape (2, len(ref), K)."""
    K, ref = eng.K, _rows(ref, eng.K)
    items = [(1.0, ((i, s, True), (j, s, False))) for s in (0, 1) for i in ref for j in range(K)]
    return evaluate(eng, items, envs).reshape(2, len(ref), K)


def _pair_items(A, B, i, j, scale=1.0):
    """items of sum_k a_k A_k(i) B_k(j) for A, B lists of (coef, ops of one site written with site 0)."""
    out = []
    for ca, oa in A:
        for cb, ob in B:
            out.append((scale*ca*cb, tuple((i, s, d) for _, s, d in oa) + tuple((j, s, d) for _, s, d in ob)))
    return out


def spin_corr(eng, ref=None, envs=None):
    """<S_i . S_j> = <Sz_i Sz_j> + (<S+_i S-_j> + <S-_i S+_j>)/2 for i in ref and all j (i = j included: 3/4 <(n_u -
    n_d)^2>): shape (len(ref), K)."""
    K, ref = eng.K, _rows(ref, eng.K)
    sz = [(0.5, _n(0, 0)), (-0.5, _n(0, 1))]
    sp = [(1.0, ((0, 0, True), (0, 1, False)))]
    sm = [(1.0, ((0, 1, True), (0, 0, False)))]
    items, owner = [], []
    for a, i in enumerate(ref):
        for j in range(K):
            for it in _pair_items(sz, sz, i, j) + _pair_items(sp, sm, i, j, 0.5) + _pair_items(sm, sp, i, j, 0.5):
                items.append(it); owner.append(a*K + j)
    v = evaluate(eng, items, envs)
    return np.bincount(owner, weights=v, minlength=len(ref)*K).reshape(len(ref), K)


def dens_corr(eng, ref=None, envs=None):
    """<n_i n_j> for i in ref and all j: shape (len(ref), K)."""
    K, ref = eng.K, _rows(ref, eng.K)
    n = [(1.0, _n(0, 0)), (1.0, _n(0, 1))]
    items, owner = [], []
    for a, i in enumerate(ref):
        for j in range(K):
            for it in _pair_items(n, n, i, j):
                items.append(it); owner.append(a*K + j)
    v = evaluate(eng, items, envs)
    return np.bincount(owner, weights=v, minlength=len(ref)*K).reshape(len(ref), K)


def singlet(i1, i2):
    """Delta+(i1, i2) = (c+_{i1 u} c+_{i2 d} - c+_{i1 d} c+_{i2 u}) / sqrt(2) as [(coef, ops)]."""
    r = 1.0/np.sqrt(2.0)
    return [(r, ((i1, 0, True), (i2, 1, True))), (-r, ((i1, 1, True), (i2, 0, True)))]


def pair_corr(eng, a, b, envs=None):
    """<Delta+(a_k) Delta(b_l)> for the bonds a_k = (i1, i2), b_l = (j1, j2) (singlet pairs, Delta = (Delta+)^+):
    shape (len(a), len(b))."""
    items, owner = [], []
    for k, (i1, i2) in enumerate(a):
        for l, (j1, j2) in enumerate(b):
            for ca, oa in singlet(i1, i2):
                for cb, ob in singlet(j1, j2):
                    items.append((ca*cb, oa + tuple((s, sp, not d) for (s, sp, d) in reversed(ob))))
                    owner.append(k*len(b) + l)
    v = evaluate(eng, items, envs)
    return np.bincount(owner, weights=v, minlength=len(a)*len(b)).reshape(len(a), len(b))


def norm_envs(eng):
    """The identity environments and <psi|psi> of the current MPS, to share between calls (envs=)."""
    return _norm_envs(eng)
