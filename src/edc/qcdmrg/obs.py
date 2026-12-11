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

With the GPU engine (edc.qcdmrg.gpu.QCDMRGGPU) the steps run on the device (QCDMRGGPU.ggrow_left / ggrow_right with the
one-channel pieces, the site tensors uploaded once per call, the closing products as device dot products); device=False
in norm_envs keeps them on the host.  The values agree with the host contraction to rounding.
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
        self.qa = np.array([qa], dtype=np.int64)
        self.qb = np.array([qb], dtype=np.int64)

    def at(self, p):
        return _View(p, self.W, self.qa, self.qb)


_IDENT = _Step(_I4, (0, 0, 0), (0, 0, 0), False)
_PASS_ODD = {}


class _Host:
    """The contraction steps on the host (QCDMRG.grow_left / grow_right)."""

    def __init__(self, eng):
        self.eng = eng

    def left(self, env, p, step):
        return self.eng.grow_left(env, p, step)

    def right(self, env, p, step):
        return self.eng.grow_right(env, p, step)

    def ident(self, c, left):
        lay = EnvLayout(self.eng.bonds[c], _ZERO); d = np.zeros(lay.size); d[lay.off[lay.off >= 0]] = 1.0
        return Env(lay, d)

    def close(self, Lenv, c, R):
        return _close(Lenv, R[c])

    def axpy(self, dst, src, alpha=1.0):
        if not np.array_equal(dst.lay.off, src.lay.off):
            raise ValueError('environment layouts differ')
        dst.data += alpha*src.data

    def finish(self):
        pass


class _Device:
    """The same steps on the device (edc.qcdmrg.gpu.QCDMRGGPU): ggrow_left / ggrow_right with the one-channel pieces,
    each site tensor uploaded once, the right environments turned into ket stacks once per cut for the closing dot."""

    def __init__(self, eng):
        self.eng, self.cache, self.kets = eng, {}, {}

    def left(self, env, p, step):
        return self.eng.ggrow_left(env, p, step, Td=self.eng.site_dev(p, self.cache))

    def right(self, env, p, step):
        return self.eng.ggrow_right(env, p, step, Td=self.eng.site_dev(p, self.cache))

    def ident(self, c, left):
        return self.eng._gleft0(_ZERO) if left else self.eng._grightK(_ZERO) if c == self.eng.K else None

    def close(self, Lenv, c, R):
        if c not in self.kets:
            self.kets[c] = self.eng._ket_copy(R[c])
        Rk = self.kets[c]
        assert np.array_equal(Lenv.lay.off, Rk.lay.off) and Lenv.data.size == Rk.data.size
        return float(Lenv.data @ Rk.data)

    def axpy(self, dst, src, alpha=1.0):
        if not np.array_equal(dst.lay.off, src.lay.off):
            raise ValueError('environment layouts differ')
        dst.data += alpha*src.data

    def finish(self):
        self.eng._check_dev()                                         # the structural checks of the device kernels


def _backend(eng, device=None):
    try:
        from .gpu import QCDMRGGPU
    except ImportError:                                                   # no cupy
        QCDMRGGPU = None
    gpu = QCDMRGGPU is not None and isinstance(eng, QCDMRGGPU)
    if device and not gpu:
        raise ValueError('device=True needs the GPU engine (edc.qcdmrg.gpu.QCDMRGGPU)')
    return _Device(eng) if (gpu if device is None else device) else _Host(eng)


def _norm_envs(eng, device=None):
    """Left and right environments of the identity at every cut, <psi|psi>, and the backend (host or device)."""
    K = eng.K
    be = _backend(eng, device)
    L = [None]*(K+1); R = [None]*(K+1)
    L[0] = be.ident(0, True)
    for p in range(K):
        L[p+1] = be.left(L[p], p, _IDENT.at(p))
    R[K] = be.ident(K, False)
    for p in range(K-1, -1, -1):
        R[p] = be.right(R[p+1], p, _IDENT.at(p))
    nrm = be.close(L[K], K, R)
    be.finish()
    return L, R, nrm, be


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
    L, R, nrm, be = envs if envs is not None else _norm_envs(eng)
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
                env = be.left(env, cut, _passer(q, odd).at(cut))
                cut += 1
            du, dd, o = local_charge(child['y'])
            mom, kap = eng.model.mom, int(eng.kp_site[p])
            dn = du + dd
            dk = 0
            for _ in range(abs(dn)):
                dk = int(mom.add[dk, kap if dn > 0 else mom.neg[kap]])
            q2, odd2 = (q[0] + du, q[1] + dd, int(mom.add[q[2], dk])), odd != o
            new = be.left(env, p, _Step(child['y'], q, q2, odd2).at(p))
            if q2 == (0, 0, 0):
                v = be.close(new, p+1, R)
                for idx, coef in child['ends']:
                    res[idx] += coef*v
            if child['kids']:
                walk(child['kids'], new, p+1, q2, odd2)

    for (p, key), child in sorted(root.items(), key=lambda kv: kv[0][0]):
        walk({(p, key): child}, L[p], p, (0, 0, 0), False)
    be.finish()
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


def hybrid_green(eng, envs=None):
    """Momentum-diagonal 1-RDM, indexed by spin, two columns and momentum."""
    model = eng.model
    lx, ly = model.Lx, model.Ly
    items = [(1.0, ((x*ly+m, s, True), (z*ly+m, s, False)))
             for s in (0, 1) for x in range(lx) for z in range(lx) for m in range(ly)]
    return evaluate(eng, items, envs).reshape(2, lx, lx, ly)


def hybrid_green_real(eng, g=None, gauge='uniform', envs=None):
    """Fourier transform the hybrid 1-RDM to uniform or seam gauge."""
    model = eng.model
    if gauge not in ('uniform', 'seam'):
        raise ValueError('gauge must be uniform or seam')
    g = hybrid_green(eng, envs) if g is None else np.asarray(g)
    ly = model.Ly
    y = np.arange(ly)
    phase = np.exp(-2j*np.pi*np.arange(ly)[:, None, None]*(y[:, None]-y[None, :])/ly)
    out = np.einsum('sxzm,mab->sxazb', g, phase)/ly
    if gauge == 'seam':
        out *= np.exp(1j*model.theta_y*(y[:, None]-y[None, :])/ly)[None, None, :, None, :]
    return out.reshape(2, model.K, model.K)


def hybrid_kinetic_current(eng, g=None, envs=None):
    """Return diagonal hopping density k-prime and dE/dtheta_y."""
    m = eng.model
    g = hybrid_green(eng, envs) if g is None else np.asarray(g)
    k = (2*np.pi*np.arange(m.Ly)-m.theta_y)/m.Ly
    density = sum(g[:, x, x, :].sum(axis=0) for x in range(m.Lx))
    current = -np.dot(2*m.t*np.sin(k)+4*m.tpp*np.sin(2*k), density)/m.Ly
    kprime = 0.0
    for x in range(m.Lx):
        z = x+1
        if z >= m.Lx:
            if not m.pbc_x:
                continue
            z %= m.Lx
        bond = (g[:, x, z, :]+g[:, z, x, :]).sum(axis=0)
        kprime -= np.dot(2*np.cos(k), bond)/(m.Lx*m.Ly)
        current -= 2*m.tp*np.dot(np.sin(k), bond)/m.Ly
    return float(kprime), float(current)


def hybrid_column_corr(eng, envs=None):
    """Return q-resolved column density and spin correlations, shape (Lx,Lx,Ly)."""
    lx, ly = eng.model.Lx, eng.model.Ly
    envs = _norm_envs(eng) if envs is None else envs
    density = np.zeros((lx, lx, ly))
    spin = np.zeros_like(density)

    def bilinears(x, q, kind):
        if kind == 'density':
            spins = ((0, 0, 1.0), (1, 1, 1.0))
        elif kind == 'z':
            spins = ((0, 0, 0.5), (1, 1, -0.5))
        elif kind == '+':
            spins = ((0, 1, 1.0),)
        else:
            spins = ((1, 0, 1.0),)
        return [(coef, ((x*ly+(k+q)%ly, a, True), (x*ly+k, b, False)))
                for k in range(ly) for a, b, coef in spins]

    def product(a, b, x, z):
        if x > z:
            return product(b, a, z, x)
        if x < z:
            L, R, nrm, be = envs

            def advance(env, cut, q, odd, groups, stop):
                for p, _, y in groups:
                    while cut < p:
                        env = be.left(env, cut, _passer(q, odd).at(cut)); cut += 1
                    du, dd, parity = local_charge(y)
                    mom, kap = eng.model.mom, int(eng.kp_site[p])
                    dn, dk = du+dd, 0
                    for _ in range(abs(dn)):
                        dk = int(mom.add[dk, kap if dn > 0 else mom.neg[kap]])
                    q2 = (q[0]+du, q[1]+dd, int(mom.add[q[2], dk]))
                    odd2 = odd != parity
                    env = be.left(env, p, _Step(y, q, q2, odd2).at(p))
                    q, odd, cut = q2, odd2, p+1
                while cut < stop:
                    env = be.left(env, cut, _passer(q, odd).at(cut)); cut += 1
                return env, q, odd

            merged = None
            charge = None
            for item in a:
                item_string = _strings(eng, [item])[0]
                if item_string is None:
                    continue
                coef, groups = item_string
                env, q, odd = advance(L[x*ly], x*ly, (0, 0, 0), False, groups, (x+1)*ly)
                if merged is None:
                    merged = env
                    if coef != 1.0:
                        be.axpy(merged, merged, coef-1.0)
                    charge = (q, odd)
                else:
                    if (q, odd) != charge:
                        raise ValueError('cannot combine unequal column charges')
                    be.axpy(merged, env, coef)
            if merged is None:
                return 0.0
            q, odd = charge
            merged, q, odd = advance(merged, (x+1)*ly, q, odd, (), z*ly)
            value = 0.0
            for item in b:
                item_string = _strings(eng, [item])[0]
                if item_string is None:
                    continue
                coef, groups = item_string
                end, q2, odd2 = advance(merged, z*ly, q, odd, groups, (z+1)*ly)
                if q2 == (0, 0, 0) and not odd2:
                    value += coef*be.close(end, (z+1)*ly, R)
            return value/nrm
        terms = [(ca*cb, oa+ob) for ca, oa in a for cb, ob in b]
        return float(np.sum(evaluate(eng, terms, envs)))

    for x in range(lx):
        for z in range(lx):
            for q in range(ly):
                nq = (-q) % ly
                density[x, z, q] = product(bilinears(x, q, 'density'), bilinears(z, nq, 'density'), x, z)
                spin[x, z, q] = (product(bilinears(x, q, 'z'), bilinears(z, nq, 'z'), x, z)
                                  + 0.5*product(bilinears(x, q, '+'), bilinears(z, nq, '-'), x, z)
                                  + 0.5*product(bilinears(x, q, '-'), bilinears(z, nq, '+'), x, z))
    return density, spin


def hybrid_corr_real(eng, corr):
    """Transform q-resolved column correlations to site pairs."""
    ly = eng.model.Ly
    y = np.arange(ly)
    phase = np.exp(-2j*np.pi*np.arange(ly)[:, None, None]*(y[:, None]-y[None, :])/ly)
    return (np.einsum('xzq,qab->xazb', corr, phase)/ly**2).reshape(eng.K, eng.K)


def _hybrid_sum_product(eng, left, right, start, stop, rstart, rstop, envs):
    """Contract two disjoint even operator sums using one merged left environment."""
    L, R, nrm, be = envs

    def advance(env, cut, q, odd, groups, end):
        for p, _, y in groups:
            while cut < p:
                env = be.left(env, cut, _passer(q, odd).at(cut)); cut += 1
            du, dd, parity = local_charge(y)
            mom, kap = eng.model.mom, int(eng.kp_site[p])
            dn, dk = du+dd, 0
            for _ in range(abs(dn)):
                dk = int(mom.add[dk, kap if dn > 0 else mom.neg[kap]])
            q2 = (q[0]+du, q[1]+dd, int(mom.add[q[2], dk]))
            odd2 = odd != parity
            env = be.left(env, p, _Step(y, q, q2, odd2).at(p))
            q, odd, cut = q2, odd2, p+1
        while cut < end:
            env = be.left(env, cut, _passer(q, odd).at(cut)); cut += 1
        return env, q, odd

    merged, charge = None, None
    for item in left:
        string = _strings(eng, [item])[0]
        if string is None:
            continue
        coef, groups = string
        env, q, odd = advance(L[start], start, (0, 0, 0), False, groups, stop)
        if merged is None:
            merged, charge = env, (q, odd)
            if coef != 1.0:
                be.axpy(merged, merged, coef-1.0)
        else:
            if (q, odd) != charge:
                raise ValueError('cannot combine unequal column charges')
            be.axpy(merged, env, coef)
    if merged is None:
        return 0.0
    env, q, odd = advance(merged, stop, *charge, (), rstart)
    value = 0.0
    for item in right:
        string = _strings(eng, [item])[0]
        if string is None:
            continue
        coef, groups = string
        end, q2, odd2 = advance(env, rstart, q, odd, groups, rstop)
        if q2 == (0, 0, 0) and not odd2:
            value += coef*be.close(end, rstop, R)
    be.finish()
    return value/nrm


def hybrid_pair_matrix(eng, bonds, envs=None):
    """Momentum-resolved singlet matrix for bonds (column, 'x' or 'y').

    Returns P[a, b, q] in the uniform gauge, including the y-bond phase.
    """
    model, ly = eng.model, eng.model.Ly
    envs = _norm_envs(eng) if envs is None else envs

    def pair_ops(x, direction, q):
        if not 0 <= x < model.Lx or direction not in ('x', 'y'):
            raise ValueError('invalid bond')
        if direction == 'x':
            z = x+1
            if z == model.Lx:
                if not model.pbc_x:
                    raise ValueError('x bond crosses an open boundary')
                z = 0
            scale = 1/np.sqrt(2*ly)
            return [(scale*sign, ((x*ly+k, spin, True), (z*ly+(q-k)%ly, 1-spin, True)))
                    for k in range(ly) for spin, sign in ((0, 1), (1, -1))]
        return [(np.sqrt(2/ly)*np.cos(np.pi*(2*k-q)/ly),
                 ((x*ly+k, 0, True), (x*ly+(q-k)%ly, 1, True))) for k in range(ly)]

    out = np.zeros((len(bonds), len(bonds), ly), dtype=np.complex128)
    for q in range(ly):
        ops = [pair_ops(x, d, q) for x, d in bonds]
        for i, left in enumerate(ops):
            for j, right in enumerate(ops):
                left_x, left_dir = bonds[i]
                right_x, right_dir = bonds[j]
                left_end = left_x + (2 if left_dir == 'x' else 1)
                right_end = right_x + (2 if right_dir == 'x' else 1)
                annihilators = [(c, tuple((p, s, not d) for p, s, d in reversed(o))) for c, o in right]
                if left_end <= right_x and right_end <= model.Lx:
                    value = _hybrid_sum_product(eng, left, annihilators, left_x*ly, left_end*ly,
                                                right_x*ly, right_end*ly, envs)
                    phase = np.exp(-1j*np.pi*q/ly*((left_dir == 'y')-(right_dir == 'y')))
                    out[i, j, q] = value*phase
                    continue
                if right_end <= left_x and left_end <= model.Lx:
                    value = _hybrid_sum_product(eng, annihilators, left, right_x*ly, right_end*ly,
                                                left_x*ly, left_end*ly, envs)
                    phase = np.exp(-1j*np.pi*q/ly*((left_dir == 'y')-(right_dir == 'y')))
                    out[i, j, q] = value*phase
                    continue
                items, weights = [], []
                for ca, oa in left:
                    for cb, ob in right:
                        items.append((1.0, oa+tuple((p, s, not dagger) for p, s, dagger in reversed(ob))))
                        weights.append(ca*cb)
                value = np.dot(weights, evaluate(eng, items, envs))
                phase = np.exp(-1j*np.pi*q/ly*((bonds[i][1] == 'y')-(bonds[j][1] == 'y')))
                out[i, j, q] = value*phase
    return out


def hybrid_pair_real(eng, bonds, matrix=None, gauge='uniform', envs=None):
    """Reconstruct all transverse anchors of hybrid_pair_matrix in either gauge."""
    if gauge not in ('uniform', 'seam'):
        raise ValueError('gauge must be uniform or seam')
    ly = eng.model.Ly
    matrix = hybrid_pair_matrix(eng, bonds, envs) if matrix is None else np.asarray(matrix)
    y = np.arange(ly)
    phase = np.exp(-2j*np.pi*np.arange(ly)[:, None, None]*(y[:, None]-y[None, :])/ly)
    result = np.einsum('ijq,qab->iajb', matrix, phase)/ly
    if gauge == 'seam':
        endpoints = np.array([2*y if d == 'x' else y+(y+1)%ly for _, d in bonds])
        factor = np.exp(1j*eng.model.theta_y*(endpoints[:, :, None, None]-endpoints[None, None, :, :])/ly)
        result *= factor
    return result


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


def norm_envs(eng, device=None):
    """The identity environments, <psi|psi> and the backend of the current MPS, to share between calls (envs=).
    device: None = on the device for the GPU engine, on the host otherwise; False = on the host; True = the device."""
    return _norm_envs(eng, device)
