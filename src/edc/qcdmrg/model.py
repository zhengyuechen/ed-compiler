"""Momentum-conserving active-space Hamiltonian and its analytic composite-operator MPO.

    H = E_core + sum_{p,s} eps_p n_{ps} + (U/N_c) sum_{k_p+k_q=k_r+k_s} f_p f_q f_r f_s c+_{pu} c+_{qd} c_{sd} c_{ru}
      = E_core + sum_{p,s} eps_p n_{ps} + g sum_D rho_u(D) rho_d(-D),          g = U/N_c,

with F_{k,s} = sum_{p: k_p = k} f_p c_{ps} and rho_s(D) = sum_k F+_{k+D,s} F_{k,s}.  The integrals (pr|qs) = g f_p f_r f_q f_s
delta(k_p - k_r + k_q - k_s) are real with 4-fold symmetry only, so they are never formed: the MPO is built from the
collective operators of the left block L of every cut,

    F_{k,s}, F+_{k,s}                                   (odd)
    D_{st}(D) = sum_{ka-kb=D} F+_{ka,s} F_{kb,t}         (even; rho_s = D_{ss}, S+ = D_{ud}, S- = D_{du})
    Pd(P) = sum_{ka+kb=P} F+_{ka,u} F+_{kb,d},  P(P) = Pd(P)+
    A_{k,s} = sum_D rho_{-s}(D) F+_{k-D,s},  A+_{k,s}   (odd; three fermions)
    H                                                   (the Hamiltonian of L)

plus the unweighted T+ = sum_p c+_{pu} c_{pd} and T- for S^2 = T- T+ + S_z(S_z+1).  Adding a site p (momentum kappa,
weight f) to L gives every operator of L+p as a sum of (operator of L) x (operator of p) terms, O(1) terms per channel;
the recurrences are in `build_mpo`.  Channels that are zero on L or never reach the output are pruned, which leaves
O(N_c) channels per cut.

Jordan-Wigner convention: modes in chain order, up before down on each site, |n> = prod (c+)^n |0> in that order; the
local basis of a site is |0>, |u>, |d>, |ud> = c+_u c+_d |0>.  The MPO is a plain (bosonic) tensor product: an odd channel
stores X_L P_L (P_L the parity of L), so a term X_L y_p of the operator algebra becomes the local matrix y P^{parity}.
"""
import numpy as np

ODD = frozenset(('F', 'Fd', 'A', 'Ad', 'Cd'))


class Momentum:
    """Flat momentum labels of a Z_Lx x Z_Ly x Z_Lz grid (z fastest, as numpy.ravel_multi_index), with + and - tables."""

    def __init__(self, shape):
        self.shape = tuple(int(x) for x in np.atleast_1d(shape))
        self.n = int(np.prod(self.shape))
        s = np.array(self.shape)
        c = np.array(np.unravel_index(np.arange(self.n), self.shape)).T
        tot = (c[:, None, :] + c[None, :, :]) % s
        self.add = np.ravel_multi_index(tuple(tot.transpose(2, 0, 1)), self.shape).astype(np.int64)
        self.neg = np.ravel_multi_index(tuple(((-c) % s).T), self.shape).astype(np.int64)

    def sub(self, a, b):
        return self.add[a, self.neg[b]]


class Model:
    """eps_p, f_p, flat momentum label k_p of each orbital, the grid shape, U, N_c (g = U/N_c) and E_core."""

    def __init__(self, eps, f, momentum, shape, U, cells=None, ecore=0.0):
        self.eps = np.asarray(eps, dtype=np.float64)
        self.f = np.asarray(f, dtype=np.float64)
        self.kp = np.asarray(momentum, dtype=np.int64)
        self.mom = Momentum(shape)
        self.K = len(self.eps)
        self.U = float(U)
        self.cells = int(cells) if cells is not None else self.mom.n
        self.g = self.U / self.cells
        self.ecore = float(ecore)
        assert self.f.shape == self.eps.shape == self.kp.shape
        assert self.kp.min() >= 0 and self.kp.max() < self.mom.n

    def g2e_coo(self):
        """Every momentum-allowed (pr|qs) as rows (p, r, q, s) and values: the export's convention, for checks."""
        K, m = self.K, self.mom
        p, r, q, s = np.meshgrid(*[np.arange(K)]*4, indexing='ij')
        ok = m.add[m.sub(self.kp[p], self.kp[r]), m.sub(self.kp[q], self.kp[s])] == 0
        idx = np.stack([p[ok], r[ok], q[ok], s[ok]], 1)
        f = self.f
        return idx, self.g*f[idx[:, 0]]*f[idx[:, 1]]*f[idx[:, 2]]*f[idx[:, 3]]


def load_npz(path):
    """The active-space export (eps, f, momentum, shape, U, cells, ecore) and its sector (n_up, n_down, target_q)."""
    z = np.load(path, allow_pickle=False)
    model = Model(z['eps'], z['f'], z['momentum'], z['shape'], float(z['U']), int(z['cells']), float(z['ecore']))
    sector = dict(n_up=int(z['n_up']), n_down=int(z['n_down']), q=int(z['target_q']))
    return model, sector, z


ORDERS = ('default', 'kx_shift', 'eps_k_asc', 'eps_asc')


def orbital_order(model, name):
    """The chain order (site p holds orbital order[p]) named `name`:
      default    the export order;
      kx_shift   the export order with k_x -> (k_x + s) mod L_x before sorting by momentum (stable, so orbitals of the
                 same momentum stay together in export order); s = 3 or `kx_shift:s`.  The momenta stay in contiguous
                 blocks of Z_Lx as in the default order, with the cut of the k_x ring moved;
      eps_k_asc  orbitals of the same momentum next to each other, the groups by their lowest eps ascending, eps ascending
                 inside a group;
      eps_asc    eps ascending."""
    K, eps, kp = model.K, model.eps, model.kp
    base, _, arg = name.partition(':')
    if base == 'default':
        order = np.arange(K)
    elif base == 'kx_shift':
        s = int(arg) if arg else 3
        c = np.array(np.unravel_index(kp, model.mom.shape))
        c[0] = (c[0] + s) % model.mom.shape[0]
        order = np.argsort(np.ravel_multi_index(tuple(c), model.mom.shape), kind='stable')
    elif base == 'eps_k_asc':
        groups = sorted(set(kp.tolist()), key=lambda k: (eps[kp == k].min(), k))
        order = np.concatenate([np.nonzero(kp == k)[0][np.argsort(eps[kp == k], kind='stable')] for k in groups])
    elif base == 'eps_asc':
        order = np.argsort(eps, kind='stable')
    else:
        raise ValueError(f'unknown orbital order {name!r} (one of {ORDERS})')
    order = np.asarray(order, dtype=np.int64)
    assert sorted(order.tolist()) == list(range(K))
    return order


# ------------------------------------------------------------------ local operators of one spatial orbital
def local_ops():
    cdu = np.zeros((4, 4)); cdu[1, 0] = 1.0; cdu[3, 2] = 1.0          # c+_u |d> = |ud>
    cdd = np.zeros((4, 4)); cdd[2, 0] = 1.0; cdd[3, 1] = -1.0         # c+_d |u> = c+_d c+_u |0> = -|ud>
    cd = (cdu, cdd); c = (cdu.T.copy(), cdd.T.copy())
    n = (np.diag([0.0, 1.0, 0.0, 1.0]), np.diag([0.0, 0.0, 1.0, 1.0]))
    return c, cd, n, np.eye(4), np.array([1.0, -1.0, -1.0, 1.0])


def site_charges(kappa, mom):
    """(n_up, n_down, k) added by the local states |0>, |u>, |d>, |ud> of an orbital of momentum kappa."""
    k2 = mom.add[kappa, kappa]
    return np.array([[0, 0, 0], [1, 0, kappa], [0, 1, kappa], [1, 1, k2]], dtype=np.int64)


def adjoint(key, mom):
    t = key[0]
    if t in ('I', 'H', 'G', 'N'):
        return key
    if t == 'D':                                                      # D_{st}(D)+ = D_{ts}(-D)
        return ('D', key[2], key[1], int(mom.neg[key[3]]))
    if t == 'F':
        return ('Fd',) + key[1:]
    if t == 'Fd':
        return ('F',) + key[1:]
    if t == 'A':
        return ('Ad',) + key[1:]
    if t == 'Ad':
        return ('A',) + key[1:]
    if t == 'Pd':
        return ('P',) + key[1:]
    if t == 'P':
        return ('Pd',) + key[1:]
    if t == 'T+':
        return ('T-',)
    if t == 'T-':
        return ('T+',)
    raise KeyError(key)


def charge(key, mom, kp_site=None):
    """(d n_up, d n_down, d k) that the operator of a channel adds to the state it acts on."""
    t = key[0]
    if t in ('I', 'H', 'G', 'N'):
        return (0, 0, 0)
    if t in ('F', 'Fd'):
        k, s = key[1], key[2]
        sg = 1 if t == 'Fd' else -1
        return (sg*(s == 0), sg*(s == 1), k if sg > 0 else int(mom.neg[k]))
    if t == 'D':
        s, u, D = key[1:]
        return (int(s == 0)-int(u == 0), int(s == 1)-int(u == 1), D)
    if t == 'Pd':
        return (1, 1, key[1])
    if t == 'P':
        return (-1, -1, int(mom.neg[key[1]]))
    if t in ('A', 'Ad'):
        k, s = key[1], key[2]
        sg = 1 if t == 'A' else -1
        return (sg*(s == 0), sg*(s == 1), k if sg > 0 else int(mom.neg[k]))
    if t == 'T+':
        return (1, -1, 0)
    if t == 'T-':
        return (-1, 1, 0)
    if t == 'Cd':
        return (int(key[2] == 0), int(key[2] == 1), int(kp_site[key[1]]))
    raise KeyError(key)


class SiteW:
    """The nonzero elements of one site tensor: W[a, b][s_out, s_in] = val, a a channel of the left cut, b of the right."""

    def __init__(self, a, b, so, si, val, na, nb):
        self.a, self.b, self.so, self.si = (np.ascontiguousarray(x, dtype=np.int32) for x in (a, b, so, si))
        self.val = np.ascontiguousarray(val, dtype=np.float64)
        self.na, self.nb = na, nb
        o = np.argsort(self.b, kind='stable')                         # grouped by the right channel (left growth)
        self.dst = tuple(np.ascontiguousarray(x[o]) for x in (self.a, self.so, self.si, self.val))
        self.dst_ptr = np.searchsorted(self.b[o], np.arange(nb+1)).astype(np.int64)
        o = np.argsort(self.a, kind='stable')                         # grouped by the left channel (right growth)
        self.src = tuple(np.ascontiguousarray(x[o]) for x in (self.b, self.so, self.si, self.val))
        self.src_ptr = np.searchsorted(self.a[o], np.arange(na+1)).astype(np.int64)


class MPO:
    """Channels of every cut (keys, charges) and the sparse site tensors; `outputs` are the channels of the last cut.
    adj, eta (optional, one array per cut): the index of the adjoint of every channel at the same cut (-1 if absent) and
    its sign in the Hermitian folding law L[adj(a)] = eta_a L[a]^T (-1 for odd channels).  None (the active-space MPO of
    build_mpo): the tables follow from the channel names (`adjoint`, ODD).  A model with its own build_mpo (e.g.
    edc.qcdmrg.lattice) always gives them."""

    def __init__(self, keys, charges, sites, outputs, adj=None, eta=None):
        self.keys, self.q, self.W, self.outputs = keys, charges, sites, outputs
        self.adj, self.eta = adj, eta
        self.K = len(sites)

    @property
    def DW(self):
        return [len(k) for k in self.keys]


def u_recurrence_step(add, kap, f, mom, tags, *, a_scale=1.0, k_targets=None, do_u=True, open_f=True):
    """Add the local composite-operator recurrences using caller-supplied channel names."""
    c, cd, n, _, _ = local_ops()
    add_k, Nc = mom.add, mom.n
    k2 = int(add_k[kap, kap])
    if open_f:
        for s in (0, 1):
            add(tags['F'](kap, s), ('I',), f, c[s], adj=True)
    if not do_u:
        return
    for s in (0, 1):
        for t in (0, 1):
            add(tags['D'](s, t, 0), ('I',), f*f, cd[s] @ c[t])
            for D in range(Nc):
                add(tags['D'](s, t, D), tags['Fd'](int(add_k[kap, D]), s), f, c[t])
                add(tags['D'](s, t, D), tags['F'](int(mom.sub(kap, D)), t), -f, cd[s])
    for P in range(Nc):
        kq = int(mom.sub(P, kap))
        add(tags['Pd'](P), tags['Fd'](kq, 0), f, cd[1], adj=True)
        add(tags['Pd'](P), tags['Fd'](kq, 1), -f, cd[0], adj=True)
    add(tags['Pd'](k2), ('I',), f*f, cd[0] @ cd[1], adj=True)
    for k in range(Nc) if k_targets is None else k_targets:
        for s in (0, 1):
            sb = 1-s; ss = 1.0 if s == 0 else -1.0; dst = tags['A'](k, s)
            kmk = int(mom.sub(k, kap))
            add(dst, tags['D'](sb, sb, kmk), a_scale*f, cd[s], adj=True)
            add(dst, tags['Fd'](k, s), a_scale*(f*f), n[sb], adj=True)
            if k == kap:
                add(dst, ('I',), a_scale*(f**3), n[sb] @ cd[s], adj=True)
            add(dst, tags['Pd'](int(add_k[k, kap])), a_scale*(ss*f), c[sb], adj=True)
            add(dst, tags['D'](s, sb, kmk), a_scale*(-f), cd[sb], adj=True)
            add(dst, tags['Fd'](k, sb), a_scale*(f*f), c[sb] @ cd[s], adj=True)
            add(dst, tags['F'](int(mom.sub(k2, k)), sb), a_scale*(-f*f), cd[sb] @ cd[s], adj=True)


def u_close_step(add, kap, f, e, g, h, ecore_p, mom, tags, *, a_close=None, do_u=True):
    c, cd, n, I4, _ = local_ops()
    H = ('H',); a = h*g; k2 = int(mom.add[kap, kap])
    loc = e*(n[0]+n[1]) + g*f**4*(n[0] @ n[1])
    add(H, ('I',), h, loc + (ecore_p*I4 if ecore_p is not None else 0.0))
    if do_u:
        add(H, tags['D'](0, 0, 0), a*f*f, n[1])
        add(H, tags['D'](1, 1, 0), a*f*f, n[0])
    for s in (0, 1):
        v = a*f if a_close is None else a_close
        add(H, tags['A'](kap, s), v, c[s])
        add(H, tags['Ad'](kap, s), -v, cd[s])
    if not do_u:
        return
    add(H, tags['Fd'](kap, 1), a*f**3, n[0] @ c[1])
    add(H, tags['F'](kap, 1), -a*f**3, n[0] @ cd[1])
    add(H, tags['Fd'](kap, 0), a*f**3, c[0] @ n[1])
    add(H, tags['F'](kap, 0), -a*f**3, cd[0] @ n[1])
    add(H, tags['Pd'](k2), -a*f*f, c[0] @ c[1])
    add(H, tags['P'](k2), a*f*f, cd[0] @ cd[1])
    add(H, tags['D'](0, 1, 0), a*f*f, c[0] @ cd[1])
    add(H, tags['D'](1, 0, 0), -a*f*f, cd[0] @ c[1])


def s2_step(add, s2):
    c, cd, _, _, _ = local_ops()
    tp, tm = cd[0] @ c[1], cd[1] @ c[0]
    add(('T+',), ('I',), 1.0, tp)
    add(('T-',), ('I',), 1.0, tm)
    add(('H',), ('T-',), s2, tp)
    add(('H',), ('T+',), s2, tm)
    add(('H',), ('I',), s2, tm @ tp)


_ACTIVE_TAGS = {tag: (lambda *args, tag=tag: (tag,) + args)
                for tag in ('F', 'Fd', 'D', 'Pd', 'P', 'A', 'Ad')}


def build_mpo(model, order=None, h=1.0, s2=0.0, s2_const=0.0, rdm=False, norm=False):
    """The MPO of h H + s2 (T- T+) + s2_const on the chain `order` (site p holds orbital order[p]; or a name of
    `orbital_order`).

    rdm=True: instead, outputs G(i, j, s) = c+_{i s} c_{j s} for the sites i <= j whose orbitals have the same momentum
    (the Delta k = 0 blocks of the one-body density matrix).  norm=True: the identity (output I).
    """
    K, mom = model.K, model.mom
    if isinstance(order, str):
        order = orbital_order(model, order)
    order = np.arange(K) if order is None else np.asarray(order, dtype=np.int64)
    assert sorted(order.tolist()) == list(range(K))
    kp_site = model.kp[order]
    c, cd, n, I4, Pd = local_ops()
    add_k, neg_k, Nc = mom.add, mom.neg, mom.n
    g = model.g
    use_h, use_s2 = (h != 0.0) and not (rdm or norm), (s2 != 0.0) and not (rdm or norm)
    prev = {('I',): 0}
    raw = []
    for p in range(K):
        o = order[p]; kap = int(kp_site[p]); f = float(model.f[o]); e = float(model.eps[o])
        k2 = int(add_k[kap, kap])
        E = []

        def add(dst, src, coef, y, adj=False):
            if coef == 0.0 or src not in prev:
                return
            E.append((dst, src, coef, y))
            if adj and adjoint(src, mom) in prev:                     # (X y)+ = (-1)^{|X||y|} X+ y+
                ps = src[0] in ODD; py = (dst[0] in ODD) != ps
                E.append((adjoint(dst, mom), adjoint(src, mom), -coef if (ps and py) else coef, y.T.copy()))

        for key in prev:                                              # every channel of L passes the site
            add(key, key, 1.0, I4)
        if not (rdm or norm):
            u_recurrence_step(add, kap, f, mom, _ACTIVE_TAGS)
        if use_h:
            u_close_step(add, kap, f, e, g, h, model.ecore if p == 0 else None, mom, _ACTIVE_TAGS)
        if use_s2:
            s2_step(add, s2)
        if (use_h or use_s2) and p == 0 and s2_const != 0.0:
            add(('H',), ('I',), s2_const, I4)
        if rdm:
            for s in (0, 1):
                add(('Cd', p, s), ('I',), 1.0, cd[s])
                add(('G', p, p, s), ('I',), 1.0, n[s])
                for key in prev:
                    if key[0] == 'Cd' and key[2] == s and kp_site[key[1]] == kap:
                        add(('G', key[1], p, s), key, 1.0, c[s])
        nxt = {}
        for dst, _, _, _ in E:
            if dst not in nxt:
                nxt[dst] = len(nxt)
        raw.append((prev, nxt, E))
        prev = nxt
    # outputs and backward pruning: keep the channels that reach an output
    if rdm:
        outputs = [k for k in prev if k[0] == 'G']
    elif norm:
        outputs = [('I',)]
    else:
        outputs = [('H',)]
    keep = set(o for o in outputs if o in prev)
    assert keep, 'the MPO has no output channel'
    kept = [None]*(K+1); kept[K] = keep
    for p in range(K-1, -1, -1):
        kept[p] = set(src for dst, src, _, _ in raw[p][2] if dst in kept[p+1])
    keys = [[k for k in raw[0][0] if k in kept[0]]] + [[k for k in raw[p][1] if k in kept[p+1]] for p in range(K)]
    if not (rdm or norm):
        keys[K] = outputs
    else:
        keys[K] = [o for o in outputs if o in keep]
    index = [{k: i for i, k in enumerate(ks)} for ks in keys]
    charges = [np.array([charge(k, mom, kp_site) for k in ks], dtype=np.int64).reshape(-1, 3) for ks in keys]
    sites = []
    for p in range(K):
        A, B, SO, SI, V = [], [], [], [], []
        for dst, src, coef, y in raw[p][2]:
            if dst not in index[p+1] or src not in index[p]:
                continue
            ym = y*Pd[None, :] if dst[0] in ODD else y                # y P^{parity of the result}
            so, si = np.nonzero(ym)
            A.append(np.full(len(so), index[p][src])); B.append(np.full(len(so), index[p+1][dst]))
            SO.append(so); SI.append(si); V.append(coef*ym[so, si])
        cat = lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t)
        sites.append(SiteW(cat(A, np.int32), cat(B, np.int32), cat(SO, np.int32), cat(SI, np.int32), cat(V, np.float64),
                           len(keys[p]), len(keys[p+1])))
    return MPO(keys, charges, sites, keys[K])
