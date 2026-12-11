"""Momentum-conserving hybrid-space Hubbard cylinder MPO."""
import math
import numpy as np

from .model import Momentum, MPO, SiteW, local_ops, u_recurrence_step, u_close_step, s2_step

def ky_preset(Ly, name):
    if name == 'asc':
        return list(range(Ly))
    if name == 'subgroup_paired':
        if Ly == 4:
            return [0, 2, 1, 3]
        if Ly == 6:
            return [0, 2, 4, 3, 1, 5]
        if Ly == 8:
            return [0, 4, 2, 6, 1, 7, 3, 5]
        if Ly % 2 == 0:
            ev = [0] + [m for k in range(2, Ly // 2, 2) for m in (k, Ly - k)]
            if (Ly // 2) % 2 == 0 and Ly // 2 not in ev:
                ev.insert(1, Ly // 2)
            od = [m for k in range(1, Ly // 2, 2) for m in (k, Ly - k)]
            if (Ly // 2) % 2 == 1 and Ly // 2 not in od:
                od.insert(0, Ly // 2)
            return ev + od
        return [0] + [m for k in range(1, (Ly + 1) // 2) for m in (k, Ly - k)]
    if name == 'bitrev':
        if Ly == 4:
            return [0, 2, 1, 3]
        if Ly == 6:
            return [0, 2, 4, 1, 3, 5]
        if Ly == 8:
            return [0, 4, 2, 6, 1, 5, 3, 7]
        return ky_preset(Ly, 'subgroup_paired')
    if name == 'afm_paired':
        assert Ly % 2 == 0
        h = Ly // 2
        return [m for k in range(h) for m in (k, k + h)]
    raise ValueError(f'unknown ky_order {name!r}')


HYB_ODD = frozenset(('HF', 'HFd', 'HR', 'HRd'))
FORBIDDEN_ACTIVE = frozenset(('F', 'Fd', 'A', 'Ad', 'Cd', 'D', 'P', 'Pd', 'G', 'N'))


def hyb_adjoint(key, mom):
    t = key[0]
    if t in ('I', 'H'):
        return key
    if t == 'T+':
        return ('T-',)
    if t == 'T-':
        return ('T+',)
    if t == 'HF':
        return ('HFd',) + key[1:]
    if t == 'HFd':
        return ('HF',) + key[1:]
    if t == 'HR':
        return ('HRd',) + key[1:]
    if t == 'HRd':
        return ('HR',) + key[1:]
    if t == 'HD':
        return ('HD', key[2], key[1], int(mom.neg[key[3]]))
    if t == 'HPd':
        return ('HP',) + key[1:]
    if t == 'HP':
        return ('HPd',) + key[1:]
    raise KeyError(key)


def hyb_charge(key, mom):
    tag = key[0]
    if tag in ('I', 'H'):
        return (0, 0, 0)
    if tag in ('T+', 'T-'):
        return (1, -1, 0) if tag == 'T+' else (-1, 1, 0)
    if tag in ('HF', 'HFd', 'HR', 'HRd'):
        _, _, k, s = key
        sign = 1 if tag in ('HFd', 'HR') else -1
        return (sign * (s == 0), sign * (s == 1), k if sign > 0 else int(mom.neg[k]))
    if tag == 'HD':
        _, s, t, d = key
        return (int(s == 0) - int(t == 0), int(s == 1) - int(t == 1), d)
    if tag == 'HPd':
        return (1, 1, key[1])
    if tag == 'HP':
        return (-1, -1, int(mom.neg[key[1]]))
    raise KeyError(key)


def build_hybrid_mpo(Lx, Ly, t=1.0, tp=0.0, tpp=0.0, U=0.0, pbc_x=False, theta_y=0.0,
                     ky_order='subgroup_paired', col_order='col', eps_col=None,
                     h=1.0, s2=0.0, s2_const=0.0, order=None, norm=False):
    mom = Momentum((Ly,))
    c, cd, n, I4, Pd = local_ops()
    requested_order = order
    pi_ky = ky_preset(Ly, ky_order) if isinstance(ky_order, str) else list(ky_order)
    if col_order == 'col':
        order = np.array([x * Ly + m for x in range(Lx) for m in pi_ky], dtype=np.int64)
    elif col_order == 'snake':
        order = np.array([x * Ly + m for x in range(Lx) for m in (pi_ky if x % 2 == 0 else pi_ky[::-1])], dtype=np.int64)
    else:
        raise ValueError(col_order)
    if requested_order is not None:
        order = np.asarray(requested_order, dtype=np.int64)
        if sorted(order.tolist()) != list(range(Lx * Ly)) or any(int(order[p]) // Ly != p // Ly for p in range(Lx * Ly)):
            raise ValueError('hybrid order must preserve contiguous, increasing columns')
    K = Lx * Ly
    if norm:
        _, _, _, ident, _ = local_ops()
        so, si = np.nonzero(ident)
        z = np.zeros(len(so), dtype=np.int32)
        sites = [SiteW(z, z, so, si, ident[so, si], 1, 1) for _ in range(K)]
        return MPO([[('I',)] for _ in range(K+1)], [np.zeros((1, 3), dtype=np.int64) for _ in range(K+1)], sites, [('I',)], adj=[np.zeros(1, dtype=np.int64) for _ in range(K+1)], eta=[np.ones(1) for _ in range(K+1)])
    m_arr = np.arange(Ly, dtype=np.float64)
    kt = (2.0 * math.pi * m_arr - float(theta_y)) / Ly
    eps_0 = np.zeros((Lx, Ly), dtype=np.float64)
    for x in range(Lx):
        mu = float(eps_col[x]) if eps_col is not None else 0.0
        eps_0[x] = mu - 2.0 * t * np.cos(kt) - 2.0 * tpp * np.cos(2.0 * kt)
    # Inter-column hopping table matching vector_bonds image summation
    t_col = {}
    t1 = t + 2.0 * tp * np.cos(kt)
    for x in range(Lx):
        nx = x + 1
        if nx >= Lx:
            if pbc_x:
                nx %= Lx
            else:
                nx = -1
        if nx >= 0:
            assert nx != x
            key = (min(x, nx), max(x, nx))
            t_col[key] = t_col.get(key, np.zeros(Ly)) + t1
        if tpp != 0.0:
            nx2 = x + 2
            if nx2 >= Lx:
                if pbc_x:
                    nx2 %= Lx
                else:
                    nx2 = -1
            if nx2 >= 0:
                assert nx2 != x
                key2 = (min(x, nx2), max(x, nx2))
                t_col[key2] = t_col.get(key2, np.zeros(Ly)) + tpp
    T_out = {}
    for (x1, x2), arr in t_col.items():
        for k in range(Ly):
            if abs(arr[k]) > 0.0:
                T_out.setdefault((x1, k), []).append(x2)
    for lst in T_out.values():
        lst.sort()

    use_h = (h != 0.0)
    use_s2 = (s2 != 0.0)
    do_u = use_h and (U != 0.0)
    g = float(U) / Ly

    prev = {('I',)}
    T_sites = []
    for p in range(K):
        x = int(order[p] // Ly)
        j = p % Ly
        kap = int(order[p] % Ly)
        rem_k = [int(order[x * Ly + jp] % Ly) for jp in range(j + 1, Ly)]
        mat_map = {}

        def add(dst, src, coef, y, adj=False):
            if coef == 0.0 or src not in prev:
                return
            k_pair = (src, dst)
            mat_map[k_pair] = mat_map.get(k_pair, 0.0) + coef * y
            if adj:
                asrc = hyb_adjoint(src, mom)
                if asrc in prev:
                    adst = hyb_adjoint(dst, mom)
                    ps = src[0] in HYB_ODD
                    py = (dst[0] in HYB_ODD) != ps
                    c_adj = -coef if (ps and py) else coef
                    apair = (asrc, adst)
                    mat_map[apair] = mat_map.get(apair, 0.0) + c_adj * y.T.copy()

        # Pass-through
        for key in list(prev):
            tag = key[0]
            if tag in ('I', 'H', 'T+', 'T-'):
                add(key, key, 1.0, I4)
            elif tag in ('HD', 'HP', 'HPd'):
                if j < Ly - 1:
                    add(key, key, 1.0, I4)
            elif tag in ('HR', 'HRd'):
                if key[2] != kap:
                    add(key, key, 1.0, I4)
            elif tag in ('HF', 'HFd'):
                if j < Ly - 1:
                    add(key, key, 1.0, I4)
                else:
                    x1, k, s = key[1], key[2], key[3]
                    targets = T_out.get((x1, k), [])
                    if (x + 1) in targets and use_h:
                        coef = -h * float(t_col[(x1, x + 1)][k])
                        dst_tag = 'HR' if tag == 'HFd' else 'HRd'
                        add((dst_tag, x + 1, k, s), key, coef, I4)
                    if any(x2 > x + 1 for x2 in targets):
                        add(key, key, 1.0, I4)

        # Last site of column x: direct opening into HR(x+1, kap, s)
        if j == Ly - 1 and use_h:
            targets_cur = T_out.get((x, kap), [])
            if (x + 1) in targets_cur:
                coef = -h * float(t_col[(x, x + 1)][kap])
                for s in (0, 1):
                    add(('HR', x + 1, kap, s), ('I',), coef, cd[s])
                    add(('HRd', x + 1, kap, s), ('I',), coef, c[s])

        tags = {
            'F': lambda k, s, x=x: ('HF', x, k, s),
            'Fd': lambda k, s, x=x: ('HFd', x, k, s),
            'D': lambda s, t_, D: ('HD', s, t_, D),
            'Pd': lambda P: ('HPd', P),
            'P': lambda P: ('HP', P),
            'A': lambda k, s, x=x: ('HR', x, k, s),
            'Ad': lambda k, s, x=x: ('HRd', x, k, s),
        }
        open_f = (j < Ly - 1) or any(x2 > x + 1 for x2 in T_out.get((x, kap), []))
        u_recurrence_step(add, kap, 1.0, mom, tags,
                          a_scale=h * g, k_targets=sorted(rem_k), do_u=(do_u and j < Ly - 1), open_f=open_f)
        if use_h:
            u_close_step(add, kap, 1.0, float(eps_0[x, kap]), g, h, None, mom, tags, a_close=1.0, do_u=do_u)
        if use_s2:
            s2_step(add, s2)
        if (use_h or use_s2) and p == 0 and s2_const != 0.0:
            add(('H',), ('I',), s2_const, I4)

        T_sites.append(mat_map)
        prev = {dst for (_, dst), m in mat_map.items() if np.any(m)}

    # Forward & backward pruning
    fwd = [set() for _ in range(K + 1)]
    fwd[0] = {('I',)}
    for p in range(K):
        fwd[p + 1] = {dst for (src, dst), m in T_sites[p].items() if src in fwd[p] and np.any(m)}
    bwd = [set() for _ in range(K + 1)]
    bwd[K] = {('H',)}
    assert ('H',) in fwd[K]
    for p in range(K - 1, -1, -1):
        bwd[p] = {src for (src, dst), m in T_sites[p].items()
                  if src in fwd[p] and dst in bwd[p + 1] and np.any(m)}

    keys = [sorted(bwd[c], key=lambda k: (k[0], k[1:])) for c in range(K + 1)]
    for ks in keys:
        for k in ks:
            assert k[0] not in FORBIDDEN_ACTIVE, f'forbidden active tag {k}'
    index = [{k: i for i, k in enumerate(ks)} for ks in keys]
    adj = [np.array([index[c].get(hyb_adjoint(k, mom), -1) for k in keys[c]], dtype=np.int64) for c in range(K + 1)]
    eta = [np.array([-1.0 if k[0] in HYB_ODD else 1.0 for k in keys[c]], dtype=np.float64) for c in range(K + 1)]
    for c in range(1, K):
        assert np.all(adj[c] >= 0), f'unpaired channel at cut {c}'

    charges = [np.asarray([hyb_charge(k, mom) for k in ks], dtype=np.int64).reshape(-1, 3) for ks in keys]
    sites = []
    for p in range(K):
        A, B, SO, SI, V = [], [], [], [], []
        for (src, dst), matrix in sorted(T_sites[p].items()):
            if src not in index[p] or dst not in index[p+1]:
                continue
            ym = matrix * Pd[None, :] if dst[0] in HYB_ODD else matrix
            so, si = np.nonzero(ym)
            A.append(np.full(len(so), index[p][src])); B.append(np.full(len(so), index[p+1][dst]))
            SO.append(so); SI.append(si); V.append(ym[so, si])
        cat = lambda x, typ: np.concatenate(x).astype(typ) if x else np.zeros(0, typ)
        sites.append(SiteW(cat(A, np.int32), cat(B, np.int32), cat(SO, np.int32), cat(SI, np.int32), cat(V, np.float64), len(keys[p]), len(keys[p+1])))
    return MPO(keys, charges, sites, keys[K], adj=adj, eta=eta)


class HybridHubbardCylinder:
    """Hubbard cylinder in the real-x, momentum-y basis."""
    branch_tol = 0.05

    def __init__(self, Lx, Ly, *, t=1.0, tp=0.0, tpp=0.0, U=0.0, pbc_x=False,
                 pbc_y=True, theta_y=0.0, ky_order='subgroup_paired', eps_col=None):
        self.Lx, self.Ly = int(Lx), int(Ly)
        if self.Lx < 1 or self.Ly < 2 or not pbc_y or (pbc_x and self.Lx < 2):
            raise ValueError('invalid cylinder dimensions or boundary conditions')
        if tpp != 0 and (self.Ly <= 2 or (pbc_x and self.Lx <= 2)):
            raise ValueError('tpp creates self-bonds for this geometry')
        self.t, self.tp, self.tpp, self.U = map(float, (t, tp, tpp, U))
        self.pbc_x, self.theta_y, self.ky_order = bool(pbc_x), float(theta_y), ky_order
        self.K = self.Lx*self.Ly
        self.mom = Momentum((self.Ly,))
        self.kp = np.tile(np.arange(self.Ly, dtype=np.int64), self.Lx)
        self.column_of = np.repeat(np.arange(self.Lx), self.Ly)
        self.eps_col = np.zeros(self.Lx) if eps_col is None else np.asarray(eps_col, dtype=np.float64).copy()
        if self.eps_col.shape != (self.Lx,):
            raise ValueError('eps_col must have shape (Lx,)')
        self._ky_order()

    def _ky_order(self):
        if isinstance(self.ky_order, str):
            if self.ky_order == 'energy':
                k = (2*np.pi*np.arange(self.Ly)-self.theta_y)/self.Ly
                result = np.argsort(-2*self.t*np.cos(k)-2*self.tpp*np.cos(2*k), kind='stable').tolist()
            else:
                result = ky_preset(self.Ly, self.ky_order)
        else:
            result = list(self.ky_order)
        if sorted(result) != list(range(self.Ly)):
            raise ValueError('ky_order must be a permutation')
        return result

    def orbital_order(self, name):
        if name not in ('default', 'col', 'snake'):
            raise ValueError('unknown hybrid order')
        ky = self._ky_order()
        return np.asarray([x*self.Ly + m for x in range(self.Lx)
                           for m in (ky[::-1] if name == 'snake' and x % 2 else ky)], dtype=np.int64)

    def build_mpo(self, order=None, h=1.0, s2=0.0, s2_const=0.0, rdm=False, norm=False):
        if rdm:
            raise NotImplementedError('use obs.green for the one-body density matrix')
        if isinstance(order, str):
            order = self.orbital_order(order)
        if order is None:
            order = self.orbital_order('col')
        return build_hybrid_mpo(self.Lx, self.Ly, t=self.t, tp=self.tp, tpp=self.tpp, U=self.U,
                                pbc_x=self.pbc_x, theta_y=self.theta_y, ky_order=self._ky_order(),
                                eps_col=self.eps_col, h=h, s2=s2, s2_const=s2_const, order=order, norm=norm)

    def branch_obs(self, eng):
        from .obs import rung_density
        return rung_density(eng)

    def neel(self, n_up, n_down, q=0, pattern='fermi', stripe_lambda=None):
        if pattern != 'fermi' or stripe_lambda is not None:
            raise ValueError('only the fermi initial determinant is supported')
        nu, nd = int(n_up), int(n_down)
        if not (0 <= nu <= self.K and 0 <= nd <= self.K):
            raise ValueError('invalid particle count')
        k = (2*np.pi*np.arange(self.Ly)-self.theta_y)/self.Ly
        column_eps = np.zeros(self.Lx) if self.eps_col is None else np.asarray(self.eps_col)
        eps = column_eps[:, None] - 2*self.t*np.cos(k) - 2*self.tpp*np.cos(2*k)
        states = {(0, 0, 0): (0.0, (), ())}
        for orbital in range(self.K):
            m, e = orbital % self.Ly, float(eps.flat[orbital])
            nxt = {}
            for (u, d, momentum), (cost, up, down) in states.items():
                for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    if u+a > nu or d+b > nd:
                        continue
                    key = (u+a, d+b, (momentum+(a+b)*m) % self.Ly)
                    val = (cost+(a+b)*e, up+((orbital,) if a else ()), down+((orbital,) if b else ()))
                    if key not in nxt or val[0] < nxt[key][0]:
                        nxt[key] = val
            states = nxt
        state = states.get((nu, nd, int(q) % self.Ly))
        if state is None:
            raise ValueError('empty momentum sector')
        _, up, down = state
        out = [(list(up), list(down))]
        if nu == nd and up != down:
            out.append((list(down), list(up)))
        return out


