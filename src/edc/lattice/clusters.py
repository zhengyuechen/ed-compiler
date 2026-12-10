#!/usr/bin/env python3
"""Periodic clusters of the square, triangular, honeycomb and kagome lattices for the ED engines.

Coordinates are lattice coordinates (x, y) = x a1 + y a2 of the Bravais lattice (square: a1 = (1, 0), a2 = (0, 1);
hexagonal lattices: a1 = (1, 0), a2 = (1/2, sqrt3/2)); basis sites carry fractional offsets chosen so that the point
group acts about the origin (hexagon centres for honeycomb and kagome).  A cluster is the Bravais lattice modulo the
integer vectors A1, A2 (columns of M).

Interface used by edc.ed.gpu_lean.GPULean and edc.ed.k (same as edc.lattice.square.Cluster):
  N, n1, m, nblocks, tx, ty (site permutations for one step along a1, a2), point_ops(), point_perm(name), momenta(),
  little_group(k), irrep_table(k) -> {name: {op: character}} (all 1D irreps of the little group), group(k, irrep, ops).
Momenta are lattice-reduced: k = (k1, k2) with phase k1 per step along a1 and k2 per step along a2.
Sites are numbered sublattice-major and along tx orbits: index = (s m + j) n1 + i for basis site s at cell tx^i ty^j 0,
so tx is a rotation by one bit inside each of the nblocks = nb m blocks of n1 bits."""
import cmath, math, itertools
from fractions import Fraction as Fr
import numpy as np
import edc

CACHE = True                    # switch for host-only comparisons

S3 = math.sqrt(3)
KINDS = {
    'square': dict(cart=np.array([[1.0, 0.0], [0.0, 1.0]]).T, basis=[(Fr(0), Fr(0))],
                   gens={'C4': ((0, -1), (1, 0)), 'Mx': ((-1, 0), (0, 1))}, order=4),
    'triangular': dict(cart=np.array([[1.0, 0.0], [0.5, S3/2]]).T, basis=[(Fr(0), Fr(0))],
                       gens={'C6': ((0, -1), (1, 1)), 'My': ((1, 1), (0, -1))}, order=6),
    'honeycomb': dict(cart=np.array([[1.0, 0.0], [0.5, S3/2]]).T, basis=[(Fr(1, 3), Fr(1, 3)), (Fr(2, 3), Fr(2, 3))],
                      gens={'C6': ((0, -1), (1, 1)), 'My': ((1, 1), (0, -1))}, order=6),
    'kagome': dict(cart=np.array([[1.0, 0.0], [0.5, S3/2]]).T, basis=[(Fr(1, 2), Fr(0)), (Fr(0), Fr(1, 2)), (Fr(1, 2), Fr(1, 2))],
                   gens={'C6': ((0, -1), (1, 1)), 'My': ((1, 1), (0, -1))}, order=6),
    # CuO2 plane (three-band Emery model): Cu at the cell origin, O_x at (1/2, 0), O_y at (0, 1/2); sites Cu 0..Nc-1,
    # O_x Nc..2Nc-1, O_y 2Nc..3Nc-1 (sublattice-major).  The model lives in edc.hubbard.emery.
    'cuo2': dict(cart=np.array([[1.0, 0.0], [0.0, 1.0]]).T, basis=[(Fr(0), Fr(0)), (Fr(1, 2), Fr(0)), (Fr(0), Fr(1, 2))],
                 gens={'C4': ((0, -1), (1, 0)), 'Mx': ((-1, 0), (0, 1))}, order=4),
}


def _point_group(kind):
    """All point operations as integer matrices (lattice coordinates), named Rn (rotation by n steps of 2 pi/order)
    and Sn (Rn followed by the generating mirror)."""
    d = KINDS[kind]
    rname = 'C4' if d['order'] == 4 else 'C6'
    mname = [k for k in d['gens'] if k != rname][0]
    R, Mi = np.array(d['gens'][rname]), np.array(d['gens'][mname])
    ops = {}
    P = np.eye(2, dtype=np.int64)
    for n in range(d['order']):
        ops[f'R{n}'] = P.copy()
        ops[f'S{n}'] = (P @ Mi).astype(np.int64)
        P = (R @ P).astype(np.int64)
    ops['E'] = ops.pop('R0')
    return ops


def _root12(v):
    """The exact 12th root of unity nearest to v (characters of 1D irreps of C6v/C4v subgroups are 12th roots)."""
    m = round(cmath.phase(v)*12/(2*math.pi)) % 12
    return {0: 1+0j, 3: 1j, 6: -1+0j, 9: -1j}.get(m, cmath.exp(2j*math.pi*m/12))


class LatticeCluster:
    def __init__(self, kind, A1, A2):
        self.kind = kind
        d = KINDS[kind]
        self.cart, self.basis = d['cart'], d['basis']
        self.nb = len(self.basis)
        self.M = np.array([A1, A2], dtype=np.int64).T
        self.Nc = int(abs(round(np.linalg.det(self.M))))
        self.N = self.Nc*self.nb
        self.Minv = np.linalg.inv(self.M.astype(float))
        n1 = 1
        while self.red(n1, 0) != (0, 0):
            n1 += 1
        self.n1, self.m = n1, self.Nc//n1
        self.nblocks = self.nb*self.m
        cells = {}
        for j in range(self.m):
            for i in range(n1):
                c = self.red(i, j)
                assert c not in cells
                cells[c] = j*n1+i
        assert len(cells) == self.Nc
        self.cells = cells
        self.cell_of = {v: k for k, v in cells.items()}
        self.tx = [self.site(*self._shift(t, 1, 0)) for t in range(self.N)]
        self.ty = [self.site(*self._shift(t, 0, 1)) for t in range(self.N)]
        self.ops = _point_group(kind)

    # ---------------------------------------------------------- geometry
    def red(self, x, y):
        f = self.Minv @ np.array([x, y], float)
        fl = np.floor(f+1e-9)
        r = np.array([x, y])-self.M @ fl.astype(np.int64)
        return int(r[0]), int(r[1])

    def site(self, s, x, y):
        """Index of basis site s in the cell at lattice coordinates (x, y)."""
        return s*self.Nc+self.cells[self.red(x, y)]

    def where(self, t):
        s, c = divmod(t, self.Nc)
        x, y = self.cell_of[c]
        return s, x, y

    def _shift(self, t, dx, dy):
        s, x, y = self.where(t)
        return s, x+dx, y+dy

    def position(self, t):
        """Fractional lattice coordinates of site t (cell + basis offset)."""
        s, x, y = self.where(t)
        return (x+self.basis[s][0], y+self.basis[s][1])

    def cartesian(self, t):
        p = self.position(t)
        return self.cart @ np.array([float(p[0]), float(p[1])])

    def _site_at(self, px, py):
        """Site at fractional lattice coordinates (exact Fractions)."""
        for s, (bx, by) in enumerate(self.basis):
            fx, fy = px-bx, py-by
            if fx.denominator == 1 and fy.denominator == 1:
                return self.site(s, int(fx), int(fy))
        raise ValueError('not a lattice site')

    def is_bipartite(self):
        """Square-lattice kinds (square, cuo2): True when the checkerboard sign (-1)^(x+y) of the cells is single valued on
        the torus, i.e. both A1 and A2 have an even x + y."""
        if self.kind not in ('square', 'cuo2'):
            raise ValueError(f'is_bipartite: square-lattice kinds only, not {self.kind}')
        return all(int(self.M[0, c]+self.M[1, c]) % 2 == 0 for c in range(2))

    def bonds(self, shell):
        """Pairs (a, b), a < b, at the shell-th smallest distance (1 = nearest neighbours), with periodic images."""
        L = 3
        dists = set()
        imgs = [self.M @ np.array([u, v]) for u in range(-L, L+1) for v in range(-L, L+1)]
        pos = [self.cartesian(t) for t in range(self.N)]
        cand = {}
        for a in range(self.N):
            for b in range(self.N):
                for I in imgs:
                    dvec = pos[b]+self.cart @ I-pos[a]
                    dd = round(float(np.hypot(*dvec)), 9)
                    if dd > 1e-9:
                        dists.add(dd)
                        if a < b:
                            cand.setdefault(dd, set()).add((a, b))
        shells = sorted(dists)
        return sorted(cand.get(shells[shell-1], set()))

    def heisenberg(self, *J):
        """Heisenberg model with couplings J[0] (nearest), J[1] (next shell), ... ."""
        m = edc.SpinHalfModel(self.N)
        for sh, Jv in enumerate(J, start=1):
            if Jv:
                for a, b in self.bonds(sh):
                    m.heisenberg(a, b, Jv)
        return m

    # ---------------------------------------------------------- symmetry
    def _uncached_point_ops(self):
        """Point operations that map the cluster onto itself (and the lattice with its basis onto itself)."""
        ok = []
        for name, R in self.ops.items():
            if all(self.red(*(R @ self.M[:, c])) == (0, 0) for c in range(2)):
                try:
                    self.point_perm(name)
                    ok.append(name)
                except ValueError:
                    pass
        return ok

    def _uncached_point_perm(self, name):
        R = self.ops[name]
        perm = []
        for t in range(self.N):
            px, py = self.position(t)
            qx = int(R[0, 0])*px+int(R[0, 1])*py; qy = int(R[1, 0])*px+int(R[1, 1])*py
            perm.append(self._site_at(qx, qy))
        assert sorted(perm) == list(range(self.N))
        return perm

    def momenta(self):
        """All allowed lattice-reduced momenta k = 2 pi M^{-T} n mod 2 pi."""
        G = 2*math.pi*np.linalg.inv(self.M.astype(float)).T
        ks = {}
        for a in range(-self.Nc, self.Nc+1):
            for b in range(-self.Nc, self.Nc+1):
                k = G @ np.array([a, b], float)
                key = tuple(round((v % (2*math.pi))/(2*math.pi)*self.Nc*4) % (self.Nc*4) for v in k)
                ks.setdefault(key, tuple(float(v % (2*math.pi)) for v in k))
                if len(ks) == self.Nc:
                    return sorted(ks.values())
        return sorted(ks.values())

    def act_k(self, name, k):
        """Image of a lattice-reduced momentum under a point operation: k -> R^{-T} k."""
        R = self.ops[name]
        return np.linalg.inv(R.astype(float)).T @ np.array(k, float)

    def _uncached_little_group(self, k):
        out = []
        for name in self.point_ops():
            d = (self.act_k(name, k)-np.array(k))/(2*math.pi)
            if np.allclose(d, np.round(d), atol=1e-9):
                out.append(name)
        return sorted(out, key=lambda o: (o != 'E', o))

    def _uncached__mul(self, a, b):
        P = self.ops[a] @ self.ops[b]
        for n, R in self.ops.items():
            if np.array_equal(R, P):
                return n
        raise ValueError

    def _uncached_irrep_table(self, k, allowed=None):
        """All one-dimensional irreps of the little group of k (or of its subgroup made of the `allowed` operations),
        as {name: {op: character}}; names 'X0', 'X1', ... with 'X0' the trivial irrep."""
        H = [o for o in self.little_group(k) if allowed is None or o in allowed]
        gens = []
        span = {'E'}
        for o in H:
            if o not in span:
                gens.append(o)
                span = {'E'}
                frontier = ['E']
                while frontier:
                    a = frontier.pop()
                    for g in gens:
                        c = self._mul(g, a)
                        if c not in span:
                            span.add(c); frontier.append(c)
        roots = [cmath.exp(2j*math.pi*q/12) for q in range(12)]
        found = []
        for vals in itertools.product(roots, repeat=len(gens)):
            chi = {'E': 1.0+0j}
            for g, v in zip(gens, vals):
                chi[g] = v
            frontier = list(chi)
            ok = True
            while frontier and ok:
                a = frontier.pop()
                for g in gens:
                    c = self._mul(g, a)
                    v = chi[g]*chi[a]
                    if c in chi:
                        if abs(chi[c]-v) > 1e-9:
                            ok = False; break
                    else:
                        chi[c] = v; frontier.append(c)
            if not ok or len(chi) != len(H):
                continue
            if all(abs(chi[self._mul(a, b)]-chi[a]*chi[b]) < 1e-9 for a in H for b in H):
                key = tuple(round(chi[o].real, 9)+1j*round(chi[o].imag, 9) for o in H)
                if key not in [f[0] for f in found]:
                    found.append((key, {o: _root12(chi[o]) for o in H}))
        found.sort(key=lambda f: (any(abs(v-1) > 1e-9 for v in f[0]), [(-v.real, -v.imag) for v in f[0]]))
        return {f'X{i}': f[1] for i, f in enumerate(found)}

    def _cached(self, key, make):
        if not CACHE:
            return make()
        memo = self.__dict__.setdefault('_memo', {})
        if key not in memo:
            memo[key] = make()
        return memo[key]

    def point_ops(self):
        return list(self._cached(('point_ops',), self._uncached_point_ops))

    def point_perm(self, name):
        def make():
            try:
                return True, tuple(self._uncached_point_perm(name))
            except ValueError as e:
                return False, e.args
        ok, result = self._cached(('point_perm', name), make)
        if not ok:
            raise ValueError(*result)
        return list(result)

    def _mul(self, a, b):
        return self._cached(('mul', a, b), lambda: self._uncached__mul(a, b))

    def little_group(self, k):
        key = ('little_group', tuple(float(v) for v in k))
        return list(self._cached(key, lambda: self._uncached_little_group(k)))

    def irrep_table(self, k, allowed=None):
        allowed = None if allowed is None else tuple(allowed)
        key = ('irrep_table', tuple(float(v) for v in k), allowed)
        table = self._cached(key, lambda: self._uncached_irrep_table(k, allowed))
        return {name: dict(chars) for name, chars in table.items()}

    def rotations(self):
        return ['E']+[o for o in self.ops if o.startswith('R')]

    def group(self, k, irrep='X0', ops=None, allowed=None):
        table = self.irrep_table(k, allowed)[irrep]
        ops = ops if ops is not None else [o for o in self.little_group(k) if o in table]
        assert ops[0] == 'E'
        def translations():
            rows = []
            for j in range(self.m):
                for i in range(self.n1):
                    p = np.arange(self.N)
                    for _ in range(j): p = np.asarray(self.ty)[p]
                    for _ in range(i): p = np.asarray(self.tx)[p]
                    rows.append(p)
            return np.asarray(rows)
        def make_perms():
            trans = self._cached(('translations',), translations)
            perms = np.concatenate([trans[:, self.point_perm(name)] for name in ops])
            assert len({tuple(p) for p in perms}) == len(perms)
            return perms
        perms = self._cached(('group_perms', tuple(ops)), make_perms).tolist()
        chars = [complex(table[name])*cmath.exp(-1j*(k[0]*i+k[1]*j))
                 for name in ops for j in range(self.m) for i in range(self.n1)]
        return perms, chars, ops[:]


class NoSymmetry(LatticeCluster):
    """The same cluster with the identity as its only symmetry: group() returns the identity, so SubEngine works in the
    plain S^z basis (one block per sector; the spin flip at S^z = 0 is still available).  For couplings that break the
    lattice symmetry, e.g. random bonds."""

    def group(self, k=(0.0, 0.0), irrep='A', ops=None, allowed=None):
        return [list(range(self.N))], [1.0+0j], ['E']


def bond_disorder(cl, sigma, draw, seed=20261208, shell=1):
    """Weak bond disorder on the shell-th neighbour bonds of cl: (bonds, u, w) with bonds in the order of cl.bonds(shell),
    base draws u_b uniform in [-1, 1] from numpy's default_rng([seed, draw]) (the same for every sigma) and weights
    w_b = 1 + sqrt(3) sigma u_b (mean 1, standard deviation sigma)."""
    bl = [tuple(int(v) for v in b) for b in cl.bonds(shell)]
    u = np.random.default_rng([seed, draw]).uniform(-1.0, 1.0, len(bl))
    return bl, u, 1.0 + math.sqrt(3.0)*sigma*u


class TriangularCylinder:
    """Open triangular-lattice cylinder W x L (the YC convention of the XTRG literature): site (x, y) = x W + y with
    x = 0..L-1 along a1 (open) and y = 0..W-1 along a2 (periodic, untwisted); bonds a1, a2 and a2 - a1.  The ends are
    the two slanted columns of W sites.  Symmetry: translations T_y (Z_W) and the inversion (x, y) -> (L-1-x, -y)
    (D_W in all, order 2W).  Blocks: k_y = 2 pi m / W; at k_y = 0 and pi the inversion parity 'A' (+1) or 'B' (-1),
    elsewhere translations only ('T'), the pair (k, -k) counted once with multiplicity 2."""
    kind = 'triangular-cylinder'
    nb = 1

    def __init__(self, W, L):
        assert W >= 3 and L >= 1
        self.W, self.L = int(W), int(L); self.N = self.W*self.L; self.Nc = self.W
        self.coord = [(t//self.W, t % self.W) for t in range(self.N)]

    def site(self, x, y):
        return x*self.W + y % self.W

    def where(self, t):
        return (0,)+self.coord[t]

    def bonds(self, shell=1):
        assert shell == 1, 'nearest neighbours only'
        W, L = self.W, self.L; out = set()
        for x in range(L):
            for y in range(W):
                a = self.site(x, y)
                for x2, y2 in ((x+1, y), (x, y+1), (x-1, y+1)):
                    if 0 <= x2 < L:
                        b = self.site(x2, y2); out.add((min(a, b), max(a, b)))
        return sorted(out)

    def heisenberg(self, *J):
        m = edc.SpinHalfModel(self.N)
        if J and J[0]:
            for a, b in self.bonds(1):
                m.heisenberg(a, b, J[0])
        assert all(v == 0 for v in J[1:]), 'nearest neighbours only'
        return m

    def translation(self, j):
        return [self.site(x, y+j) for x, y in self.coord]

    def inversion(self):
        return [self.site(self.L-1-x, -y) for x, y in self.coord]

    def group(self, k, irrep='T', ops=None, allowed=None):
        ky = float(k[1]); W = self.W
        T = [self.translation(j) for j in range(W)]
        chars = [cmath.exp(-1j*ky*j) for j in range(W)]
        if irrep == 'T':
            return T, chars, ['E']
        assert irrep in ('A', 'B') and abs(math.sin(ky)) < 1e-12, 'inversion parity only at k_y = 0, pi'
        I = self.inversion(); p = 1.0 if irrep == 'A' else -1.0
        return T + [[t[I[s]] for s in range(self.N)] for t in T], chars + [c*p for c in chars], ['E', 'I']

    def blocks(self, nup):
        """(k, irrep, flip, point_ops, multiplicity) covering the sector with nup up spins."""
        out = []; fl = (1, -1) if 2*nup == self.N else (0,)
        for m in range(self.W//2 + 1):
            ky = 2*math.pi*m/self.W
            if m == 0 or 2*m == self.W:
                out += [((0.0, ky), ir, f, None, 1) for ir in ('A', 'B') for f in fl]
            else:
                out += [((0.0, ky), 'T', f, None, 2) for f in fl]
        return out


class TriangularCylinderNoSymmetry(TriangularCylinder):
    def group(self, k=(0.0, 0.0), irrep='A', ops=None, allowed=None):
        return [list(range(self.N))], [1.0+0j], ['E']


class TriangularBilayerNoSymmetry(NoSymmetry):
    """Two copies of a triangular torus (A1, A2) stacked AA: site i of layer l is l Nc + i.  bonds(1) are the in-plane
    nearest-neighbour bonds of both layers; interlayer couplings come from outside (thermo_run --couplings).  Identity
    group only (plain S^z basis), so runs with different interlayer couplings share the basis and the start vectors."""

    def __init__(self, kind, A1, A2):
        assert kind == 'triangular'
        self.layer = LatticeCluster(kind, A1, A2)
        super().__init__(kind, A1, A2)
        self.Nc = self.layer.N; self.N = 2*self.layer.N

    def bonds(self, shell=1):
        b = self.layer.bonds(shell); n = self.layer.N
        return [tuple(x) for x in b] + [(i + n, j + n) for i, j in b]

    def where(self, t):
        return self.layer.where(t % self.layer.N)
