"""Lattice, bond-graph automorphisms and real irreducible representations.

Nothing here touches the Hilbert space: a lattice is a number of sites and a list of bonds.
"""
import numpy as np


def kagome_torus(L1, L2):
    """Kagome lattice, L1 x L2 unit cells, periodic in both directions. Returns (N, bonds)."""
    def idx(x, y, s):
        return 3 * ((x % L1) * L2 + (y % L2)) + s
    bonds = set()
    for x in range(L1):
        for y in range(L2):
            for (s, dx, dy, t) in [(0, 0, 0, 1), (0, 0, 0, 2), (1, 0, 0, 2),
                                   (1, 1, 0, 0), (2, 0, 1, 0), (1, 1, -1, 2)]:
                i, j = idx(x, y, s), idx(x + dx, y + dy, t)
                assert i != j
                bonds.add((min(i, j), max(i, j)))
    N = 3 * L1 * L2
    assert len(bonds) == 2 * N, "double bonds on this torus"
    return N, sorted(bonds)


def ring(N):
    return N, sorted((min(i, (i + 1) % N), max(i, (i + 1) % N)) for i in range(N))


def automorphisms(N, bonds):
    """All permutations g of the sites with {g(i), g(j)} a bond iff {i, j} is a bond."""
    adj = np.zeros((N, N), bool)
    for i, j in bonds:
        adj[i, j] = adj[j, i] = True
    # order the sites so that each new one is adjacent to an earlier one (prunes early)
    order = [0]
    while len(order) < N:
        for v in range(N):
            if v not in order and any(adj[v, u] for u in order):
                order.append(v)
                break
        else:
            order.append(next(v for v in range(N) if v not in order))
    res = []
    img = {}
    used = [False] * N

    def rec(k):
        if k == N:
            res.append(tuple(img[i] for i in range(N)))
            return
        v = order[k]
        for c in range(N):
            if used[c]:
                continue
            ok = True
            for u in order[:k]:
                if adj[u, v] != adj[img[u], c]:
                    ok = False
                    break
            if ok:
                img[v] = c
                used[c] = True
                rec(k + 1)
                used[c] = False
                del img[v]
    rec(0)
    return res


class Group:
    """A finite permutation group given by all of its elements (tuples acting on points)."""

    def __init__(self, elems):
        self.elems = [tuple(int(x) for x in e) for e in elems]
        self.n = len(self.elems[0])
        self.order = len(self.elems)
        self.index = {e: k for k, e in enumerate(self.elems)}
        E = np.array(self.elems)
        self.arr = E
        inv = np.empty_like(E)
        rows = np.arange(self.order)[:, None]
        inv[rows, E] = np.arange(self.n)[None, :]
        self.inv_arr = inv
        self.inv_idx = np.array([self.index[tuple(r)] for r in inv])
        ident = tuple(range(self.n))
        self.e = self.index[ident]

    def mul_table(self):
        # (g h)(x) = g(h(x))
        E = self.arr
        T = np.empty((self.order, self.order), int)
        for a in range(self.order):
            prod = E[a][E]          # rows: g_a o g_b
            T[a] = [self.index[tuple(r)] for r in prod]
        return T

    def real_irreps(self, seed=0):
        """Real irreducible matrix representations, one per class, from the regular representation.

        Returns a list of arrays D[g, r, c] (orthogonal matrices). Asserts every irrep is of real type.
        """
        n = self.order
        T = self.mul_table()
        rng = np.random.default_rng(seed)
        # right regular representation commutes with the left one
        A = np.zeros((n, n))
        for h in range(n):
            c = rng.normal()
            # Rr(h) e_g = e_{g h}
            A[T[np.arange(n), h], np.arange(n)] += c
        A = A + A.T
        w, V = np.linalg.eigh(A)
        # group eigenvalues
        groups = []
        start = 0
        for k in range(1, n + 1):
            if k == n or abs(w[k] - w[start]) > 1e-8 * max(1.0, abs(w).max()):
                groups.append((start, k))
                start = k
        irreps = []
        chars = []
        for (a, b) in groups:
            Q = V[:, a:b]
            d = b - a
            # left regular: L(g) e_h = e_{g h};  D(g) = Q^T L(g) Q
            D = np.empty((n, d, d))
            for g in range(n):
                LQ = np.zeros((n, d))
                LQ[T[g, np.arange(n)], :] = Q
                D[g] = Q.T @ LQ
            chi = np.round(np.einsum('grr->g', D), 8)
            if not any(np.allclose(chi, c, atol=1e-6) for c in chars):
                # irreducibility: <chi, chi> = 1 ; real type: Frobenius-Schur = 1
                assert abs(np.dot(chi, chi) / n - 1) < 1e-6, "eigenspace not irreducible"
                fs = sum(np.einsum('rr->', D[T[g, g]]) for g in range(n)) / n
                assert abs(fs - 1) < 1e-6, "irrep not of real type (FS=%g)" % fs
                chars.append(chi)
                irreps.append(D)
        assert sum(D.shape[1] ** 2 for D in irreps) == n
        # homomorphism check on a few products
        for D in irreps:
            for _ in range(20):
                a, b = rng.integers(n, size=2)
                assert np.allclose(D[a] @ D[b], D[T[a, b]], atol=1e-8)
        irreps.sort(key=lambda D: (D.shape[1], tuple(-np.round(np.einsum('grr->g', D), 6))))
        return irreps


def extend_group(G, n_extra, extra_perms=()):
    """Let a site group act on n + n_extra points (extra points fixed), optionally times
    the permutations `extra_perms` of the extra points (given as tuples on range(n_extra))."""
    n = G.n
    elems = []
    eps = [tuple(range(n_extra))] + [tuple(p) for p in extra_perms]
    eps = list(dict.fromkeys(eps))
    for e in G.elems:
        for q in eps:
            elems.append(tuple(e) + tuple(n + x for x in q))
    return Group(elems)
