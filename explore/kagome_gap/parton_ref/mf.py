"""U(1) Dirac mean-field ansatz ([0,pi]: zero flux in triangles, pi in hexagons) on arbitrary kagome tori.
H_MF = -t sum_<ij> s_ij (f_i^dag f_j + h.c.), t=1.  Four Z2 sectors = sign flips across two cuts.
Conventions: a1=(1,0), a2=(1/2,sqrt3/2); A at R, B at R+a1/2, C at R+a2/2."""
import itertools, json
import numpy as np

def nbrs(st):
    s, n1, n2 = st
    if s == 0: return [(1, n1, n2), (2, n1, n2), (1, n1 - 1, n2), (2, n1, n2 - 1)]
    if s == 1: return [(0, n1, n2), (2, n1, n2), (0, n1 + 1, n2), (2, n1 + 1, n2 - 1)]
    return [(0, n1, n2), (1, n1, n2), (0, n1, n2 + 1), (1, n1 - 1, n2 + 1)]

class KTorus:
    def __init__(self, T1, T2):
        self.T = np.array([T1, T2], dtype=int); self.Nc = abs(int(round(np.linalg.det(self.T)))); self.N = 3 * self.Nc
        self.Tinv = np.linalg.inv(self.T.astype(float))
        cells = {}
        for n1 in range(-30, 31):
            for n2 in range(-30, 31):
                c, k = self.reduce((n1, n2)); cells.setdefault(c, len(cells))
        assert len(cells) == self.Nc
        self.cells = cells
        self.index = {(s,) + c: 3 * k + s for c, k in cells.items() for s in range(3)}
        bonds = {}
        for st in self.index:
            i, _ = self.site(st)
            for nb in nbrs(st):
                j, wrap = self.site(nb)
                key = (min(i, j), max(i, j))
                bonds.setdefault(key, []).append(tuple(int(w) % 2 for w in wrap))
        self.simple = all(len(set(v)) == 1 and len(v) == 2 for v in bonds.values()) and len(bonds) == 2 * self.N
        self.bonds = sorted(bonds); self.wrap = {b: bonds[b][0] for b in self.bonds}
    def reduce(self, n):
        f = np.array(n, dtype=float) @ self.Tinv; k = np.floor(f + 1e-9)
        c = np.rint((f - k) @ self.T).astype(int)
        return (int(c[0]), int(c[1])), k
    def site(self, st):
        c, k = self.reduce(st[1:]); return self.index[(st[0],) + c], k
    def faces(self):
        out = []
        for (c1, c2) in self.cells:
            A = lambda d1, d2: self.site((0, c1 + d1, c2 + d2))[0]
            B = lambda d1, d2: self.site((1, c1 + d1, c2 + d2))[0]
            C = lambda d1, d2: self.site((2, c1 + d1, c2 + d2))[0]
            out.append(([A(0, 0), B(0, 0), C(0, 0)], 0))                       # up triangle
            out.append(([A(0, 0), B(-1, 0), C(0, -1)], 0))                     # down triangle
            out.append(([C(1, 0), B(0, 1), A(0, 1), C(0, 0), B(0, 0), A(1, 0)], 1))   # hexagon ring
        return out
    def shortest_loop(self):
        """Shortest non-contractible loop length in bonds (= 2 x shortest period length in lattice units for straight lines)."""
        best = None
        for m1 in range(-6, 7):
            for m2 in range(-6, 7):
                if (m1, m2) == (0, 0): continue
                v = m1 * self.T[0] + m2 * self.T[1]
                # graph distance on the triangular Bravais lattice (hex norm), each lattice step = 2 kagome bonds
                a, b = int(v[0]), int(v[1]); d = max(abs(a), abs(b), abs(a + b))
                best = d if best is None else min(best, d)
        return 2 * best

def solve_gf2(A, b):
    A = A.copy() % 2; b = b.copy() % 2; m, n = A.shape; piv = []; r = 0
    for c in range(n):
        rows = [i for i in range(r, m) if A[i, c]]
        if not rows: continue
        A[[r, rows[0]]] = A[[rows[0], r]]; b[[r, rows[0]]] = b[[rows[0], r]]
        for i in range(m):
            if i != r and A[i, c]: A[i] ^= A[r]; b[i] ^= b[r]
        piv.append(c); r += 1
        if r == m: break
    if any(b[r:]): return None, r
    x = np.zeros(n, dtype=np.uint8)
    for i, c in enumerate(piv): x[c] = b[i]
    return x, r

def ansatz(tor):
    bidx = {b: k for k, b in enumerate(tor.bonds)}; faces = tor.faces()
    A = np.zeros((len(faces), len(tor.bonds)), dtype=np.uint8); rhs = np.zeros(len(faces), dtype=np.uint8)
    for f, (ring, phi) in enumerate(faces):
        for a in range(len(ring)):
            i, j = ring[a], ring[(a + 1) % len(ring)]
            A[f, bidx[(min(i, j), max(i, j))]] ^= 1
        rhs[f] = phi
    x, rank = solve_gf2(A, rhs)
    return x, rank, bidx

def sectors(tor, sign=-1.0):
    """Returns list of dicts per Z2 sector: levels, gap at half filling, E_MF (both spins)."""
    x, rank, bidx = ansatz(tor)
    if x is None: return None
    out = []
    for m1, m2 in itertools.product((0, 1), repeat=2):
        h = np.zeros((tor.N, tor.N))
        for b, k in bidx.items():
            s = (-1) ** (int(x[k]) + m1 * tor.wrap[b][0] + m2 * tor.wrap[b][1])
            h[b[0], b[1]] += sign * s; h[b[1], b[0]] += sign * s
        w = np.linalg.eigvalsh(h); n = tor.N // 2
        out.append(dict(sector=(m1, m2), gap=float(w[n] - w[n - 1]), E=float(2 * w[:n].sum()),
                        homo=float(w[n - 1]), lumo=float(w[n]),
                        homo_deg=int((abs(w - w[n - 1]) < 1e-9).sum()), lumo_deg=int((abs(w - w[n]) < 1e-9).sum())))
    return out

def summary(T1, T2, sign=-1.0):
    tor = KTorus(T1, T2); sec = sectors(tor, sign)
    E = np.array([s['E'] for s in sec]); g = np.array([s['gap'] for s in sec])
    order = np.argsort(E); gs = [k for k in range(4) if E[k] < E[order[0]] + 1e-9]
    closed = [k for k in range(4) if g[k] > 1e-9]
    best_closed = min(closed, key=lambda k: E[k]) if closed else None
    return dict(T1=list(T1), T2=list(T2), N=tor.N, simple=bool(tor.simple), loop=tor.shortest_loop(),
                gaps=[round(float(v), 6) for v in g], E_per_site=[round(float(v) / tor.N, 6) for v in E],
                gap_gs=float(min(g[k] for k in gs)), n_gs=len(gs),
                gap_best_closed=(None if best_closed is None else float(g[best_closed])),
                gap_min=float(g.min()), gap_max=float(g.max()))

if __name__ == '__main__':
    # (i) which overall sign puts the Dirac point at half filling?  gap * L should stay O(1) and gap -> 0
    for sign in (-1.0, +1.0):
        row = []
        for L in (4, 8, 12, 16):
            s = summary((L, 0), (0, L), sign); row.append((L, round(s['gap_max'], 4), round(s['gap_max'] * L, 3), round(min(s['E_per_site']), 5)))
        print('sign', sign, '(L, max sector gap, gap*L, E/N):', row)
