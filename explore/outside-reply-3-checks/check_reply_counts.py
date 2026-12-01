"""Independent checks of exact counts in an outside suggestion (kagome clusters). Pure counting, seconds on a laptop."""
import itertools, math, sys
from fractions import Fraction
import numpy as np

def cluster(M):
    """Kagome torus with period vectors M (rows, in the basis a1, a2). Doubled integer coordinates w = 2(u, v)."""
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    def canon(w):
        # coefficients of w in the basis 2*t1, 2*t2, reduced to [0,1)
        c1 = Fraction(w[0]*M[1][1] - w[1]*M[1][0], 2*det); c2 = Fraction(-w[0]*M[0][1] + w[1]*M[0][0], 2*det)
        c1 -= math.floor(c1); c2 -= math.floor(c2)
        x = c1*2*M[0][0] + c2*2*M[1][0]; y = c1*2*M[0][1] + c2*2*M[1][1]
        assert x.denominator == 1 and y.denominator == 1
        return (int(x), int(y))
    sites = sorted({canon((x, y)) for x in range(-40, 40) for y in range(-40, 40) if (x % 2, y % 2) != (0, 0)})
    idx = {s: i for i, s in enumerate(sites)}
    bonds = sorted({tuple(sorted((idx[s], idx[canon((s[0]+d[0], s[1]+d[1]))]))) for s in sites
                    for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
                    if ((s[0]+d[0]) % 2, (s[1]+d[1]) % 2) != (0, 0)})
    rot = lambda w: (-w[1], w[0]+w[1]); mir = lambda w: (w[1], w[0])
    pts = []
    for m in (0, 1):
        for k in range(6):
            def f(w, k=k, m=m):
                if m: w = mir(w)
                for _ in range(k): w = rot(w)
                return w
            pts.append(f)
    cells = sorted({canon((2*a, 2*b)) for a in range(-20, 20) for b in range(-20, 20)})
    perms = set()
    for f in pts:
        for t in cells:
            perms.add(tuple(idx[canon((f(s)[0]+t[0], f(s)[1]+t[1]))] for s in sites))
    return sites, idx, bonds, sorted(perms), canon, pts

def cycles(p):
    seen = [False]*len(p); out = []
    for i in range(len(p)):
        if not seen[i]:
            n = 0; j = i
            while not seen[j]: seen[j] = True; j = p[j]; n += 1
            out.append(n)
    return out

def coef(lens, k):
    c = [0]*(k+1); c[0] = 1
    for L in lens:
        for j in range(k, L-1, -1): c[j] += c[j-L]
    return c[k]

def dims(perms, N):
    G = len(perms); a = b = fl = 0
    for p in perms:
        L = cycles(p); a += coef(L, N//2); b += coef(L, N//2-1)
        fl += 2**len(L) if all(x % 2 == 0 for x in L) else 0
    return Fraction(a + fl, 2*G), Fraction(a - b, G)

for name, M in (("kagome 48, 4x4 torus", ((4, 0), (0, 4))), ("kagome 36, (2,2),(-2,4)", ((2, 2), (-2, 4)))):
    sites, idx, bonds, perms, canon, pts = cluster(M); N = len(sites)
    deg = np.bincount(np.array(bonds).ravel(), minlength=N)
    ok = all(tuple(sorted((p[i], p[j]))) in set(bonds) for p in perms for i, j in bonds)
    d1, d2 = dims(perms, N)
    print(f"{name}: sites {N}, bonds {len(bonds)}, coordination {set(deg)}, group elements {len(perms)}, all are bond-graph symmetries {ok}")
    print(f"   Gamma A1: S_z=0 spin-flip even {d1};  S=0 {d2};  ratio {float(d1/d2):.6f}")
    if N == 48:
        # tree levels: sublattice with both doubled coordinates odd; chain T > {x+y even} > 2T > {0,(2,2)} > {0}
        A = [s for s in sites if s[0] % 2 == 1 and s[1] % 2 == 1]; base = A[0]
        def cell(s): return (((s[0]-base[0])//2) % 4, ((s[1]-base[1])//2) % 4)
        levels = {2: lambda c: (c, ((c[0]+2) % 4, (c[1]+2) % 4)),
                  4: lambda c: tuple((( c[0]+2*i) % 4, (c[1]+2*j) % 4) for i in (0, 1) for j in (0, 1)),
                  8: lambda c: tuple(d for d in itertools.product(range(4), repeat=2) if (d[0]+d[1]-c[0]-c[1]) % 2 == 0)}
        rot3 = None
        for size, coset in levels.items():
            blocksA = {frozenset(idx[s] for s in A if cell(s) in set(coset(cell(a)))) for a in A}
            assert all(len(b) == size for b in blocksA) and len(blocksA) == 16//size
            blocks = set()
            for p in perms: blocks |= {frozenset(p[i] for i in b) for b in blocksA}
            print(f"   tree level with blocks of {size}: images of the {len(blocksA)} blocks of one sublattice under all {len(perms)} operations: {len(blocks)} distinct blocks (a consistent tree needs {3*16//size})")
    if N == 36:
        # number of nearest-neighbour dimer coverings
        nb = [[] for _ in range(N)]
        for i, j in bonds: nb[i].append(j); nb[j].append(i)
        sys.setrecursionlimit(10000)
        def count(used):
            i = 0
            while i < N and used >> i & 1: i += 1
            if i == N: return 1
            return sum(count(used | 1 << i | 1 << j) for j in nb[i] if not used >> j & 1)
        print("   nearest-neighbour dimer coverings:", count(0))
print("binomials:", math.comb(36, 3), math.comb(36, 4), math.comb(13, 3), math.comb(13, 4), math.comb(72, 8), math.comb(25, 8))
print("K=0 upward-triangle singlets 2^12*(C(12,6)-C(12,5)) =", 2**12*(math.comb(12, 6)-math.comb(12, 5)), "; all 36-site singlets", math.comb(36, 18)-math.comb(36, 17))
print("mean upward quartets from E0:", (-15.781555118+18)/1.5/2)
