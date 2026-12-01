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

