#!/usr/bin/env python3
"""Independent check of the counts quoted in the outside model's reply on route A (notes/2026-11-22_outside-reply-route-A.md).
Burnside / character counting only: for a site permutation g with cycle lengths l_c, the number of fixed bit strings with
n up spins is the coefficient of x^n in prod_c (1 + x^l_c); the character of the two-row Specht module (S = 0) is
fix(N/2) - fix(N/2 + 1).  Sector dimensions for the trivial character are group averages."""
import sys, os, math, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L

def group_perms(cl, ops=None):
    def compose(p, q):
        return [p[i] for i in q]
    perms = set()
    for o in (ops if ops is not None else cl.point_ops()):
        P = cl.point_perm(o) if hasattr(cl, 'point_perm') else cl.perm(o)
        for j in range(cl.m):
            for i in range(cl.n1):
                p = list(P)
                for _ in range(j):
                    p = compose(cl.ty, p)
                for _ in range(i):
                    p = compose(cl.tx, p)
                perms.add(tuple(p))
    return sorted(perms)

def cycles(p):
    seen = [False]*len(p); out = []
    for i in range(len(p)):
        if not seen[i]:
            l = 0; j = i
            while not seen[j]:
                seen[j] = True; j = p[j]; l += 1
            out.append(l)
    return out

def fixed(p, n):
    """Numbers of fixed bit strings with n and n+1 up spins (exact integers)."""
    poly = [0]*(n+2); poly[0] = 1
    for l in cycles(p):
        for k in range(n+1, l-1, -1):
            poly[k] += poly[k-l]
    return poly[n], poly[n+1]

def chi(p, n):
    a, b = fixed(p, n)
    return a-b

def sector_counts(perms, N):
    n = N//2; G = len(perms); sing = 0; bits = 0
    for p in perms:
        a, b = fixed(p, n); sing += a-b; bits += a
        cyc = cycles(p)
        if all(l % 2 == 0 for l in cyc):
            bits += 2**len(cyc)
    assert sing % G == 0 and bits % (2*G) == 0
    return sing//G, bits//(2*G)

out = {}
cl = el.Cluster((4, 0), (0, 12)); P = group_perms(cl)
out['4x12'] = dict(group=len(P), singlets_trivial=sector_counts(P, cl.N)[0], bit_flip_even=sector_counts(P, cl.N)[1], quoted=[6720912026, 84015159257])
cl = el.Cluster((5, 5), (-5, 5)); P = group_perms(cl); PK = group_perms(cl, [o for o in cl.point_ops() if o in ('E', 'C2', 'Md', "Md'")])
out['50_full'] = dict(group=len(P), singlets_trivial=sector_counts(P, cl.N)[0], quoted=12154375368)
out['50_K'] = dict(group=len(PK), singlets_trivial=sector_counts(PK, cl.N)[0], bit_flip_even=sector_counts(PK, cl.N)[1], quoted=[24308916368, 316026068934])
print(json.dumps(out), flush=True)
cl = L.LatticeCluster('kagome', (2, 2), (-2, 4)); P = group_perms(cl); N = cl.N; n = N//2
bonds = [tuple(b) for b in cl.bonds(1)]
dimk, bitk = sector_counts(P, N)
t0 = time.time()
def times_swap(p, e):                                            # permutation g P_e
    q = list(p); i, j = e; q[i], q[j] = p[j], p[i]
    return q
trA = sum(chi(times_swap(p, e), n) for p in P for e in bonds)     # |G| Tr_Gamma sum_e P_e
assert trA % len(P) == 0
trA //= len(P)
trH = (trA-36*dimk)                                              # 2 Tr H = Tr A - 36 dim
res = dict(group=len(P), bonds=len(bonds), singlets_trivial=dimk, bit_flip_even=bitk, quoted=[3319551, 31527894], two_TrH=trH, quoted_TrH=-5121191)
print(json.dumps(res), flush=True)
if '--h2' in sys.argv:
    trA2 = 0
    for p in P:
        for e in bonds:
            q = times_swap(p, e)
            for f in bonds:
                trA2 += chi(times_swap(q, f), n)
    assert trA2 % len(P) == 0
    trA2 //= len(P)
    # H = A/2 - 18:  Tr H^2 = Tr A^2 / 4 - 18 Tr A + 324 dim
    print(json.dumps(dict(four_TrH2=trA2-72*trA+1296*dimk, quoted_TrH2=52339189, seconds=time.time()-t0)), flush=True)
