"""Cluster bookkeeping: canonical forms under the kagome point group, enumeration of small tori,
and the table of literature / project triplet gaps (J=1)."""
import numpy as np, json
from mf import KTorus, summary

def hnf(T):
    (a, b), (c, d) = [list(map(int, r)) for r in T]
    # 2x2 integer row-Hermite normal form: [[p,q],[0,r]] with p>0, r>0, 0<=q<p ... use gcd on first column
    while c != 0:
        k = a // c; a, b, c, d = c, d, a - k * c, b - k * d
    if a < 0: a, b = -a, -b
    if d < 0: d = -d
    b = b % d if d else b
    return ((a, b), (0, d))

R60 = lambda n: (-n[1], n[0] + n[1]); MIR = lambda n: (n[1], n[0])
def point_group():
    ops = []
    for mir in (False, True):
        for k in range(6):
            def f(n, k=k, mir=mir):
                n = MIR(n) if mir else n
                for _ in range(k): n = R60(n)
                return n
            ops.append(f)
    return ops
def canon(T1, T2):
    return min(hnf((op(T1), op(T2))) for op in point_group())

def enumerate_tori(ncell):
    seen = {}
    for a in range(1, ncell + 1):
        if ncell % a: continue
        d = ncell // a
        for b in range(d):
            c = canon((a, b), (0, d))
            seen.setdefault(c, ((a, b), (0, d)))
    return seen

# name: (T1, T2, Delta_t, source)   -- gaps as collected in this round's research report (L11 = Lauchli,Sudan,Sorensen 2011)
KNOWN = {
 '12':  ((2, 0), (0, 2), 0.382668366, 'L11 + project ED'),
 '18a': ((2, -1), (0, 3), 0.270115263, 'L11'),
 '18b': ((2, -2), (-2, -1), 0.284567177, 'L11 + project ED'),
 '24':  ((1, 2), (-3, 2), 0.207828742, 'L11 + project'),
 '30':  ((2, 1), (-2, 4), 0.152855536, 'L11 + project'),
 '36a': ((-2, 3), (4, 0), 0.144945554, 'L11'),
 '36b': ((3, 0), (-3, 4), 0.170275671, 'L11'),
 '36c': ((3, 0), (-1, 4), 0.184874846, 'L11 + project'),
 '36d': ((2, 2), (-2, 4), 0.164189901, 'L11 + project'),
 '42a': ((-1, 3), (5, -1), 0.120425, 'L11'),
 '42b': ((-2, 4), (4, -1), 0.149092139, 'L11'),
 '48':  ((4, 0), (0, 4), 0.168217, 'LSM19 (estimate)'),
}
if __name__ == '__main__':
    print('equivalence checks:')
    print('  36b L11 (3,0),(-3,4) vs project (3,0),(-2,4):', canon((3, 0), (-3, 4)), canon((3, 0), (-2, 4)))
    print('  36c L11 (3,0),(-1,4) vs project (4,0),(0,3):', canon((3, 0), (-1, 4)), canon((4, 0), (0, 3)))
    print('  36d (4,-2),(-2,4) vs (2,2),(-2,4):', canon((4, -2), (-2, 4)), canon((2, 2), (-2, 4)))
    print('  18b vs (2,0),(0,3):', canon((2, -2), (-2, -1)), canon((2, 0), (0, 3)))
    print('  24c (2,2),(-2,2) vs (2,0),(0,4):', canon((2, 2), (-2, 2)), canon((2, 0), (0, 4)), ' 24 std:', canon((1, 2), (-3, 2)))
    known_canon = {canon(v[0], v[1]): k for k, v in KNOWN.items()}
    small = {}
    for nc in (4, 6, 8):
        for c, rep in enumerate_tori(nc).items():
            tor = KTorus(*rep)
            print('  N=%d canon %s rep %s simple=%s loop=%d known=%s' % (3 * nc, c, rep, tor.simple, tor.shortest_loop(), known_canon.get(c)))
            if tor.simple: small['%d_%s' % (3 * nc, str(c))] = dict(rep=rep, canon=c, known=known_canon.get(c))
    json.dump({k: dict(rep=v['rep'], known=v['known']) for k, v in small.items()}, open('small_tori.json', 'w'), indent=1)
