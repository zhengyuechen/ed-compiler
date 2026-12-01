"""Independent counts for the kagome 42b torus, period vectors (-2,4),(4,-1): 14 translations x inversion x spin flip."""
import math, cmath, sys
from fractions import Fraction
sys.path.insert(0, sys.argv[1]); from check_reply_counts_lib import cluster, cycles, coef
M = ((-2, 4), (4, -1))
sites, idx, bonds, _, canon, _ = cluster(M); N = len(sites)
cells = sorted({canon((2*a, 2*b)) for a in range(-30, 30) for b in range(-30, 30)})
tr = [tuple(idx[canon((s[0]+t[0], s[1]+t[1]))] for s in sites) for t in cells]
inv = tuple(idx[canon((-s[0], -s[1]))] for s in sites)
comp = lambda p, q: tuple(p[q[i]] for i in range(N))
bs = set(bonds); sym = lambda p: len(set(p)) == N and all(tuple(sorted((p[i], p[j]))) in bs for i, j in bonds)
G = tr + [comp(t, inv) for t in tr]
print(f"sites {N}, bonds {len(bonds)}, translations {len(tr)}, spatial elements {len(set(G))}, all bond-graph symmetries {all(sym(p) for p in G)}")
orders = sorted(next(k for k in range(1, 15) if all((lambda q: q)(i) == i for i in [0]) and tuple(range(N)) == pw) for pw in []) if False else None
def order(p):
    q = p; k = 1
    while q != tuple(range(N)): q = comp(p, q); k += 1
    return k
print("translation orders:", sorted(order(t) for t in tr))
fix = lambda p, k: coef(cycles(p), k)
fixF = lambda p: 2**len(cycles(p)) if all(x % 2 == 0 for x in cycles(p)) else 0
compact = Fraction(sum(fix(p, 21) + fixF(p) for p in G), 2*len(G))
print("compact Gamma, inversion-even, flip-even, S_z=0:", compact, f"= {float(compact)*8/1e9:.6f} GB FP64")
# sublattices by parity pattern of the doubled coordinates
for name, par in (("(1,0)", (1, 0)), ("(0,1)", (0, 1)), ("(1,1)", (1, 1))):
    C = [i for i, s in enumerate(sites) if (s[0] % 2, s[1] % 2) == par]; pos = {i: k for k, i in enumerate(C)}
    if not all(all(p[i] in pos for i in C) for p in G): print("sublattice", name, "is not preserved"); continue
    tot = 0; reps7 = 0
    for p in G:
        q = [pos[p[i]] for i in C]                      # action on the 14 spectator bits
        for c in range(1 << 14):
            img = 0
            for k in range(14):
                if c >> k & 1: img |= 1 << q[k]
            n = bin(c).count("1")
            if img == c: tot += math.comb(28, 21-n); reps7 += (n == 7)
            if img == c ^ 0x3FFF: tot += math.comb(28, 21-n); reps7 += (n == 7)      # with the global spin flip (n = 7)
    e = Fraction(tot, 2*len(G))
    print(f"spectator sublattice {name}: expanded layout {e} entries = {float(e)*8/1e9:.6f} GB, expansion {100*float(e/compact-1):.4f}%; orbit representatives with 7 up spins: {Fraction(reps7, 2*len(G))}")
# complex sector: faithful translation character, flip even
g = next(t for t in tr if order(t) == 14)
pw = [tuple(range(N))]
for _ in range(13): pw.append(comp(g, pw[-1]))
tot = sum(cmath.exp(-2j*math.pi*k/14)*(fix(pw[k], 21) + fixF(pw[k])) for k in range(14))/28
print("faithful translation character, flip even: dimension", round(tot.real), "imag", f"{tot.imag:.1e}", f"; two complex FP64 vectors {round(tot.real)*32/1e9:.6f} GB")
