# Control of the cut-variance diagnostic on exact small systems: one triplon (strong-rung ladder) against two spinons (chains).
import numpy as np, itertools, scipy.sparse as sp, scipy.sparse.linalg as sla, json, sys
def lowest(N, bonds, nup):
    codes = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); pos = {int(s): i for i, s in enumerate(codes)}
    r, c, v = [], [], []
    for a, b, J in bonds:
        ba, bb = (codes >> a) & 1, (codes >> b) & 1; same = ba == bb
        r.append(np.arange(len(codes))); c.append(np.arange(len(codes))); v.append(np.where(same, 0.25, -0.25)*J)
        fl = codes[~same] ^ ((1 << a) | (1 << b)); r.append(np.array([pos[int(s)] for s in fl])); c.append(np.nonzero(~same)[0]); v.append(np.full(len(fl), 0.5*J))
    H = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(len(codes),)*2)
    w, V = sla.eigsh(H, k=2, which='SA'); i = np.argsort(w); return codes, w[i[0]], V[:, i[0]], w[i[1]]
def cut(codes, v, r):
    P = v**2; sz = np.array([bin(int(s) & ((1 << r) - 1)).count('1') for s in codes]) - r/2.0; m = P @ sz
    return m, P @ sz**2 - m**2
out = {}
def run(name, N, bonds, cuts):
    cs, Es, vs, _ = lowest(N, bonds, N//2); ct, Et, vt, Et2 = lowest(N, bonds, N//2 + 1); rows = []
    for r in cuts:
        m0, v0 = cut(cs, vs, r); m, v = cut(ct, vt, r); rows.append((r, m, v0, v - v0, (v - v0)/(m*(1-m)) if 0.1 < m < 0.9 else float('nan')))
    print(f'== {name}: N={N}, gap {Et-Es:.4f}, next S_z=1 level +{Et2-Et:.4f}')
    print('   cut      :', ' '.join(f'{r[0]:6d}' for r in rows)); print('   mean     :', ' '.join(f'{r[1]:6.3f}' for r in rows))
    print('   V0       :', ' '.join(f'{r[2]:6.3f}' for r in rows)); print('   excess   :', ' '.join(f'{r[3]:+6.3f}' for r in rows)); print('   ratio    :', ' '.join(f'{r[4]:+6.2f}' for r in rows))
    out[name] = dict(N=N, gap=Et-Es, rows=rows)
L = 9; lad = [(2*i, 2*i+1, 1.0) for i in range(L)] + [(2*i+s, 2*i+2+s, 0.3) for i in range(L-1) for s in (0, 1)]
run('ladder 2x9, J_rung=1, J_leg=0.3 (one triplon)', 2*L, lad, range(2, 2*L, 2))
lad = [(2*i, 2*i+1, 1.0) for i in range(L)] + [(2*i+s, 2*i+2+s, 1.0) for i in range(L-1) for s in (0, 1)]
run('ladder 2x9, J_rung=J_leg=1 (one triplon, broader)', 2*L, lad, range(2, 2*L, 2))
N = 18; ch = [(i, i+1, 1.0) for i in range(N-1)]
run('Heisenberg chain, open (two spinons)', N, ch, range(1, N))
mg = ch + [(i, i+2, 0.5) for i in range(N-2)]
run('Majumdar-Ghosh chain J2=0.5, open (two spinons)', N, mg, range(1, N))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
