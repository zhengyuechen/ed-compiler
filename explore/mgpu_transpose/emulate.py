#!/usr/bin/env python3
"""Host check of edc.ed.mgpu without a GPU: the GENERATED kernels are compiled as C++ (blockIdx/threadIdx emulated by
loops), the cards are numpy arrays, the exchanges are numpy copies with the plan's segment tables.  Every product is
compared with a sparse matrix built from the bonds in the sorted-code basis.
Usage: emulate.py   (run on a the cluster CPU node; prints one line per (cluster, cards))"""
import sys, os, ctypes, subprocess, hashlib, tempfile, math, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc, edc.lattice.square as el, edc.lattice.clusters as L, edc.ed.mgpu as mg

HARNESS = r'''
#include <cstdint>
struct d3_ { unsigned x, y, z; };
static d3_ blockIdx, threadIdx, blockDim;
#define __global__
#define __device__ static
#define __forceinline__ inline
'''


def driver(T):
    o = []
    for lay in (1, 2):
        o.append(f'''
extern "C" void run{lay}(const {T}* X, {T}* Y, int S, int k, int nch, const int* CD1, const int* CD2, const long long* COFF,
    const long long* CHOFF, const long long* SUB, const int* CNTL0, const unsigned* LOWH, const int* LOFFH, const unsigned* LOWL,
    const int* LOFFL, const int* IDXH, const int* IDXL, int acc) {{
  blockDim.x = 32;
  for (unsigned cy = 0; cy < (unsigned)nch; cy++) for (unsigned bx = 0; bx < (unsigned)((S + 31) / 32); bx++) for (unsigned tx = 0; tx < 32; tx++) {{
    blockIdx.x = bx; blockIdx.y = cy; threadIdx.x = tx;
    hl{lay}(X, Y, S, k, CD1, CD2, COFF, CHOFF, SUB, CNTL0, LOWH, LOFFH, LOWL, LOFFL, IDXH, IDXL, acc);
  }}
}}''')
    return '\n'.join(o)


def build(plan, T='double'):
    src = HARNESS + mg.generate(plan, 1, T) + mg.generate(plan, 2, T) + driver(T)
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    d = os.path.join(tempfile.gettempdir(), 'edc_mgpu_emul'); os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f'k_{key}.so')
    if not os.path.exists(so):
        c = os.path.join(d, f'k_{key}.cpp'); open(c, 'w').write(src)
        subprocess.check_call(['g++', '-O2', '-shared', '-fPIC', '-o', so, c])
    return ctypes.CDLL(so)


def P_(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Emu:
    def __init__(self, bonds, N, nup, P, nd, fp32=False):
        self.pl = mg.Plan(N, bonds, nup, P, nd=nd); self.P = P
        self.dt = np.float32 if fp32 else np.float64
        self.lib = build(self.pl, 'float' if fp32 else 'double')

    def kern(self, lay, g, X, Y, acc):
        pl = self.pl; f = self.lib.run1 if lay == 1 else self.lib.run2; tab = pl.CHOFF1 if lay == 1 else pl.CHOFF2
        for Ld in (pl.launch1 if lay == 1 else pl.launch2)[g]:
            f(P_(X), P_(Y), ctypes.c_int(Ld['S']), ctypes.c_int(Ld['k']), ctypes.c_int(len(Ld['CD1'])), P_(Ld['CD1']), P_(Ld['CD2']), P_(Ld['COFF']),
              P_(tab), P_(pl.SUB), P_(pl.CNTL), P_(pl.LOWH), P_(pl.LOFFH), P_(pl.LOWL), P_(pl.LOFFL), P_(pl.IDXH), P_(pl.IDXL), ctypes.c_int(acc))

    def matvec(self, xs):
        pl, P = self.pl, self.P
        ys = [np.zeros(pl.n_loc1[g], self.dt) for g in range(P)]
        if P == 1:
            self.kern(1, 0, xs[0], ys[0], 0); self.kern(2, 0, xs[0], ys[0], 1); return ys
        X2 = [np.zeros(max(pl.n_loc1[g], pl.n_loc2[g]), self.dt) for g in range(P)]; Y2 = [np.zeros(pl.n_loc2[g], self.dt) for g in range(P)]
        for g in range(P):
            for h in range(P):
                s0, s1, r0 = pl.SEG1[g][h], pl.SEG1[g][h+1], pl.SEG2[h][g]; X2[h][r0:r0+s1-s0] = xs[g][s0:s1]
        for g in range(P):
            self.kern(1, g, xs[g], ys[g], 0); self.kern(2, g, X2[g], Y2[g], 0)
        R = [np.zeros(pl.n_loc1[g], self.dt) for g in range(P)]
        for g in range(P):
            for h in range(P):
                s0, s1, r0 = pl.SEG2[g][h], pl.SEG2[g][h+1], pl.SEG1[h][g]; R[h][r0:r0+s1-s0] = Y2[g][s0:s1]
        return [ys[g]+R[g] for g in range(P)]


def reference(bonds, N, nup):
    import scipy.sparse as sp
    from itertools import combinations
    codes = np.array(sorted(sum(1 << s for s in c) for c in combinations(range(N), nup)), np.int64); n = len(codes)
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for i, j, jxy, jz in bonds:
        bi, bj = (codes >> i) & 1, (codes >> j) & 1
        diag += jz*np.where(bi == bj, 0.25, -0.25); sel = np.nonzero(bi != bj)[0]
        rows.append(np.searchsorted(codes, codes[sel] ^ ((1 << i) | (1 << j)))); cols.append(sel); vals.append(np.full(len(sel), 0.5*jxy))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    return codes, H


def check(name, bonds, N, nup, nd, Ps=(1, 2, 3, 4)):
    codes, H = reference(bonds, N, nup)
    x = np.random.default_rng(1).standard_normal(len(codes)); y = H @ x
    for P in Ps:
        t0 = time.perf_counter(); e = Emu(bonds, N, nup, P, nd)
        pos = [np.searchsorted(codes, e.pl.codes(1, g)) for g in range(P)]
        for g in range(P):
            assert np.all(codes[pos[g]] == e.pl.codes(1, g))
        assert sorted(np.concatenate(pos).tolist()) == list(range(len(codes))), 'L1 pieces are not a partition of the sector'
        pos2 = np.concatenate([np.searchsorted(codes, e.pl.codes(2, g)) for g in range(P)])
        assert sorted(pos2.tolist()) == list(range(len(codes))), 'L2 pieces are not a partition of the sector'
        ys = e.matvec([x[p].copy() for p in pos])
        err = max(float(np.abs(ys[g]-y[pos[g]]).max()) for g in range(P))/float(np.abs(y).max())
        inf = e.pl.info()
        print(f'{name:28s} N={N} nup={nup} dim={len(codes)} P={P}: D1={inf["D1"]} D2={inf["D2"]} |RH|={len(inf["RH"])} |RL|={len(inf["RL"])} '
              f'bonds L1/L2 {inf["bonds_L1"]}/{inf["bonds_L2"]}, entries L1 {inf["entries_L1"]}, moved {inf["moved_fraction"]:.3f}; '
              f'max|dy|/max|y| = {err:.1e} ({time.perf_counter()-t0:.1f} s)', flush=True)
        assert err < 1e-13, err


if __name__ == '__main__':
    xxz = lambda m, d: [(i, j, jxy, jz*d) for i, j, jxy, jz in mg.bonds_of(m)]
    cases = [('square 4x4', mg.bonds_of(edc.square(4, 4)), 16, 8, 3),
             ('square 4x5 XXZ', xxz(edc.square(4, 5), 1.7), 20, 9, 4),
             ('kagome 18 (3,0),(0,2)', mg.bonds_of(L.LatticeCluster('kagome', (3, 0), (0, 2)).heisenberg(1.0)), 18, 9, 3),
             ('kagome 18 J1-J2', mg.bonds_of(L.LatticeCluster('kagome', (3, 0), (0, 2)).heisenberg(1.0, 0.3)), 18, 7, 2),
             ('square tilted 20 J1-J2', mg.bonds_of(el.tilted(4, 2).j1j2(1.0, 0.5)), 20, 10, 3),
             ('triangular 21', mg.bonds_of(L.LatticeCluster('triangular', (1, 4), (-4, 5)).heisenberg(1.0)), 21, 10, 3),
             ('honeycomb 24', mg.bonds_of(L.LatticeCluster('honeycomb', (2, 2), (-2, 4)).heisenberg(1.0)), 24, 12, 5),
             ('chain 22', mg.bonds_of(edc.ring(22, 1.0, 0.4)), 22, 11, 6)]
    for name, b, N, nup, nd in cases:
        check(name, b, N, nup, nd)
    print('all emulated products agree', flush=True)
