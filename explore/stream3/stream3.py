#!/usr/bin/env python3
"""H x on kagome with NO lattice symmetry, in a layout where every load is local (a count turned into a test).

Question.  The three-layout product (edc.ed.layout3.py) is fast where the same operator acts on columns that are adjacent
in memory: its pair operators run at the streaming bandwidth of the card, and what limits it is the conversion
between layouts, which is the price of the lattice symmetry.  For work that needs EVERY symmetry block of a
magnetisation sector anyway (thermodynamics), what does one product cost if the lattice symmetry is dropped and the
whole sector is kept in one layout?

Layout.  The three sublattice words (a, b, c), Nc = N/3 bits each.  Entries are grouped by the class (na, nb, nc) of
their numbers of up spins; inside a class the index is ((rank(a) * C(nb)) + rank(b)) * C(nc) + rank(c), c fastest.
A bond between A and B changes (a, b) and keeps c: entries adjacent in memory read entries adjacent in memory.  A bond
that touches C changes rank(c) inside one row of at most C(Nc, Nc/2) entries (924 for 36 sites, 7 kB).  No index table
per entry: ranks come from three tables of 2^Nc entries.

Usage: stream3.py check                                   (numpy, small clusters, against a sparse matrix; also the GPU kernel if there is one)
       stream3.py time A1x,A1y,A2x,A2y nup[,nup..] [J1[,J2]] [fp32] [lanczos=K]      (GPU)"""
import sys, os, time, math, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc.lattice.clusters as L

KERNEL = r'''
extern "C" __global__ void hmul(const TYPE* X, TYPE* Y, long long n, long long base, int na, int nb, int nc,
    const unsigned int* LOWCAT, const int* LOFF, const int* IDX, const long long* CBASE, const long long* CNT,
    const int* BS1, const int* BB1, const int* BS2, const int* BB2, const double* BJ, int nbonds, int Nc) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long cb = CNT[nb], cc = CNT[nc], ia = i / (cb * cc), r = i - ia * cb * cc, ib = r / cc, ic = r - ib * cc;
    unsigned int w[3]; w[0] = LOWCAT[LOFF[na] + ia]; w[1] = LOWCAT[LOFF[nb] + ib]; w[2] = LOWCAT[LOFF[nc] + ic];
    double diag = 0.0; TYPE acc = 0;
    for (int b = 0; b < nbonds; b++) {
        int s1 = BS1[b], s2 = BS2[b]; unsigned int m1 = 1u << BB1[b], m2 = 1u << BB2[b];
        int u1 = (w[s1] & m1) != 0, u2 = (w[s2] & m2) != 0;
        if (u1 == u2) { diag += 0.25 * BJ[b]; continue; }
        diag -= 0.25 * BJ[b];
        unsigned int v[3] = {w[0], w[1], w[2]}; int c2[3] = {na, nb, nc};
        v[s1] ^= m1; v[s2] ^= m2; c2[s1] += u1 ? -1 : 1; c2[s2] += u2 ? -1 : 1;
        long long j = CBASE[c2[0] * (Nc + 1) + c2[1]] + ((long long)IDX[v[0]] * CNT[c2[1]] + IDX[v[1]]) * CNT[c2[2]] + IDX[v[2]];
        acc += (TYPE)(0.5 * BJ[b]) * X[j];
    }
    Y[base + i] = (TYPE)diag * X[base + i] + acc;
}
'''


class Stream3:
    def __init__(self, A1, A2, nup, J=(1.0,)):
        cl = L.LatticeCluster('kagome', A1, A2); self.cl = cl; N, Nc = cl.N, cl.Nc; self.N, self.Nc, self.nup = N, Nc, nup
        words = np.arange(1 << Nc, dtype=np.int64); pc = np.zeros(1 << Nc, np.int64)
        for c in range(Nc):
            pc += (words >> c) & 1
        self.IDX = np.zeros(1 << Nc, np.int32); lows = []
        for n in range(Nc+1):
            m = pc == n; self.IDX[m] = np.arange(int(m.sum())); lows.append(words[m])
        self.LOWCAT = np.concatenate(lows).astype(np.uint32); self.LOFF = np.concatenate([[0], np.cumsum([len(l) for l in lows])[:-1]]).astype(np.int32)
        self.CNT = np.array([math.comb(Nc, n) for n in range(Nc+1)], np.int64)
        self.CBASE = np.full((Nc+1, Nc+1), -1, np.int64); self.classes = []; tot = 0
        for na in range(Nc+1):
            for nb in range(Nc+1):
                nc = nup-na-nb
                if 0 <= nc <= Nc:
                    size = int(self.CNT[na]*self.CNT[nb]*self.CNT[nc]); self.CBASE[na, nb] = tot; self.classes.append((na, nb, nc, tot, size)); tot += size
        self.dim = tot; assert tot == math.comb(N, nup)
        bs1, bb1, bs2, bb2, bj = [], [], [], [], []
        for shell, Jv in enumerate(J, start=1):
            if Jv == 0:
                continue
            for a, b in cl.bonds(shell):
                assert a//Nc != b//Nc, 'a bond inside one sublattice: not written'
                bs1.append(a//Nc); bb1.append(a % Nc); bs2.append(b//Nc); bb2.append(b % Nc); bj.append(float(Jv))
        self.B = [np.array(x, np.int32) for x in (bs1, bb1, bs2, bb2)] + [np.array(bj, np.float64)]; self.nbonds = len(bj)

    def codes(self):                                                   # state code of every entry (small clusters)
        out = np.zeros(self.dim, np.int64); Nc = self.Nc
        for na, nb, nc, base, size in self.classes:
            la, lb, lc = (self.LOWCAT[self.LOFF[n]:self.LOFF[n]+self.CNT[n]].astype(np.int64) for n in (na, nb, nc))
            out[base:base+size] = (la[:, None, None] | (lb[None, :, None] << Nc) | (lc[None, None, :] << (2*Nc))).reshape(-1)
        return out

    def mul_numpy(self, x):                                            # the kernel, line by line, in numpy
        y = np.zeros_like(x); Nc = self.Nc; bs1, bb1, bs2, bb2, bj = self.B
        for na, nb, nc, base, size in self.classes:
            i = np.arange(size, dtype=np.int64); cb, cc = self.CNT[nb], self.CNT[nc]; ia = i//(cb*cc); r = i-ia*cb*cc; ib = r//cc; ic = r-ib*cc
            w = [self.LOWCAT[self.LOFF[na]+ia].astype(np.int64), self.LOWCAT[self.LOFF[nb]+ib].astype(np.int64), self.LOWCAT[self.LOFF[nc]+ic].astype(np.int64)]
            diag = np.zeros(size); acc = np.zeros(size)
            for b in range(self.nbonds):
                s1, s2 = int(bs1[b]), int(bs2[b]); m1, m2 = 1 << int(bb1[b]), 1 << int(bb2[b])
                u1 = (w[s1] & m1) != 0; u2 = (w[s2] & m2) != 0; par = u1 == u2
                diag += np.where(par, 0.25, -0.25)*bj[b]
                v = [w[0].copy(), w[1].copy(), w[2].copy()]; c2 = [np.full(size, na), np.full(size, nb), np.full(size, nc)]
                v[s1] ^= m1; v[s2] ^= m2; c2[s1] = c2[s1] + np.where(u1, -1, 1); c2[s2] = c2[s2] + np.where(u2, -1, 1)
                ok = ~par; c0, c1, cz = (np.clip(c, 0, Nc) for c in c2)
                j = self.CBASE[c0, c1] + (self.IDX[v[0]].astype(np.int64)*self.CNT[c1] + self.IDX[v[1]])*self.CNT[cz] + self.IDX[v[2]]
                acc[ok] += 0.5*bj[b]*x[j[ok]]
            y[base:base+size] = diag*x[base:base+size] + acc
        return y

    def gpu(self, fp32=False):
        import cupy as cp
        self.cp = cp; self.dt = cp.float32 if fp32 else cp.float64
        self.k = cp.RawKernel(KERNEL.replace('TYPE', 'float' if fp32 else 'double'), 'hmul')
        self.g = [cp.asarray(a) for a in (self.LOWCAT, self.LOFF, self.IDX, self.CBASE.reshape(-1), self.CNT, *self.B)]
        return self

    def mul(self, X, Y):
        for na, nb, nc, base, size in self.classes:
            self.k(((size+255)//256,), (256,), (X, Y, np.int64(size), np.int64(base), np.int32(na), np.int32(nb), np.int32(nc), *self.g,
                                              np.int32(self.nbonds), np.int32(self.Nc)))
        return Y


def reference(e):
    import scipy.sparse as sp
    codes = np.sort(e.codes()); n = len(codes); bs1, bb1, bs2, bb2, bj = e.B; Nc = e.Nc; diag = np.zeros(n); rows, cols, vals = [], [], []
    for b in range(e.nbonds):
        i, j = int(bs1[b])*Nc+int(bb1[b]), int(bs2[b])*Nc+int(bb2[b]); bi, bjj = (codes >> i) & 1, (codes >> j) & 1
        diag += bj[b]*np.where(bi == bjj, 0.25, -0.25); sel = np.nonzero(bi != bjj)[0]
        rows.append(np.searchsorted(codes, codes[sel] ^ ((1 << i) | (1 << j)))); cols.append(sel); vals.append(np.full(len(sel), 0.5*bj[b]))
    return codes, sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        for A1, A2, nup, J in (((3, 0), (0, 2), 9, (1.0,)), ((3, 0), (0, 2), 7, (1.0, 0.3)), ((2, 0), (0, 2), 5, (1.0, -0.2))):
            e = Stream3(A1, A2, nup, J); codes, H = reference(e); order = np.searchsorted(codes, e.codes())
            x = np.random.default_rng(0).standard_normal(e.dim); xs = np.zeros(e.dim); xs[order] = x
            d = np.abs(e.mul_numpy(x) - (H @ xs)[order]).max(); line = f'{e.N} sites, {nup} up, J = {J}: {e.dim} states, {e.nbonds} bonds; numpy against sparse {d:.1e}'
            try:
                import cupy as cp
                e.gpu(); X = cp.asarray(x); Y = cp.zeros_like(X); e.mul(X, Y); line += f'; GPU kernel against numpy {float(cp.abs(Y - cp.asarray(e.mul_numpy(x))).max()):.1e}'
            except ImportError:
                line += '; no GPU here'
            print(line, flush=True); assert d < 1e-12
    else:
        import cupy as cp
        v = [int(t) for t in sys.argv[2].split(',')]; A1, A2 = (v[0], v[1]), (v[2], v[3]); nups = [int(t) for t in sys.argv[3].split(',')]
        J = tuple(float(t) for t in sys.argv[4].split(',')) if len(sys.argv) > 4 and sys.argv[4][0] in '-0123456789' else (1.0,); fp32 = 'fp32' in sys.argv
        K = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('lanczos=')), 0)
        for nup in nups:
            e = Stream3(A1, A2, nup, J).gpu(fp32); n = e.dim; rec = dict(N=e.N, nup=nup, J=J, dim=n, bonds=e.nbonds, fp32=fp32)
            X = cp.random.standard_normal(n, dtype=e.dt); X /= cp.linalg.norm(X); Y = cp.zeros_like(X)
            e.mul(X, Y); cp.cuda.Device().synchronize(); ts = []
            for _ in range(5):
                t0 = time.perf_counter(); e.mul(X, Y); cp.cuda.Device().synchronize(); ts.append(time.perf_counter()-t0)
            rec['product_seconds'] = min(ts); rec['seconds_per_state'] = min(ts)/n; rec['pool_GiB'] = cp.get_default_memory_pool().total_bytes()/2**30
            if K:                                                      # plain Lanczos with three rotating buffers, to check an energy
                V, Z, P = X, Y, None; al, be = [], []; b = 0.0; t0 = time.perf_counter()
                for s in range(K):
                    e.mul(V, Z)
                    if P is not None:
                        Z -= e.dt(b)*P
                    a = float(cp.dot(V, Z)); al.append(a); Z -= e.dt(a)*V; b = float(cp.linalg.norm(Z)); be.append(b); Z /= e.dt(b)
                    P, V, Z = V, Z, (P if P is not None else cp.empty_like(V))
                T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
                rec['lanczos_steps'] = K; rec['lowest'] = float(np.linalg.eigvalsh(T)[0]); rec['lanczos_seconds'] = time.perf_counter()-t0
            print(json.dumps(rec), flush=True); del X, Y; cp.get_default_memory_pool().free_all_blocks()
