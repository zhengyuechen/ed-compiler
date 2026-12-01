#!/usr/bin/env python3
"""The product of stream3.py with a GENERATED kernel: every bond is written out with its constants (no bond tables, no
arrays indexed at run time, no loop).  Same layout, same checks.
Usage: stream3g.py check | time A1x,A1y,A2x,A2y nup[,nup..] [J1[,J2]] [fp32] [lanczos=K]"""
import sys, os, time, json
import numpy as np
from stream3 import Stream3, reference


def generate(e, fp32=False):
    Nc = e.Nc; T = 'float' if fp32 else 'double'; bs1, bb1, bs2, bb2, bj = e.B; shells = sorted(set(bj.tolist()))
    o = [f'''extern "C" __global__ void hmul(const {T}* X, {T}* Y, long long n, long long base, int na, int nb, int nc,
    const unsigned int* LOWCAT, const int* LOFF, const int* IDX, const long long* CBASE, const long long* CNT) {{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const long long cb = CNT[nb], cc = CNT[nc], ia = i / (cb * cc), r = i - ia * cb * cc, ib = r / cc, ic = r - ib * cc;
    const unsigned int a = LOWCAT[LOFF[na] + ia], b = LOWCAT[LOFF[nb] + ib], c = LOWCAT[LOFF[nc] + ic];
    // class constants of the six possible moves: index 0 = the first word gains an up spin, 1 = it loses one
    const long long Bab0 = (na < {Nc} && nb > 0) ? CBASE[(na+1)*{Nc+1} + nb-1] : 0, Mab0 = nb > 0 ? CNT[nb-1] : 0;
    const long long Bab1 = (na > 0 && nb < {Nc}) ? CBASE[(na-1)*{Nc+1} + nb+1] : 0, Mab1 = nb < {Nc} ? CNT[nb+1] : 0;
    const long long Bbc0 = (nb < {Nc} && nc > 0) ? CBASE[na*{Nc+1} + nb+1] : 0, Mb0 = nb < {Nc} ? CNT[nb+1] : 0, Mc0 = nc > 0 ? CNT[nc-1] : 0;
    const long long Bbc1 = (nb > 0 && nc < {Nc}) ? CBASE[na*{Nc+1} + nb-1] : 0, Mb1 = nb > 0 ? CNT[nb-1] : 0, Mc1 = nc < {Nc} ? CNT[nc+1] : 0;
    const long long Bac0 = (na < {Nc} && nc > 0) ? CBASE[(na+1)*{Nc+1} + nb] : 0, Bac1 = (na > 0 && nc < {Nc}) ? CBASE[(na-1)*{Nc+1} + nb] : 0;
    const long long rowAB = ic, rowA = ia;
    int anti0 = 0, anti1 = 0; {T} acc0 = 0, acc1 = 0;
''']
    count = {J: 0 for J in shells}
    for k in range(e.nbonds):
        s1, i1, s2, i2, J = int(bs1[k]), int(bb1[k]), int(bs2[k]), int(bb2[k]), float(bj[k]); sh = shells.index(J); count[J] += 1
        if s1 > s2:
            s1, i1, s2, i2 = s2, i2, s1, i1
        w1, w2 = 'abc'[s1], 'abc'[s2]
        o.append(f'    {{ const unsigned int u = ({w1} >> {i1}) & 1u; if (u != (({w2} >> {i2}) & 1u)) {{ anti{sh}++; ')
        if (s1, s2) == (0, 1):
            o.append(f'acc{sh} += X[(u ? Bab1 : Bab0) + ((long long)IDX[a ^ {1 << i1}u] * (u ? Mab1 : Mab0) + IDX[b ^ {1 << i2}u]) * cc + ic]; }} }}\n')
        elif (s1, s2) == (1, 2):
            o.append(f'acc{sh} += X[(u ? Bbc1 : Bbc0) + (ia * (u ? Mb1 : Mb0) + IDX[b ^ {1 << i1}u]) * (u ? Mc1 : Mc0) + IDX[c ^ {1 << i2}u]]; }} }}\n')
        else:
            o.append(f'acc{sh} += X[(u ? Bac1 : Bac0) + ((long long)IDX[a ^ {1 << i1}u] * cb + ib) * (u ? Mc1 : Mc0) + IDX[c ^ {1 << i2}u]]; }} }}\n')
    diag = ' + '.join(f'{0.25*J!r} * ({count[J]} - 2 * anti{shells.index(J)})' for J in shells)
    off = ' + '.join(f'({T}){0.5*J!r} * acc{shells.index(J)}' for J in shells)
    o.append(f'    Y[base + i] = ({T})({diag}) * X[base + i] + {off};\n}}\n')
    src = ''.join(o)
    if len(shells) < 2:
        src = src.replace('int anti0 = 0, anti1 = 0;', 'int anti0 = 0;').replace(f'{T} acc0 = 0, acc1 = 0;', f'{T} acc0 = 0;')
    return src


class Stream3G(Stream3):
    def gpu(self, fp32=False):
        import cupy as cp
        self.cp = cp; self.dt = cp.float32 if fp32 else cp.float64; self.src = generate(self, fp32)
        self.k = cp.RawKernel(self.src, 'hmul'); self.g = [cp.asarray(x) for x in (self.LOWCAT, self.LOFF, self.IDX, self.CBASE.reshape(-1), self.CNT)]
        return self

    def mul(self, X, Y):
        for na, nb, nc, base, size in self.classes:
            self.k(((size+255)//256,), (256,), (X, Y, np.int64(size), np.int64(base), np.int32(na), np.int32(nb), np.int32(nc), *self.g))
        return Y


if __name__ == '__main__':
    import cupy as cp
    if sys.argv[1] == 'check':
        for A1, A2, nup, J in (((3, 0), (0, 2), 9, (1.0,)), ((3, 0), (0, 2), 7, (1.0, 0.3)), ((2, 0), (0, 2), 5, (1.0, -0.2)), ((3, 0), (0, 2), 3, (1.0, 0.3))):
            e = Stream3G(A1, A2, nup, J).gpu(); x = np.random.default_rng(0).standard_normal(e.dim); X = cp.asarray(x); Y = cp.zeros_like(X); e.mul(X, Y)
            print(f'{e.N} sites, {nup} up, J = {J}: generated kernel against numpy {float(cp.abs(Y - cp.asarray(e.mul_numpy(x))).max()):.1e}', flush=True)
    else:
        v = [int(t) for t in sys.argv[2].split(',')]; A1, A2 = (v[0], v[1]), (v[2], v[3]); nups = [int(t) for t in sys.argv[3].split(',')]
        J = tuple(float(t) for t in sys.argv[4].split(',')) if len(sys.argv) > 4 and sys.argv[4][0] in '-0123456789' else (1.0,); fp32 = 'fp32' in sys.argv
        K = next((int(x.split('=')[1]) for x in sys.argv if x.startswith('lanczos=')), 0)
        for nup in nups:
            e = Stream3G(A1, A2, nup, J).gpu(fp32); n = e.dim; rec = dict(kernel='generated', N=e.N, nup=nup, J=J, dim=n, bonds=e.nbonds, fp32=fp32)
            X = cp.random.standard_normal(n, dtype=e.dt); X /= cp.linalg.norm(X); Y = cp.zeros_like(X)
            e.mul(X, Y); cp.cuda.Device().synchronize(); ts = []
            for _ in range(5):
                t0 = time.perf_counter(); e.mul(X, Y); cp.cuda.Device().synchronize(); ts.append(time.perf_counter()-t0)
            rec['product_seconds'] = min(ts); rec['seconds_per_state'] = min(ts)/n; rec['pool_GiB'] = cp.get_default_memory_pool().total_bytes()/2**30
            if K:
                V, Z, P = X, Y, None; al, be = [], []; b = 0.0; t0 = time.perf_counter()
                for s in range(K):
                    e.mul(V, Z)
                    if P is not None:
                        Z -= e.dt(b)*P
                    a = float(cp.dot(V, Z)); al.append(a); Z -= e.dt(a)*V; b = float(cp.linalg.norm(Z)); be.append(b); Z /= e.dt(b)
                    P, V, Z = V, Z, (P if P is not None else cp.empty_like(V))
                Tm = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
                rec['lanczos_steps'] = K; rec['lowest'] = float(np.linalg.eigvalsh(Tm)[0]); rec['lanczos_seconds'] = time.perf_counter()-t0
            print(json.dumps(rec), flush=True); del X, Y; cp.get_default_memory_pool().free_all_blocks()
