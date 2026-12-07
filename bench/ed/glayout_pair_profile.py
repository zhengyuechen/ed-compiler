#!/usr/bin/env python3
"""One launch of the layout engine's pair kernel on the largest class of one block, for a profiler (ncu).  Prints the
class, the bytes of the class's vector and the time of the launch.
Usage: glayout_pair_profile.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK [--precision fp64|fp32] [--real-form] [--generic]"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout

ap = argparse.ArgumentParser()
ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
ap.add_argument('nup', type=int); ap.add_argument('block', type=int)
ap.add_argument('--precision', default='fp64'); ap.add_argument('--real-form', action='store_true'); ap.add_argument('--generic', action='store_true'); ap.add_argument('--reps', type=int, default=20)
a = ap.parse_args()
v = [int(t) for t in a.vectors.split(',')]; J = [float(t) for t in a.J.split(',')]
cl = L.LatticeCluster(a.kind, (v[0], v[1]), (v[2], v[3])); N = cl.N
model = edc.SpinHalfModel(N)
for sh, Jv in enumerate(J, start=1):
    if Jv:
        for b0, b1 in cl.bonds(sh):
            model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*a.alpha)
k, ir, fl, pops, mult = hs.sectors(cl, a.nup, N-a.nup)[a.block]
e = edc_glayout.LayoutEngine(model, a.nup, cl, k, ir, fl, device='gpu', point_ops=pops, precision=a.precision, real_form=a.real_form)
q = sorted(e._bs)[0]; lay = e._layout(q); b = e._bs[q]
n2 = max((n for n in range(e.P2) if e._NROW[n] and lay._Mc[n]), key=lambda n: int(e._NROW[n])*int(lay._Mc[n]))
nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2]); cnt = nrow*Mc
rng = np.random.default_rng(1); Xh = rng.standard_normal(cnt) if e.real else rng.standard_normal(cnt)+1j*rng.standard_normal(cnt)
X = cp.asarray(Xh.astype(e.dtype)); Y = cp.empty_like(X)
kp = e._kp if a.generic else e._pair_kernel(b['nb'])
# locality bound: the same kernel, but every neighbour row is replaced by a row within 8 of the entry's own row
loc_src = e._cuda_src.replace('long long rr = (long long)OFF[v >> w] + IDX[v & lom]; acc += JXY[b] * up(X[rr * M + col]);',
    'long long rr = (long long)OFF[v >> w] + IDX[v & lom]; rr = r + (long long)((int)(rr & 15) - 8); rr = rr < 0 ? 0 : (rr >= NR_ ? NR_ - 1 : rr); acc += JXY[b] * up(X[rr * M + col]);')
loc_src = loc_src.replace('long long r = i / M; int col = (int)(i - r * M);', 'long long r = i / M; int col = (int)(i - r * M); const long long NR_ = n / M;', 1)
# second bound: the neighbour row 1-8 rows away, but computed through the same lookups (the instruction mix of the engine)
assert loc_src != e._cuda_src
EXTRA = r"""
// (a) the unrolled kernel with restrict-qualified vectors (read-only cache path for X)
extern "C" __global__ void pair_r(const T* __restrict__ X, T* __restrict__ Y, const unsigned int* __restrict__ W, const int* __restrict__ OFF,
        const int* __restrict__ IDX, const unsigned int* __restrict__ MASK, const double* __restrict__ JXY, const double* __restrict__ JZ,
        int nb, int M, long long n, int w, double dsum) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA acc = 0.0; double d = dsum;
#pragma unroll
    for (int b = 0; b < NBC; b++) {
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom]; acc += JXY[b] * up(X[rr * M + col]); }
    }
    Y[i] = dn(d * up(X[i]) + 0.5 * acc);
}
#if REALBLOCK
// (b) two adjacent columns per thread (M even): one bond loop, one 2-wide load per neighbour row (real blocks)
typedef VEC2 T2;
extern "C" __global__ void pair2(const T* __restrict__ X, T* __restrict__ Y, const unsigned int* __restrict__ W, const int* __restrict__ OFF,
        const int* __restrict__ IDX, const unsigned int* __restrict__ MASK, const double* __restrict__ JXY, const double* __restrict__ JZ,
        int nb, int M, long long n, int w, double dsum) {
    long long i2 = (long long)blockIdx.x * blockDim.x + threadIdx.x; long long i = 2 * i2; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; double a0 = 0.0, a1 = 0.0, d = dsum;
    const T2* X2 = reinterpret_cast<const T2*>(X);
#pragma unroll
    for (int b = 0; b < NBC; b++) {
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom];
                           T2 x = __ldg(X2 + ((rr * M + col) >> 1)); a0 += JXY[b] * (double)x.x; a1 += JXY[b] * (double)x.y; }
    }
    T2 xi = X2[i >> 1], yo; yo.x = (T)(d * (double)xi.x + 0.5 * a0); yo.y = (T)(d * (double)xi.y + 0.5 * a1);
    reinterpret_cast<T2*>(Y)[i >> 1] = yo;
}
#else
// (b') complex blocks: two adjacent columns per thread, two loads per neighbour row
extern "C" __global__ void pair2(const T* __restrict__ X, T* __restrict__ Y, const unsigned int* __restrict__ W, const int* __restrict__ OFF,
        const int* __restrict__ IDX, const unsigned int* __restrict__ MASK, const double* __restrict__ JXY, const double* __restrict__ JZ,
        int nb, int M, long long n, int w, double dsum) {
    long long i2 = (long long)blockIdx.x * blockDim.x + threadIdx.x; long long i = 2 * i2; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA a0 = 0.0, a1 = 0.0; double d = dsum;
#pragma unroll
    for (int b = 0; b < NBC; b++) {
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom];
                           const T* p = X + rr * M + col; a0 += JXY[b] * up(p[0]); a1 += JXY[b] * up(p[1]); }
    }
    Y[i] = dn(d * up(X[i]) + 0.5 * a0); Y[i + 1] = dn(d * up(X[i + 1]) + 0.5 * a1);
}
#endif
"""
kx = cp.RawModule(code=f'#define NBC {int(b["nb"])}\n' + e._cuda_src + EXTRA.replace('VEC2', 'float2' if e.fp32 else 'double2').replace('REALBLOCK', '1' if e.real else '0'), options=('-std=c++17',))
kr = kx.get_function('pair_r'); k2 = kx.get_function('pair2') if Mc % 2 == 0 else None
kloc = cp.RawModule(code=f'#define NBC {int(b["nb"])}\n' + loc_src, options=('-std=c++17',)).get_function('pair')
args = (X, Y, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'], np.int32(b['nb']), np.int32(Mc), np.int64(cnt), np.int32(e.w), np.float64(b['dsum']))
def tm(f):
    f(); cp.cuda.Device().synchronize(); ts = []
    for _ in range(a.reps):
        cp.cuda.Device().synchronize(); t = time.perf_counter(); f(); cp.cuda.Device().synchronize(); ts.append(time.perf_counter()-t)
    return float(np.median(ts))
g = ((cnt+255)//256,)
Z = cp.empty_like(X)
rec = dict(block=a.block, real=bool(e.real), precision=a.precision, n2=n2, nrow=nrow, M=Mc, nb=int(b['nb']), w=int(e.w), X_bytes=int(X.nbytes),
           t_generic=tm(lambda: e._kp(g, (256,), args)), t_unrolled=tm(lambda: e._pair_kernel(b['nb'])(g, (256,), args)),
           t_local=tm(lambda: kloc(g, (256,), args)), t_copy=tm(lambda: cp.copyto(Z, X)), t_restrict=tm(lambda: kr(g, (256,), args)))
Y0 = Y.copy(); e._pair_kernel(b['nb'])(g, (256,), args); Y0 = Y.copy()
kr(g, (256,), args); rec['restrict_diff'] = float(cp.abs(Y - Y0).max())
if k2 is not None:
    g2 = ((cnt//2+255)//256,)
    rec['t_two_columns'] = tm(lambda: k2(g2, (256,), args)); k2(g2, (256,), args); rec['two_columns_diff'] = float(cp.abs(Y - Y0).max())
rec['copy_GBps'] = 2*X.nbytes/rec['t_copy']/1e9
print(json.dumps(rec), flush=True)
