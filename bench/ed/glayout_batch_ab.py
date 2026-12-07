#!/usr/bin/env python3
"""LayoutEngine on a GPU: where the time of one product goes (expand / pair / fold), and a product of rb vectors at once
(vectors stored as the columns of a C-ordered (dim, R) array, so the rb values of a row are adjacent: one gather reads
rb consecutive numbers, and every index table is read once for rb vectors).  Prototype outside the engine: the extra
kernels are compiled from the engine's own type settings; (expand, fold) = (table, table) only.

For each block: the scalar product's kernel times, then for rb in --rb the time per vector of a product of R vectors in
groups of rb, and the largest difference from R scalar products.

Usage: glayout_batch_ab.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK[,BLOCK...] [--R 8] [--rb 1,2,4,8] [--reps 3]"""
import sys, os, json, time, math, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout

EXTRA = r'''
extern "C" __global__ void expandb(const T* x, T* X, const RW* P, const CODE_T* PC, const TA* TE, long long n, long long dim,
        const unsigned char* CJ, int rb, long long S, long long k0) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (t >= n * rb) return;
    long long i = t / rb; int k = (int)(t - i * rb);
    unsigned long long j = P[i];
    if (j >= (unsigned long long)dim) { X[t] = dn(TA(0.0)); return; }
    TA v = up(x[(long long)j * S + k0 + k]);
#if ANTIU
    if (CJ[PC[i]] & 1) v = conj(v);
#endif
    X[t] = dn(TE[PC[i]] * v);
}
extern "C" __global__ void foldb(const T* Y, T* y, const unsigned int* F, const CODE_T* FC, const TA* TF, long long n,
        const unsigned char* CJ, int rb, long long S, long long k0) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (t >= n * rb) return;
    long long r = t / rb; int k = (int)(t - r * rb);
    TA v = up(Y[(long long)F[r] * rb + k]);
#if ANTIU
    unsigned char cj = CJ[FC[r]]; if (cj & 1) v = conj(v);
#endif
    v = TF[FC[r]] * v;
#if ANTIU
    if (cj & 2) v = TA(v.real(), 0.0);
#endif
    long long o = r * S + k0 + k;
    y[o] = dn(up(y[o]) + v);
}
'''


def module(e):
    fl = 'float' if e.fp32 else 'double'
    src = edc_glayout.CUDA + EXTRA
    src = src.replace('TYPE', fl if e.real else f'complex<{fl}>').replace('ACC_T', 'double' if e.real else 'complex<double>')
    src = src.replace('REALBLOCK', '1' if e.real else '0').replace('STORE_R', fl).replace('ANTIU', '1' if e.antiunitary else '0')
    src = src.replace('ROW_T', 'unsigned long long' if e._rtype is np.uint64 else 'unsigned int')
    src = src.replace('CODE_T', 'unsigned char' if e._ctype is np.uint8 else 'unsigned short')
    src = src.replace('CONJ(', '(' if e.real else 'conj(').replace('VEC2_T', 'float2' if e.fp32 else 'double2')
    src = src.replace('ATOMIC_ADD(y + j, v);', f'atomicAdd(y + j, ({fl})v);' if e.real else
                      f'atomicAdd(({fl}*)(y + j), ({fl})v.real()); atomicAdd(({fl}*)(y + j) + 1, ({fl})v.imag());')
    mod = cp.RawModule(code=src, options=('-std=c++17',))
    return mod.get_function('expandb'), mod.get_function('foldb')


def sync():
    cp.cuda.Device().synchronize()


def profile_scalar(e, x, y, reps):
    """Seconds per product in expand, pair and fold kernels (each launch synchronised)."""
    T = dict(expand=0.0, pair=0.0, fold=0.0, zero=0.0)
    dim = e.dim; w = np.int32(e.w)
    for _ in range(reps):
        sync(); t = time.perf_counter(); y[...] = 0; sync(); T['zero'] += time.perf_counter()-t
        for q in sorted(e._bs):
            lay = e._layout(q); b = e._bs[q]; Y = e._buf[1][:lay.nexp]
            for n2 in range(e.P2):
                nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
                if not (nrow and Mc):
                    continue
                b0 = int(lay._BASE[n2]); cnt = nrow*Mc; X = e._buf[0][:cnt]; Yc = Y[b0:b0+cnt]
                sync(); t = time.perf_counter()
                e._ke(((cnt+255)//256,), (256,), (x, X, lay.P[b0:b0+cnt], lay.PC[b0:b0+cnt], e._TE, np.int64(cnt), np.int64(dim), e._CJ))
                sync(); T['expand'] += time.perf_counter()-t; t = time.perf_counter()
                e._kp(((cnt+255)//256,), (256,), (X, Yc, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'],
                      np.int32(b['nb']), np.int32(Mc), np.int64(cnt), w, np.float64(b['dsum'])))
                sync(); T['pair'] += time.perf_counter()-t
            sync(); t = time.perf_counter()
            for F, FC in zip(lay.F, lay.FC):
                e._kf(((dim+255)//256,), (256,), (Y, y, F, FC, e._TF, np.int64(dim), e._CJ))
            sync(); T['fold'] += time.perf_counter()-t
    return {k: v/reps for k, v in T.items()}


def batched_product(e, kb, X, Y, rb, bufs):
    """Y = H X for X, Y of shape (dim, R), R a multiple of rb, rb columns at a time."""
    ke, kf = kb; dim = e.dim; R = X.shape[1]; w = np.int32(e.w); S = np.int64(R)
    Y[...] = 0
    for k0 in range(0, R, rb):
        for q in sorted(e._bs):
            lay = e._layout(q); b = e._bs[q]; Yb = bufs[1][:lay.nexp*rb]
            for n2 in range(e.P2):
                nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
                if not (nrow and Mc):
                    continue
                b0 = int(lay._BASE[n2]); cnt = nrow*Mc; Xb = bufs[0][:cnt*rb]; Yc = Yb[b0*rb:(b0+cnt)*rb]; m = cnt*rb
                ke(((m+255)//256,), (256,), (X, Xb, lay.P[b0:b0+cnt], lay.PC[b0:b0+cnt], e._TE, np.int64(cnt), np.int64(dim), e._CJ,
                   np.int32(rb), S, np.int64(k0)))
                e._kp(((m+255)//256,), (256,), (Xb, Yc, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'],
                      np.int32(b['nb']), np.int32(Mc*rb), np.int64(m), w, np.float64(b['dsum'])))
            m = dim*rb
            for F, FC in zip(lay.F, lay.FC):
                kf(((m+255)//256,), (256,), (Yb, Y, F, FC, e._TF, np.int64(dim), e._CJ, np.int32(rb), S, np.int64(k0)))
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
    ap.add_argument('nup', type=int); ap.add_argument('blocks')
    ap.add_argument('--R', type=int, default=8); ap.add_argument('--rb', default='1,2,4,8'); ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--precision', default='fp64')
    a = ap.parse_args()
    v = [int(t) for t in a.vectors.split(',')]; J = [float(t) for t in a.J.split(',')]
    cl = L.LatticeCluster(a.kind, (v[0], v[1]), (v[2], v[3])); N = cl.N
    model = edc.SpinHalfModel(N)
    for sh, Jv in enumerate(J, start=1):
        if Jv:
            for b0, b1 in cl.bonds(sh):
                model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*a.alpha)
    blocks = hs.sectors(cl, a.nup, N-a.nup)
    for bi in [int(t) for t in a.blocks.split(',')]:
        k, ir, fl, pops, mult = blocks[bi]
        cp.get_default_memory_pool().free_all_blocks(); sync(); t0 = time.perf_counter()
        e = edc_glayout.LayoutEngine(model, a.nup, cl, k, ir, fl, device='gpu', point_ops=pops, precision=a.precision)
        sync(); setup = time.perf_counter()-t0
        rec = dict(kind=a.kind, N=N, alpha=a.alpha, nup=a.nup, block=bi, irrep=ir, flip=fl, dim=int(e.dim), real=bool(e.real),
                   antiunitary=bool(e.antiunitary), expand=e.expand, fold=e.fold, setup_s=setup,
                   gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        if (e.expand, e.fold) != ('table', 'table'):
            rec['skip'] = 'mode not (table, table)'; print(json.dumps(rec), flush=True); continue
        dt = e.dtype; R = a.R
        rng = np.random.default_rng(7)
        Xh = rng.standard_normal((e.dim, R)) if e.real else rng.standard_normal((e.dim, R)) + 1j*rng.standard_normal((e.dim, R))
        X = cp.asarray(Xh.astype(dt)); del Xh
        Yref = cp.empty_like(X); x = cp.empty(e.dim, dt); y = cp.empty(e.dim, dt)
        for r in range(R):                                            # reference: R scalar products
            x[...] = X[:, r]; e.matvec(x, y); Yref[:, r] = y
        x[...] = X[:, 0]; e.matvec(x, y)                              # warm-up
        ts = []
        for _ in range(a.reps):
            sync(); t = time.perf_counter(); e.matvec(x, y); sync(); ts.append(time.perf_counter()-t)
        rec['scalar_product_s'] = float(np.median(ts))
        rec['scalar_split_s'] = profile_scalar(e, x, y, a.reps)
        lays = [e._layout(q) for q in sorted(e._bs)]
        cmax = max(int((e._NROW*l._Mc).max()) for l in lays); ymax = max(l.nexp for l in lays)
        rec['cmax'] = cmax; rec['ymax'] = ymax; rec['layouts'] = len(lays)
        del x, y
        kb = module(e); vs = np.dtype(dt).itemsize; rec['batched'] = []
        Y = cp.empty_like(X)
        for rb in [int(t) for t in a.rb.split(',')]:
            if R % rb:
                continue
            free = cp.cuda.Device().mem_info[0] + cp.get_default_memory_pool().free_bytes()
            need = (cmax + ymax)*rb*vs
            if need > 0.9*free:
                rec['batched'].append(dict(rb=rb, skip=f'buffers {need/2**30:.1f} GiB > free {free/2**30:.1f} GiB')); continue
            cp.get_default_memory_pool().free_all_blocks()
            bufs = (cp.empty(cmax*rb, dt), cp.empty(ymax*rb, dt))
            batched_product(e, kb, X, Y, rb, bufs); sync()              # warm-up (compilation)
            ts = []
            for _ in range(a.reps):
                sync(); t = time.perf_counter(); batched_product(e, kb, X, Y, rb, bufs); sync(); ts.append(time.perf_counter()-t)
            err = float(cp.abs(Y - Yref).max() / cp.abs(Yref).max())
            tp = float(np.median(ts))
            rec['batched'].append(dict(rb=rb, product_R_s=tp, per_vector_s=tp/R, speedup_vs_scalar=rec['scalar_product_s']/(tp/R),
                                       max_rel_diff=err, buffers_gib=need/2**30))
            del bufs
        print(json.dumps(rec), flush=True)
        del e, X, Y, Yref
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
