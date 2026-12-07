#!/usr/bin/env python3
"""LayoutEngine on a GPU: the pair kernel against a variant that finds the flips of a row once and shares them across
the row's columns.

The engine's kernel runs one thread per entry, so the threads of the M columns of a row repeat the same bond loop (bit
tests, flipped word, two lookups for its row).  The variant gives a thread block RB consecutive rows: one warp per row
finds the flipping bonds with a ballot (in bond order), stores their rows and couplings in shared memory, and every
thread then streams entries of the block's rows, reading the shared list.  The sums run in the same order as in the
engine's kernel, so the results are bit-identical.  Prototype outside the engine; (expand, fold) = (table, table).

Usage: glayout_pairsh_ab.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK[,BLOCK...] [--precision fp64|fp32] [--reps 5]
       [--targets 512,1024,2048] [--threads 128,256] [--real-form]"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout

EXTRA = r'''
#define RBMAX 64
#define NBMAX 48
extern "C" __global__ void pairsh(const T* X, T* Y, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JXY, const double* JZ, int nb, int M, long long nrow, int w, double dsum, int RB) {
    __shared__ int SR[RBMAX * NBMAX];
    __shared__ double SJ[RBMAX * NBMAX];
    __shared__ double SD[RBMAX];
    __shared__ int SK[RBMAX];
    long long r0 = (long long)blockIdx.x * RB;
    int nr = (int)min((long long)RB, nrow - r0);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    unsigned int lom = (1u << w) - 1u;
    for (int j = warp; j < nr; j += nw) {
        unsigned int wd = W[r0 + j]; int k = 0;
        for (int b0 = 0; b0 < nb; b0 += 32) {
            int b = b0 + lane; bool f = false; int rr = 0;
            if (b < nb) { unsigned int m = MASK[b], t = wd & m; f = t && t != m; if (f) { unsigned int v = wd ^ m; rr = OFF[v >> w] + IDX[v & lom]; } }
            unsigned int bal = __ballot_sync(0xffffffffu, f);
            if (f) { int pos = k + __popc(bal & ((1u << lane) - 1u)); SR[j * NBMAX + pos] = rr; SJ[j * NBMAX + pos] = JXY[b]; }
            k += __popc(bal);
        }
        if (lane == 0) {
            double d = dsum;
            for (int b = 0; b < nb; b++) { unsigned int m = MASK[b], t = wd & m; if (t && t != m) d -= 0.5 * JZ[b]; }
            SD[j] = d; SK[j] = k;
        }
    }
    __syncthreads();
    long long base = r0 * M; int ne = nr * M;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        int j = e / M, col = e - j * M;
        const int* rr = SR + j * NBMAX; const double* jj = SJ + j * NBMAX; int K = SK[j];
        TA acc = 0.0;
        for (int k = 0; k < K; k++) acc += jj[k] * up(X[(long long)rr[k] * M + col]);
        long long i = base + e;
        Y[i] = dn(SD[j] * up(X[i]) + 0.5 * acc);
    }
}

// warp-local variant: a warp holds whole rows (32 // M rows of M <= 32 columns, or one row whose columns it loops over).
// The lanes of a row test its bonds M at a time (b = column + M t), the warp's ballots give each row its 64-bit flip mask,
// the rows of the flips go to the warp's own region of shared memory (no block barrier), and every lane then sums over the
// set bits of its row's mask in bond order, as the engine's kernel does.
#ifndef WPB
#define WPB 8
#endif

// branchless form of the engine's kernel: every bond reads an entry (its own row when the bond does not flip, with
// coefficient 0), so the threads of a warp that straddles rows do not diverge.  NBC: the bond count as a compile-time
// constant (0 = runtime), so the loop can be unrolled.
#ifndef NBC
#define NBC 0
#endif
extern "C" __global__ void pairbl(const T* X, T* Y, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JXY, const double* JZ, int nb, int M, long long n, int w, double dsum) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA acc = 0.0; double d = dsum;
#if NBC
    const int NBR = NBC;
#pragma unroll
#else
    const int NBR = nb;
#endif
    for (int b = 0; b < NBR; b++) {
        unsigned int m = MASK[b], t = wd & m; bool f = t && t != m;
        unsigned int v = f ? (wd ^ m) : wd;
        long long rr = (long long)OFF[v >> w] + IDX[v & lom];
        d -= f ? 0.5 * JZ[b] : 0.0;
        acc += (f ? JXY[b] : 0.0) * up(X[rr * M + col]);
    }
    Y[i] = dn(d * up(X[i]) + 0.5 * acc);
}
// the engine's kernel with the bond count fixed at compile time and the loop unrolled
extern "C" __global__ void pairun(const T* X, T* Y, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JXY, const double* JZ, int nb, int M, long long n, int w, double dsum) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA acc = 0.0; double d = dsum;
#if NBC
#pragma unroll
    for (int b = 0; b < NBC; b++) {
#else
    for (int b = 0; b < nb; b++) {
#endif
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom]; acc += JXY[b] * up(X[rr * M + col]); }
    }
    Y[i] = dn(d * up(X[i]) + 0.5 * acc);
}

#define SRW 1536
extern "C" __global__ void pairw(const T* X, T* Y, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JXY, const double* JZ, int nb, int M, long long nrow, int w, double dsum, int rpw) {
    __shared__ int SR[WPB * SRW];
    int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    long long gw = (long long)blockIdx.x * WPB + wib;
    unsigned int lom = (1u << w) - 1u;
    if (M <= 32) {
        int k = lane / M, c = lane - k * M; long long r = gw * rpw + k;
        bool act = k < rpw && r < nrow;
        unsigned int wd = act ? W[r] : 0u; int* sr = SR + wib * SRW + k * nb;
        unsigned int low = M == 32 ? 0xffffffffu : ((1u << M) - 1u);
        unsigned long long fm = 0ull;
        for (int t = 0; M * t < nb; t++) {
            int b = c + M * t; bool f = false;
            if (act && b < nb) { unsigned int m = MASK[b], u = wd & m; f = u && u != m; if (f) { unsigned int v = wd ^ m; sr[b] = OFF[v >> w] + IDX[v & lom]; } }
            unsigned int bal = __ballot_sync(0xffffffffu, f);
            if (k < rpw) fm |= (unsigned long long)((bal >> (k * M)) & low) << (M * t);
        }
        __syncwarp();
        if (!act) return;
        TA acc = 0.0; double d = dsum;
        while (fm) { int b = __ffsll((long long)fm) - 1; fm &= fm - 1ull; d -= 0.5 * JZ[b]; acc += JXY[b] * up(X[(long long)sr[b] * M + c]); }
        long long i = r * M + c;
        Y[i] = dn(d * up(X[i]) + 0.5 * acc);
    } else {
        long long r = gw; if (r >= nrow) return;
        unsigned int wd = W[r]; int* sr = SR + wib * SRW; unsigned long long fm = 0ull;
        for (int t = 0; 32 * t < nb; t++) {
            int b = lane + 32 * t; bool f = false;
            if (b < nb) { unsigned int m = MASK[b], u = wd & m; f = u && u != m; if (f) { unsigned int v = wd ^ m; sr[b] = OFF[v >> w] + IDX[v & lom]; } }
            fm |= (unsigned long long)__ballot_sync(0xffffffffu, f) << (32 * t);
        }
        __syncwarp();
        double d = dsum; unsigned long long g = fm;
        while (g) { int b = __ffsll((long long)g) - 1; g &= g - 1ull; d -= 0.5 * JZ[b]; }
        for (int c = lane; c < M; c += 32) {
            TA acc = 0.0; unsigned long long h = fm;
            while (h) { int b = __ffsll((long long)h) - 1; h &= h - 1ull; acc += JXY[b] * up(X[(long long)sr[b] * M + c]); }
            long long i = r * M + c;
            Y[i] = dn(d * up(X[i]) + 0.5 * acc);
        }
    }
}
'''


def module(e, wpb=8, nbc=0):
    fl = 'float' if e.fp32 else 'double'
    src = edc_glayout.CUDA + EXTRA
    src = src.replace('TYPE', fl if e.real else f'complex<{fl}>').replace('ACC_T', 'double' if e.real else 'complex<double>')
    src = src.replace('REALBLOCK', '1' if e.real else '0').replace('STORE_R', fl).replace('ANTIU', '1' if e.antiunitary else '0')
    src = src.replace('ROW_T', 'unsigned long long' if e._rtype is np.uint64 else 'unsigned int')
    src = src.replace('CODE_T', 'unsigned char' if e._ctype is np.uint8 else 'unsigned short')
    src = src.replace('CONJ(', '(' if e.real else 'conj(').replace('VEC2_T', 'float2' if e.fp32 else 'double2')
    src = src.replace('ATOMIC_ADD(y + j, v);', f'atomicAdd(y + j, ({fl})v);' if e.real else
                      f'atomicAdd(({fl}*)(y + j), ({fl})v.real()); atomicAdd(({fl}*)(y + j) + 1, ({fl})v.imag());')
    mod = cp.RawModule(code=f'#define WPB {wpb}\n#define NBC {nbc}\n' + src, options=('-std=c++17',))
    return mod.get_function('pairsh'), mod.get_function('pairw'), mod.get_function('pairbl'), mod.get_function('pairun')


def sync():
    cp.cuda.Device().synchronize()


def timed(f, reps):
    f(); sync(); ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter()-t)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
    ap.add_argument('nup', type=int); ap.add_argument('blocks')
    ap.add_argument('--precision', default='fp64'); ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--targets', default='512,1024,2048'); ap.add_argument('--threads', default='128,256')
    ap.add_argument('--real-form', action='store_true'); ap.add_argument('--kernels', default='sh,w4,w8')
    a = ap.parse_args()
    targets = [int(t) for t in a.targets.split(',')]; threads = [int(t) for t in a.threads.split(',')]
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
        e = edc_glayout.LayoutEngine(model, a.nup, cl, k, ir, fl, device='gpu', point_ops=pops, precision=a.precision, real_form=a.real_form)
        sync()
        rec = dict(kind=a.kind, N=N, alpha=a.alpha, nup=a.nup, block=bi, irrep=ir, flip=fl, dim=int(e.dim), real=bool(e.real),
                   antiunitary=bool(e.antiunitary), precision=a.precision, expand=e.expand, fold=e.fold, setup_s=time.perf_counter()-t0)
        if (e.expand, e.fold) != ('table', 'table'):
            rec['skip'] = 'mode'; print(json.dumps(rec), flush=True); continue
        ks = a.kernels.split(','); mods = {wp: module(e, wp) for wp in (4, 8)}; nbc = int(next(iter(e._bs.values()))['nb']); modc = module(e, 8, nbc); ksh = mods[8][0]; dt = e.dtype; w = np.int32(e.w)
        rng = np.random.default_rng(3)
        old = 0.0; new = {(t, th): 0.0 for t in targets for th in threads} if 'sh' in ks else {}
        for kk in ks:
            if kk != 'sh':
                new[(kk, 0)] = 0.0; best = 0.0; maxdiff = 0.0; nent = 0; classes = []
        for q in sorted(e._bs):
            lay = e._layout(q); b = e._bs[q]; K = int(b['nb'])
            assert K <= 48, 'pairsh: at most 48 bonds in a pair'
            for n2 in range(e.P2):
                nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
                if not (nrow and Mc):
                    continue
                cnt = nrow*Mc; nent += cnt
                Xh = rng.standard_normal(cnt) if e.real else rng.standard_normal(cnt) + 1j*rng.standard_normal(cnt)
                X = cp.asarray(Xh.astype(dt)); Y0 = cp.empty_like(X); Y1 = cp.empty_like(X)
                args_old = (X, Y0, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'], np.int32(K), np.int32(Mc),
                            np.int64(cnt), w, np.float64(b['dsum']))
                to = timed(lambda: e._kp(((cnt+255)//256,), (256,), args_old), a.reps); old += to
                row = dict(n2=n2, nrow=nrow, M=Mc, old_s=to)
                tb = None
                for kk in [x for x in ks if x in ('bl', 'blc', 'unc')]:
                    assert K == nbc or kk == 'bl', 'compile-time bond count differs between layouts'
                    kf = {'bl': mods[8][2], 'blc': modc[2], 'unc': modc[3]}[kk]
                    Y1[...] = 0
                    tn = timed(lambda: kf(((cnt+255)//256,), (256,), args_old[:1] + (Y1,) + args_old[2:]), a.reps); new[(kk, 0)] += tn
                    d = float(cp.abs(Y1 - Y0).max()); maxdiff = max(maxdiff, d)
                    row[kk] = tn; tb = tn if tb is None else min(tb, tn)
                for kk in [x for x in ks if x.startswith('w')]:
                    wp = int(kk[1:]); rpw = max(1, 32 // Mc) if Mc <= 32 else 1
                    assert rpw * K <= 1536
                    args = (X, Y1, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'], np.int32(K), np.int32(Mc),
                            np.int64(nrow), w, np.float64(b['dsum']), np.int32(rpw))
                    nw = (nrow + rpw - 1) // rpw; g = ((nw + wp - 1) // wp,); kw = mods[wp][1]
                    Y1[...] = 0
                    tn = timed(lambda: kw(g, (32 * wp,), args), a.reps); new[(kk, 0)] += tn
                    d = float(cp.abs(Y1 - Y0).max()); maxdiff = max(maxdiff, d)
                    row[kk] = tn; tb = tn if tb is None else min(tb, tn)
                for t in (targets if 'sh' in ks else []):
                    RB = max(1, min(64, -(-t // Mc)))
                    for th in threads:
                        args = (X, Y1, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'], np.int32(K), np.int32(Mc),
                                np.int64(nrow), w, np.float64(b['dsum']), np.int32(RB))
                        g = ((nrow+RB-1)//RB,)
                        tn = timed(lambda: ksh(g, (th,), args), a.reps); new[(t, th)] += tn
                        d = float(cp.abs(Y1 - Y0).max()); maxdiff = max(maxdiff, d)
                        row[f'{t}/{th}'] = tn; tb = tn if tb is None else min(tb, tn)
                best += tb; classes.append(row)
                del X, Y0, Y1
                cp.get_default_memory_pool().free_all_blocks()
        rec.update(entries=nent, pair_old_s=old, pairsh_s={f'{t}/{th}': s for (t, th), s in new.items()},
                   best_fixed=min(new.items(), key=lambda kv: kv[1])[0], speedup_fixed=old/min(new.values()),
                   speedup_best_per_class=old/best, max_abs_diff=maxdiff,
                   biggest=sorted(classes, key=lambda x: -x['old_s'])[:3])
        print(json.dumps(rec), flush=True)
        del e
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
