#!/usr/bin/env python3
"""LayoutEngine on a GPU: the pair kernel (H_q on the columns of a layout, about 70 % of a product) against a variant
with a stored neighbour table.

The engine's kernel finds, for every entry and every bond of the pair, whether the bond flips, the flipped word and its
row (two table lookups), then gathers X of that row.  The variant stores per row of a class the rows it reaches (ELL
layout: K = number of bonds slots, -1 = none) and the diagonal, so the kernel only gathers; all off-diagonal couplings
of the pair must be equal (nearest-neighbour XXZ).  Prototype outside the engine; (expand, fold) = (table, table).

Usage: glayout_pair_ab.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK[,BLOCK...] [--precision fp64|fp32] [--reps 5]"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout

EXTRA = r'''
extern "C" __global__ void buildell(int* NB, double* DG, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JZ, int nb, long long nrow, int w, double dsum, int K) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (r >= nrow) return;
    unsigned int wd = W[r], lom = (1u << w) - 1u; double d = dsum; int k = 0;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; NB[r * K + k++] = OFF[v >> w] + IDX[v & lom]; }
    }
    for (; k < K; k++) NB[r * K + k] = -1;
    DG[r] = d;
}
// rows of a class in slots: NB[r*K + k]; columns adjacent in memory (entry i = r*M + col)
extern "C" __global__ void pairell(const T* X, T* Y, const int* NB, const double* DG, int K, int M, long long n, double c) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    const int* nb = NB + r * K; TA acc = 0.0;
    for (int k = 0; k < K; k++) { int rr = nb[k]; if (rr < 0) break; acc += up(X[(long long)rr * M + col]); }
    Y[i] = dn(DG[r] * up(X[i]) + c * acc);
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
    return mod.get_function('buildell'), mod.get_function('pairell')


def sync():
    cp.cuda.Device().synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
    ap.add_argument('nup', type=int); ap.add_argument('blocks')
    ap.add_argument('--precision', default='fp64'); ap.add_argument('--reps', type=int, default=5)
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
        sync()
        rec = dict(kind=a.kind, N=N, alpha=a.alpha, nup=a.nup, block=bi, irrep=ir, flip=fl, dim=int(e.dim), real=bool(e.real),
                   precision=a.precision, expand=e.expand, fold=e.fold, setup_s=time.perf_counter()-t0)
        if (e.expand, e.fold) != ('table', 'table'):
            rec['skip'] = 'mode'; print(json.dumps(rec), flush=True); continue
        kbuild, kell = module(e); dt = e.dtype; w = np.int32(e.w)
        rng = np.random.default_rng(3)
        old = new = build = 0.0; maxdiff = 0.0; ell_bytes = 0; nent = 0; classes = []
        for q in sorted(e._bs):
            lay = e._layout(q); b = e._bs[q]
            jxy = cp.asnumpy(b['JXY']) if isinstance(b['JXY'], cp.ndarray) else np.asarray(b['JXY'])
            assert np.allclose(jxy, jxy[0]), 'pair couplings not uniform: the ELL variant assumes one J_xy'
            c = 0.5*float(jxy[0]); K = int(b['nb'])
            for n2 in range(e.P2):
                nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
                if not (nrow and Mc):
                    continue
                cnt = nrow*Mc; nent += cnt
                Xh = rng.standard_normal(cnt) if e.real else rng.standard_normal(cnt) + 1j*rng.standard_normal(cnt)
                X = cp.asarray(Xh.astype(dt)); Y0 = cp.empty_like(X); Y1 = cp.empty_like(X)
                sync(); t = time.perf_counter()
                NB = cp.empty(nrow*K, np.int32); DG = cp.empty(nrow, np.float64)
                kbuild(((nrow+255)//256,), (256,), (NB, DG, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JZ'], np.int32(K),
                       np.int64(nrow), w, np.float64(b['dsum']), np.int32(K)))
                sync(); build += time.perf_counter()-t
                # trim K to the largest number of flipping bonds in this class
                Kc = int(cp.max(cp.sum(NB.reshape(nrow, K) >= 0, axis=1)))
                if Kc < K:
                    NB = cp.ascontiguousarray(NB.reshape(nrow, K)[:, :Kc]).reshape(-1)
                ell_bytes += NB.nbytes + DG.nbytes
                args_old = (X, Y0, e._kW[n2], e._kOFF[n2], e._kIDX, b['MASK'], b['JXY'], b['JZ'], np.int32(K), np.int32(Mc),
                            np.int64(cnt), w, np.float64(b['dsum']))
                args_new = (X, Y1, NB, DG, np.int32(Kc), np.int32(Mc), np.int64(cnt), np.float64(c))
                grid = ((cnt+255)//256,)
                e._kp(grid, (256,), args_old); kell(grid, (256,), args_new); sync()
                to = []; tn = []
                for _ in range(a.reps):
                    sync(); t = time.perf_counter(); e._kp(grid, (256,), args_old); sync(); to.append(time.perf_counter()-t)
                    sync(); t = time.perf_counter(); kell(grid, (256,), args_new); sync(); tn.append(time.perf_counter()-t)
                old += float(np.median(to)); new += float(np.median(tn))
                d = float(cp.abs(Y1 - Y0).max() / max(float(cp.abs(Y0).max()), 1e-300)); maxdiff = max(maxdiff, d)
                classes.append(dict(n2=n2, nrow=nrow, M=Mc, K=Kc, old_s=float(np.median(to)), new_s=float(np.median(tn))))
                del X, Y0, Y1, NB, DG
                cp.get_default_memory_pool().free_all_blocks()
        rec.update(entries=nent, pair_old_s=old, pair_ell_s=new, speedup=old/new if new else None, ell_build_s=build,
                   ell_gib=ell_bytes/2**30, max_rel_diff=maxdiff, ns_per_entry_old=old/nent*1e9, ns_per_entry_new=new/nent*1e9,
                   biggest=sorted(classes, key=lambda x: -x['old_s'])[:3])
        print(json.dumps(rec), flush=True)
        del e
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
