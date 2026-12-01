#!/usr/bin/env python3
"""The CPU layout product (edc_glayout.LayoutEngine, device='cpu') split into its three steps, and one variant with the
local connections stored.  One thread.

    OMP_NUM_THREADS=1 glay_seg.py out.json [a1x a1y a2x a2y nup flip]

The product of edc_glayout, step by step (the CPU branch of LayoutEngine._product, re-issued here with clocks):
    expand   X[e] = phase * x[P[e]]              every entry of a layout reads its compact row (stored tables P, PC)
    pair     Y = H_q X                           per row r of the pair word: for every bond b of the pair q whose two spins
                                                 differ, the target row OFF[(W[r]^m_b) >> w] + IDX[(W[r]^m_b) & lom] is
                                                 computed, then applied to all M columns (adjacent in memory)
    fold     y[i] += phase * Y[F[i]]             every compact row reads one entry per pair of the orbit (tables F, FC)
Variant `pre`: the targets and the diagonal of every row of every class are stored (int32 per row and bond, one double
per row), so the pair step reads them instead of computing them; arithmetic in the same order (results bit-identical)."""
import os, sys, json, time, ctypes
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
assert os.environ.get('OMP_NUM_THREADS') == '1'
import numpy as np, edc, edc_lattices as L, edc_glayout as eg

PRE = r'''
#include <stdint.h>
void pair_pre(const double* X, double* Y, const int32_t* TG, const double* D, const double* C2, int nb, int64_t M, int64_t nrow) {
  for (int64_t r = 0; r < nrow; r++) { double* y = Y + r * M; const double* x = X + r * M; const int32_t* tg = TG + r * nb;
    for (int64_t c = 0; c < M; c++) y[c] = 0;
    for (int b = 0; b < nb; b++) { if (tg[b] < 0) continue; const double* xs = X + (int64_t)tg[b] * M; const double c2 = C2[b];
      for (int64_t c = 0; c < M; c++) y[c] += c2 * xs[c]; }
    const double d = D[r]; for (int64_t c = 0; c < M; c++) y[c] += d * x[c]; } }
/* the same with only the active bonds of each row (CSR: RP[r] .. RP[r+1] into TGC target rows and BC bond numbers) */
void pair_csr(const double* X, double* Y, const int64_t* RP, const int32_t* TGC, const uint8_t* BC, const double* D, const double* C2, int64_t M, int64_t nrow) {
  for (int64_t r = 0; r < nrow; r++) { double* y = Y + r * M; const double* x = X + r * M;
    for (int64_t c = 0; c < M; c++) y[c] = 0;
    for (int64_t e = RP[r]; e < RP[r + 1]; e++) { const double* xs = X + (int64_t)TGC[e] * M; const double c2 = C2[BC[e]];
      for (int64_t c = 0; c < M; c++) y[c] += c2 * xs[c]; }
    const double d = D[r]; for (int64_t c = 0; c < M; c++) y[c] += d * x[c]; } }
'''
a1x, a1y, a2x, a2y, NUP, FLIP = (int(v) for v in sys.argv[2:8]) if len(sys.argv) > 7 else (2, 0, 0, 4, 12, 0)
cl = L.LatticeCluster('kagome', (a1x, a1y), (a2x, a2y)); m = cl.heisenberg(1.0)
e = eg.LayoutEngine(m, NUP, cl, cl.momenta()[0], 'X0', FLIP, device='cpu')
assert e.real and e.dtype == np.float64 and e.fold != 'scatter' and e.expand != 'fly', (e.real, e.dtype, e.fold, e.expand)
lib = e._clib; pre, _, _ = edc.compile_source(PRE, 'glpre'); P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p); I64 = ctypes.c_int64

# stored local connections: per layout q and class n2, targets (row of the target pair word, -1 = bond not active) and diagonal
t0 = time.perf_counter(); tabs = {}; pre_bytes = 0
for q in sorted(e._bs):
    lay = e._layout(q); b = e._bs[q]
    for n2 in range(e.P2):
        nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
        if not (nrow and Mc):
            continue
        W = np.asarray(e._kW[n2][:nrow]).astype(np.int64); OFF = np.asarray(e._kOFF[n2]).astype(np.int64); IDX = np.asarray(e._kIDX).astype(np.int64)
        nb = int(b['nb']); MASK = np.asarray(b['MASK'][:nb]).astype(np.int64); lom = (1 << e.w) - 1
        TG = np.full((nrow, nb), -1, np.int32); D = np.full(nrow, float(b['dsum']))
        for bb in range(nb):                          # the order of the kernel: d -= 0.5 JZ[b] bond by bond
            mm = int(MASK[bb]); t = W & mm; act = (t != 0) & (t != mm); v = W ^ mm
            TG[act, bb] = (OFF[v[act] >> e.w] + IDX[v[act] & lom]).astype(np.int32); D[act] -= 0.5*float(b['JZ'][bb])
        act = TG >= 0; RP = np.zeros(nrow + 1, np.int64); RP[1:] = np.cumsum(act.sum(1))
        TGC = np.ascontiguousarray(TG[act]); BC = np.ascontiguousarray(np.nonzero(act)[1].astype(np.uint8))     # row-major: bond order kept
        tabs[(q, n2)] = (np.ascontiguousarray(TG), D, np.array([0.5*float(b['JXY'][bb]) for bb in range(nb)]), nb, RP, TGC, BC)
        pre_bytes += TG.nbytes + D.nbytes; csr_bytes = globals().get('csr_bytes', 0) + RP.nbytes + TGC.nbytes + BC.nbytes + D.nbytes
t_pre = time.perf_counter() - t0


def product(x, y, variant, clock):
    y[...] = 0; dim = e.dim
    for q in sorted(e._bs):
        lay = e._layout(q); b = e._bs[q]; n = lay.nexp; X = e._buf[0][:n]; Y = e._buf[1][:n]
        t = time.perf_counter(); lib.expand(P_(x), P_(X), P_(lay.P), P_(lay.PC), P_(e._TE), I64(n), I64(dim), P_(e._CJ)); clock['expand'] += time.perf_counter() - t
        t = time.perf_counter()
        for n2 in range(e.P2):
            nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
            if nrow and Mc:
                b0 = int(lay._BASE[n2]); cnt = nrow*Mc; Xc, Yc = X[b0:b0+cnt], Y[b0:b0+cnt]
                if variant == 'pre':
                    TG, D, C2, nb = tabs[(q, n2)][:4]
                    pre.pair_pre(P_(Xc), P_(Yc), P_(TG), P_(D), P_(C2), ctypes.c_int(nb), I64(Mc), I64(nrow))
                elif variant == 'csr':
                    TG, D, C2, nb, RP, TGC, BC = tabs[(q, n2)]
                    pre.pair_csr(P_(Xc), P_(Yc), P_(RP), P_(TGC), P_(BC), P_(D), P_(C2), I64(Mc), I64(nrow))
                else:
                    lib.pair(P_(Xc), P_(Yc), P_(e._kW[n2]), P_(e._kOFF[n2]), P_(e._kIDX), P_(b['MASK']), P_(b['JXY']), P_(b['JZ']),
                             ctypes.c_int(b['nb']), I64(Mc), I64(nrow), ctypes.c_int(e.w), ctypes.c_double(b['dsum']))
        clock['pair'] += time.perf_counter() - t
        t = time.perf_counter()
        for F, FC in zip(lay.F, lay.FC):
            lib.fold(P_(Y), P_(y), P_(F), P_(FC), P_(e._TF), I64(dim), P_(e._CJ))
        clock['fold'] += time.perf_counter() - t
    return y


x = np.random.default_rng(1).standard_normal(e.dim); y0 = np.zeros(e.dim); y1 = np.zeros(e.dim); y2 = np.zeros(e.dim); y3 = np.zeros(e.dim)
e.matvec(x, y0); product(x, y1, 'compute', dict(expand=0, pair=0, fold=0)); product(x, y2, 'pre', dict(expand=0, pair=0, fold=0)); product(x, y3, 'csr', dict(expand=0, pair=0, fold=0))
same = dict(own_vs_engine=float(np.abs(y1 - y0).max()), pre_vs_engine=float(np.abs(y2 - y0).max()), csr_vs_engine=float(np.abs(y3 - y0).max()))
lays = {q: e._layout(q) for q in e._bs}
info = dict(layouts=len(lays), entries=int(sum(l.nexp for l in lays.values())), entries_per_row=sum(l.nexp for l in lays.values())/e.dim,
            rows_and_columns={str(q): [(int(e._NROW[n2]), int(l._Mc[n2])) for n2 in range(e.P2) if int(l._Mc[n2])] for q, l in lays.items()},
            layout_tables_MiB=e.stored_bytes/2**20, local_tables_MiB=pre_bytes/2**20, local_tables_csr_MiB=csr_bytes/2**20, local_tables_build_s=t_pre,
            buffers_MiB=(e._buf[0].nbytes + e._buf[1].nbytes)/2**20)
reps = max(3, int(1.0/max(1e-4, (lambda t: (product(x, y1, 'compute', dict(expand=0, pair=0, fold=0)), time.perf_counter() - t)[1])(time.perf_counter()))))
V = ('compute', 'pre', 'csr')
T = {v: dict(expand=[], pair=[], fold=[], total=[]) for v in V}
for rnd in range(9):
    for v in (V if rnd % 2 == 0 else V[::-1]):
        c = dict(expand=0.0, pair=0.0, fold=0.0); t = time.perf_counter()
        for _ in range(reps):
            product(x, y1, v, c)
        tot = (time.perf_counter() - t)/reps
        for k in c:
            T[v][k].append(c[k]/reps)
        T[v]['total'].append(tot)
med = {v: {k: float(np.median(a)) for k, a in T[v].items()} for v in T}
print(f'{cl.N} sites, dim {e.dim:,}: {info["layouts"]} layouts, {info["entries"]:,} entries ({info["entries_per_row"]:.2f} per row); layout tables {info["layout_tables_MiB"]:.2f} MiB, '
      f'buffers {info["buffers_MiB"]:.2f} MiB, stored local connections {info["local_tables_MiB"]:.3f} MiB dense / {info["local_tables_csr_MiB"]:.3f} MiB CSR (built in {t_pre*1e3:.1f} ms); classes (rows, columns): {info["rows_and_columns"]}', flush=True)
print(f'  check: own product - engine {same["own_vs_engine"]:.1e}, with stored local connections - engine {same["pre_vs_engine"]:.1e} (CSR {same["csr_vs_engine"]:.1e})', flush=True)
for v in med:
    s = med[v]; print(f'  {v:8s}: H v {s["total"]*1e3:.3f} ms = expand {s["expand"]*1e3:.3f} ({100*s["expand"]/s["total"]:.0f} %) + pair {s["pair"]*1e3:.3f} ({100*s["pair"]/s["total"]:.0f} %) '
                      f'+ fold {s["fold"]*1e3:.3f} ({100*s["fold"]/s["total"]:.0f} %)', flush=True)
json.dump(dict(cluster=f'kagome ({a1x},{a1y})x({a2x},{a2y})', N=cl.N, nup=NUP, flip=FLIP, dim=e.dim, info=info, check=same, reps=reps, median=med, all=T), open(sys.argv[1], 'w'), indent=1)
