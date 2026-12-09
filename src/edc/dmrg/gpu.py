"""The GPU engine of the layer DMRG (one GPU, double precision), merged from the former modules edc.dmrg.gpu,
edc.dmrg.gpu, edc.dmrg.gpu, edc.dmrg.gpu, edc.dmrg.gpu, edc.dmrg.gpu, edc.dmrg.gpu and
edc.dmrg.gpu.  The default engine is DMRGGPU3g1slab:

    import edc.dmrg.layer as ed, edc.dmrg.gpu as eg
    lat = ed.kagome_cylinder(7, 3); eng = eg.DMRGGPU3g1slab(ed.Model(lat), lat.N // 2, 0, seed=0)
    E, eng, rows = eg.run(ed.Model(lat), 2400, cls=eg.DMRGGPU3g1slab)

The classes are the layers it is built from; each adds one thing to the one before (their measured history is in
docs/VERSIONS.md and benchmarks/results/):
    DMRGGPU, DMRGGPU1, DMRGGPU1b   the layer products on the device (Tables, Product), environments on the host
    DMRGGPU2                       environments grown on the device (PlanDev, grow_left_dev, grow_right_dev)
    DMRGGPU3                       the moves between layers on the device (tall_qr for thin factorisations)
    DMRGGPU3r                      a record of every layer solve (reslog, cap_table)
    DMRGGPU3g                      the layer products as grouped cuBLAS calls (Grouped, ProductG); base of the torus engine
    DMRGGPU3gr                     grouped products with the solve record; the memory pool emptied before every solve
    DMRGGPU3g1slab                 S^L and S^R in one device block (ProductG1slab); optional thick-restart solve (trlan)

Notes of the former modules follow, in this order.

--- from the former module edc_dmrg_factor
Thin factorisation of a tall block for the DMRG moves, with the tall part as matrix products only.

A (m x n, m >= n) = Q C, Q with orthonormal columns: Gram matrix G = A^T A (one product, on the device when A lives
there), columns scaled to unit norm, Cholesky of the small matrix on the host, Q1 = A T1; the same once more on Q1
(the first pass leaves an orthogonality error of about eps * cond(A)^2, the second removes it: "Cholesky QR 2").
C = L2^T L1^T diag(d) is n x n, and its singular value decomposition (host, small) gives the Schmidt values.
Returns None when the block is not tall, not of full rank to working precision, or the check of the second Gram
matrix fails; the caller then uses an ordinary SVD.
--- from the former module edc_dmrg_gpu
GPU back end of the layer DMRG of edc.dmrg.layer.py (one GPU, double precision).

Version 0 (the baseline): the lowest state of the effective Hamiltonian of a layer is found on the GPU -- the Lanczos
vectors live there and every product with the effective Hamiltonian runs there -- while the moves between layers
(singular value decompositions, sketched expansion, growth of the environments) stay on the host in the compiled
library of edc.dmrg.layer.py.  For every layer solve the environments of that layer and the offset tables of its plan are
copied to the device.

The product is the stacked form of edc.dmrg.layer.py (theta in two layouts, M per left label and U per right label):
    left half    out_i = LH_i M_i + GL_i S^L_i       S^L_i: column slabs of M moved by the operators Y_t of the left bond
    right half   oU_j  = U_j RH_j + S^R_j GR_j       S^R_j: row slabs of U moved by the operators X_t of the right bond
    layer        oU   += (Hamiltonian inside the layer) U
The slab moves are CUDA kernels with one thread per output number: the thread finds its label, term, layer state and
position by binary search in the offset tables of the plan and gathers its few sources.  The matrix products are one
cuBLAS call per label.

Couplings two layers apart (J2 on kagome) are not in this back end yet.
--- from the former module edc_dmrg_devenv
Layer DMRG GPU backends derived from edc.dmrg.gpu.DMRGGPU1b.

  DMRGGPU2   version 1 with one item moved: the environments grow on the device and stay there.  After a move the
             new left (right) environment of the next layer is
                 LH' = U^T [ (LH M + GL S^L) + H_layer U ]     GL' = U^T S^R_scaled            (grow to the right)
                 RH' = [ (U RH + S^R GR) + H_layer U ] M^T     GR' = S^L_scaled M^T             (grow to the left)
             label by label, with the slab kernels of edc.dmrg.gpu and one cuBLAS product per label; the layer solves
             then find their environments on the device (no upload per solve).  Moves, sketch and plans are as in
             version 1 (host, one BLAS thread).
Nearest-neighbour couplings only, like the rest of the GPU back end.
--- from the former module edc_dmrg_devmove
GPU back end of the layer DMRG, round 3: the moves between layers on the device.  Versions 1 and 2
(tags dmrg-gpu-v1, dmrg-gpu-v2) are not touched; the classes here subclass version 2 (environments on the device).

Version 2 at D = 2400 spends 63 of its 109 s in the moves: sketch of the expansion on the host 28 s,
assembling and transfers 12 s, small SVDs 8 s, Gram/Cholesky 5.5 s, host SVD of small blocks 3 s.  Changes:
  1. The layer tensors stay on the device for the whole run: a solve no longer downloads its result, a move no longer
     uploads a tensor.
  2. Sketch of the expansion: the slabs S^R (S^L) of the solved tensor with the slab kernel of the product, then per
     label one product with a random matrix drawn on the device; the random directions too are drawn on the device.
  3. Assembling: kept columns, carried part of the neighbour tensor (C M_next) and both layout changes on the device.
  4. The many small blocks (fewer than 48 columns, or not four times taller than wide) go to the host together in one
     transfer, LAPACK decomposes them as before, the kept vectors come back in one transfer.
  5. The heavy blocks: version 1's Cholesky QR 2, with the Cholesky factorisations and the SVD of the small square
     factor on the host.
Random numbers come from cupy's generator (seeded with the run's seed), so runs are not digit-identical to version 2.
Nearest-neighbour couplings only, like the rest of the GPU back end.
--- from the former module edc_dmrg_solvelog
Version 3 of the GPU layer DMRG with a record of every layer solve: how many Krylov vectors it used
and the residual estimate at its end against the tolerance.  A solve stops when the estimate b |y_last| falls below
tol * max(1, |E|), or when the 40 reserved vectors are used up; "used 40" alone does not say whether the tolerance was
reached at that step, the residual does.  The arithmetic of the solve is that of edc.dmrg.gpu.DMRGGPU3 line by line
(same random stream, same energies digit by digit); only the record is added.

    eng.reslog   one entry per solve: sweep (counted from 1), D of the sweep, layer, tensor size n, vectors k,
                 residual estimate, tolerance (absolute), capped = k reached the reserve with the residual above tolerance
    cap_table(eng)   per sweep: solves, solves that used all vectors, of those above tolerance, largest residual / tolerance
--- from the former module edc_dmrg_grouped
GPU back end of the layer DMRG, v3 with ONE change: the matrix products of one product
with the effective Hamiltonian are issued as four grouped cuBLAS calls instead of one or two cupy matmuls per label.

The three-level measurement found that the layers of 3 spins take 4-5 ms per product on the H100 at 1/7 of the
work of the large layers: their time is the launch of ~2 x (left labels + right labels) small matrix products from Python
(cp.matmul, and `O += GL @ SL` = product, temporary, addition).  Here every product of a layer is one problem of
cublasDgemmGroupedBatched (cuBLAS >= 12.5; variable sizes in one call):
    left half    O_i  = LH_i M_i          (beta 0)     then   O_i  += GL_i S^L_i     (beta 1)
    right half   oU_j = U_j RH_j          (beta 0)     then   oU_j += S^R_j GR_j     (beta 1)
The buffers of a Product (M, S^L, O, U, S^R, oU) and the environments do not move during a solve, so the device arrays of
pointers are built once per Product.  Everything else (slab kernels, layouts, Lanczos, moves, environments) is v3
unchanged.  Labels without LH (layer 0) or without coupling terms are left out of the corresponding call, as in v3.

Row-major C (m x n) = A (m x k) B (k x n) is column-major C^T = B^T A^T: cuBLAS gets (m', n', k') = (n, m, k),
A' = B (ld n), B' = A (ld k), C' = C (ld n).  If the library has no grouped call, the class falls back to v3's loops.
--- from the former module edc_dmrg_groupedlog
v3g with the record of v3r (kagome gap stage 4, 2026-11-24): the layer products as grouped cuBLAS calls
(edc.dmrg.gpu.ProductG, the GPU production default from 2026-11-24) and, for every layer solve, the number of Krylov
vectors used and the residual estimate against the tolerance (edc.dmrg.gpu.DMRGGPU3r).  Nothing else changes: the
solve is v3r's line by line with ProductG in place of eg.Product, the moves are v3's.

    eng = DMRGGPU3gr(model, nup, K, seed=0)       as DMRGGPU3r; eng.reslog, edc.dmrg.gpu.cap_table(eng)
    eng.free_pool = True (default)                the cupy memory pool gives its free blocks back before every layer solve
                                                  and every move, and after every sweep.  Without it the pool keeps the
                                                  Krylov blocks of earlier layers (each 40 x the tensor, a different size
                                                  per layer): ~78 GiB on YC8 at D = 2400 with 33 GiB in use, and the next
                                                  block cannot be allocated (also at 128 spins, and at D = 3200,
                                                  where one block is 33 GB).  Version gr2 (2026-11-24).
    eng.krylov = 40, eng.krylov_fallback          the reserve of Krylov vectors of a solve; if the device runs out of memory
                                                  the solve is repeated with the next smaller reserve (24, then 16) and
                                                  the event is kept in eng.oom.  The arithmetic of a solve that fits is
                                                  unchanged.
    eng.sweep_log                                 per sweep: D, expansion, energy, discarded weight, seconds, pool GiB

Compared with v3r with explore/kagome_gap/stage4.py (cls=r against the default): 32 spins, D = 400, identical to 7e-15
per sweep; a saved 104-spin K = 1 triplet at D = 2400, 5.1e-6 apart after one ladder and 12 closing sweeps,
no solve above tolerance in either.
--- from the former module edc_dmrg_sharedslab
v3gr2 with ONE change (2026-11-24): the slabs S^L and S^R of a Product share one block of device memory.

A product with the effective Hamiltonian (edc.dmrg.gpu.Product.apply, edc.dmrg.gpu.ProductG.apply) runs in this order:
    sl_build writes S^L  ->  left matrix products read S^L (O_i += GL_i S^L_i)  ->  m2u
    sr_build writes S^R  ->  right matrix products read S^R (oU_j += S^R_j GR_j)  ->  hr_add, u2m_add
S^L is not read after the left products and S^R is written in full by sr_build before it is read (the kernel is launched
over all SR.size elements), so the two can live in the same block of max(|S^L|, |S^R|) numbers.  The moves use one slab
each from a fresh build (move_right: sr_build then S^R; move_left: sl_build then S^L; edc.dmrg.gpu).  Kernels, matrix
products, their order and the Krylov solve are those of v3gr2; the views S^L_i, S^R_j keep their sizes and shapes, only
their addresses change.  All kernels and cuBLAS calls of a Product go to one stream in program order.

What it saves: min(|S^L|, |S^R|) per Product.  On YC8 the two slabs are 11.2 n each for the largest tensor n against 40 n
for the Krylov reserve and ~70 n at the peak of a solve: about one sixth of the peak.

    eng = DMRGGPU3g1slab(model, nup, K, seed=0)       everything else as edc.dmrg.gpu.DMRGGPU3gr

Check without a GPU: bench/dmrg/gpu/check_shared_slab.py (identical sweeps, tensors and solve records against v3gr2 on the
kernel emulation; the grouped cuBLAS path needs a GPU run).

Option (2026-12-06, off by default): thick-restart Lanczos with an FP32 Krylov basis for the layer solves.

    eng = DMRGGPU3g1slab(model, nup, K, seed=0, trlan=(12, 4))      basis of at most 12 vectors, 4 Ritz vectors kept
                                                                      at a restart; trlan_fp32=False keeps it in FP64;
                                                                      trlan_max_mv caps the products (default krylov)
Products, dot products, the tridiagonal/arrow matrix and the Ritz vector are FP64; only the stored basis is FP32
(two-pass classical Gram-Schmidt against it).  Same stop rule and solve record as v3r.  Device pool peak on YC6-60 and
YC8-56 at D = 2400: 41-45 % lower; end energies 2e-6 to 1.3e-5 below the default in every run, against a seed-to-seed
spread of the default of 7e-6 on YC8 (benchmarks/results/2026-12-06_dmrg-trlan-fp32/).
"""
import numpy as np
import scipy.linalg as sl
import time, math, ctypes
import cupy as cp
import edc.dmrg.layer as ed
import time
import time, math
from cupyx.scipy.linalg import solve_triangular
import time, ctypes


# ============================== dmrg_factor (was src/edc/dmrg/gpu.py)
def tall_qr(A, xp, to_host, to_dev):
    m, n = A.shape
    if m < n or n == 0:
        return None
    G = to_host(A.T @ A); d = np.sqrt(np.diag(G))
    if not np.all(d > 0) or not np.all(np.isfinite(d)):
        return None
    try:
        L1 = np.linalg.cholesky(G/np.outer(d, d)); T1 = sl.solve_triangular(L1, np.diag(1.0/d), lower=True).T     # D^-1 L1^-T
        Q1 = A @ to_dev(T1); G2 = to_host(Q1.T @ Q1)
        if not np.all(np.isfinite(G2)) or np.abs(G2 - np.eye(n)).max() > 0.05:
            return None
        L2 = np.linalg.cholesky(G2); T2 = sl.solve_triangular(L2, np.eye(n), lower=True).T                        # L2^-T
    except np.linalg.LinAlgError:
        return None
    return Q1 @ to_dev(T2), (L2.T @ L1.T)*d[None, :]


if __name__ == '__main__':                                             # self-test on the host
    rng = np.random.default_rng(0); ident = lambda x: x
    for m, n, lo in ((6000, 180, -6), (900, 180, -7), (400, 60, -3), (200, 200, -5), (3000, 120, -9)):
        X = np.linalg.qr(rng.standard_normal((m, n)))[0]*np.logspace(0, lo, n) @ np.linalg.qr(rng.standard_normal((n, n)))[0]
        X = np.concatenate([X, 1e-6*rng.standard_normal((m, n//5))], axis=1) if m > n + n//5 else X
        out = tall_qr(X, np, ident, ident)
        if out is None:
            print(f'{m} x {X.shape[1]}, singular values down to 1e{lo}: declined (ordinary SVD is used)'); continue
        Q, C = out; s = np.linalg.svd(C, compute_uv=False); s0 = np.linalg.svd(X, compute_uv=False)
        print(f'{m} x {X.shape[1]}, singular values down to 1e{lo}: |Q^T Q - 1| = {np.abs(Q.T @ Q - np.eye(Q.shape[1])).max():.1e}, |A - Q C| = {np.abs(X - Q @ C).max():.1e}, '
              f'singular values: largest absolute difference {np.abs(s - s0).max():.1e}')


# ============================== dmrg_gpu (was src/edc/dmrg/gpu.py)
_SRC = r'''
typedef long long i64;
__device__ inline int upper(const i64* a, int n, i64 x) { int lo = 0, hi = n; while (hi - lo > 1) { int m = (lo + hi) >> 1; if (a[m] <= x) lo = m; else hi = m; } return lo; }
__device__ inline int upper32(const int* a, int n, int x) { int lo = 0, hi = n; while (hi - lo > 1) { int m = (lo + hi) >> 1; if (a[m] <= x) lo = m; else hi = m; } return lo; }

/* S^L of every left label: block i is (WL_i x C_i); row = (term t, state a of the source label), column = (layer state, b) */
extern "C" __global__ void sl_build(const double* M, double* SL, i64 total, int nL, int S, int NT, const i64* SLoff, const int* C, const int* DL,
    const int* srcL, const int* wstL, const int* cst, const int* cum, const i64* Moff, const int* ptr, const int* ein, const double* ev) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int i = upper(SLoff, nL, x); i64 loc = x - SLoff[i]; int Ci = C[i]; int r = (int)(loc / Ci), c = (int)(loc % Ci);
  int t = -1, a = 0, is = -1;
  for (int tt = 0; tt < NT; tt++) { int s_ = srcL[i*NT+tt]; if (s_ < 0) continue; int w0 = wstL[i*NT+tt];
    if (r >= w0 && r < w0 + DL[s_]) { t = tt; a = r - w0; is = s_; break; } }
  if (t < 0) { SL[x] = 0.0; return; }
  const int* cu = cum + (i64)i*S; int sp = upper32(cu, S, c); int b = c - cu[sp];
  const double* Ms = M + Moff[is] + (i64)a*C[is]; double acc = 0.0;
  for (int e = ptr[t*S+sp]; e < ptr[t*S+sp+1]; e++) { int cs = cst[is*S + ein[e]]; if (cs >= 0) acc += ev[e]*Ms[cs + b]; }
  SL[x] = acc;
}
/* S^R of every right label: block j is (R_j x WR_j); row = (layer state, a), column = (term t, state b of the source label) */
extern "C" __global__ void sr_build(const double* U, double* SR, i64 total, int nR, int S, int NT, const i64* SRoff, const int* WR, const int* DR,
    const int* srcR, const int* wstR, const int* rst, const int* cum, const i64* Uoff, const int* ptr, const int* ein, const double* ev) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int j = upper(SRoff, nR, x); i64 loc = x - SRoff[j]; int W = WR[j]; int r = (int)(loc / W), w = (int)(loc % W);
  int t = -1, b = 0, js = -1;
  for (int tt = 0; tt < NT; tt++) { int s_ = srcR[j*NT+tt]; if (s_ < 0) continue; int w0 = wstR[j*NT+tt];
    if (w >= w0 && w < w0 + DR[s_]) { t = tt; b = w - w0; js = s_; break; } }
  if (t < 0) { SR[x] = 0.0; return; }
  const int* cu = cum + (i64)j*S; int sp = upper32(cu, S, r); int a = r - cu[sp];
  const double* Us = U + Uoff[js]; int Djs = DR[js]; double acc = 0.0;
  for (int e = ptr[t*S+sp]; e < ptr[t*S+sp+1]; e++) { int rs = rst[js*S + ein[e]]; if (rs >= 0) acc += ev[e]*Us[(i64)(rs + a)*Djs + b]; }
  SR[x] = acc;
}
/* oU += (Hamiltonian inside the layer) U, U layout: block j is (R_j x D_j) */
extern "C" __global__ void hr_add(const double* U, double* oU, i64 total, int nR, int S, const i64* Uoff, const int* DR, const int* rst, const int* cum,
    const int* ptr, const int* ein, const double* ev) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int j = upper(Uoff, nR, x); i64 loc = x - Uoff[j]; int Dj = DR[j]; int r = (int)(loc / Dj), b = (int)(loc % Dj);
  const int* cu = cum + (i64)j*S; int sp = upper32(cu, S, r); int a = r - cu[sp];
  const double* Us = U + Uoff[j]; double acc = 0.0;
  for (int e = ptr[sp]; e < ptr[sp+1]; e++) { int rs = rst[j*S + ein[e]]; if (rs >= 0) acc += ev[e]*Us[(i64)(rs + a)*Dj + b]; }
  oU[x] += acc;
}
/* U layout from M layout */
extern "C" __global__ void m2u(const double* M, double* U, i64 total, int nR, int S, const i64* Uoff, const int* DR, const int* cumr, const int* ul,
    const i64* Moff, const int* C, const int* cst) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int j = upper(Uoff, nR, x); i64 loc = x - Uoff[j]; int Dj = DR[j]; int r = (int)(loc / Dj), b = (int)(loc % Dj);
  const int* cu = cumr + (i64)j*S; int s = upper32(cu, S, r); int a = r - cu[s]; int i = ul[j*S+s];
  U[x] = M[Moff[i] + (i64)a*C[i] + cst[i*S+s] + b];
}
/* out (M layout) += oU (U layout) */
extern "C" __global__ void u2m_add(const double* oU, double* out, i64 total, int nL, int S, const i64* Moff, const int* C, const int* cumc, const int* mr,
    const i64* Uoff, const int* DR, const int* rst) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int i = upper(Moff, nL, x); i64 loc = x - Moff[i]; int Ci = C[i]; int a = (int)(loc / Ci), c = (int)(loc % Ci);
  const int* cu = cumc + (i64)i*S; int s = upper32(cu, S, c); int b = c - cu[s]; int j = mr[i*S+s];
  out[x] += oU[Uoff[j] + (i64)(rst[j*S+s] + a)*DR[j] + b];
}
'''
_mod = None
BLOCK = 256


def _kernel(name):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC, options=('-std=c++14',))
    return _mod.get_function(name)


def _launch(name, total, args):
    if total > 0:
        _kernel(name)(((int(total) + BLOCK - 1)//BLOCK,), (BLOCK,), args)


def _csr(ops, S):
    """Terms given as (out, in, value) lists -> one table sorted by (term, out state): ptr[t*S + s], in state, value."""
    ptr = np.zeros(len(ops)*S + 1, dtype=np.int32); ins, vals = [], []
    for t, (o, i, v) in enumerate(ops):
        o = np.asarray(o, dtype=np.int64); order = np.argsort(o, kind='stable'); cnt = np.bincount(o, minlength=S)
        ptr[t*S+1:(t+1)*S+1] = ptr[t*S] + np.cumsum(cnt); ins.append(np.asarray(i, dtype=np.int32)[order]); vals.append(np.asarray(v, dtype=np.float64)[order])
    return cp.asarray(ptr), cp.asarray(np.concatenate(ins) if ins else np.zeros(1, np.int32)), cp.asarray(np.concatenate(vals) if vals else np.zeros(1))


class Tables:
    """What does not depend on the bond dimensions: operators of the layers and of the stacks, on the device."""
    def __init__(self, model):
        self.H = [_csr([kd.H], kd.S) for kd in model.kinds]; lkeys = {}; rkeys = {}
        for r in range(model.n):
            if model.site_ls[r] >= 0:
                lkeys[model.site_ls[r]] = model.kinds[model.site_kind[r]].S
            if model.site_rs[r] >= 0:
                rkeys[model.site_rs[r]] = model.kinds[model.site_kind[r]].S
        self.L = {k: _csr(model.lstacks[k].ops, S) for k, S in lkeys.items()}
        self.R = {k: _csr(model.rstacks[k].ops, S) for k, S in rkeys.items()}


class Product:
    """The effective Hamiltonian of one layer on the device, for the bond dimensions of its plan."""
    def __init__(self, eng, r, prof):
        p = self.p = eng.plan[r]; md = eng.model; tb = eng.tables; self.prof = prof; assert p.c.NTH == 0, 'couplings two layers apart: not in the GPU back end yet'
        t0 = time.perf_counter()
        self.n = p.size; self.nL, self.nR, self.S = p.nL, p.nR, p.c.S; self.NTL, self.NTR = max(1, p.c.NTL), max(1, p.c.NTR)
        g = lambda a, dt: cp.asarray(np.ascontiguousarray(a, dtype=dt))
        self.DL, self.DR, self.C, self.R = (g(a, np.int32) for a in (p.DL, p.DR, p.C, p.R))
        self.cst, self.rst, self.ul, self.mr = (g(a, np.int32) for a in (p.cst, p.rst, p.ul, p.mr))
        self.cumc = g(np.cumsum(p.cw, axis=1) - p.cw, np.int32); self.cumr = g(np.cumsum(p.rh, axis=1) - p.rh, np.int32)
        self.Moff, self.Uoff = g(p.Moff, np.int64), g(p.Uoff, np.int64)
        self.srcL, self.wstL, self.srcR, self.wstR = (g(a, np.int32) for a in (p.srcL, p.wstL, p.srcR, p.wstR)); self.WRg = g(p.WR, np.int32)
        self.SLoff_h = ed._off(p.WL.astype(np.int64)*p.C); self.SRoff_h = ed._off(p.R.astype(np.int64)*p.WR)
        self.SLoff, self.SRoff = g(self.SLoff_h, np.int64), g(self.SRoff_h, np.int64)
        self.hasL = md.site_ls[r] >= 0 and r > 0; self.hasR = md.site_rs[r] >= 0 and r < md.n-1
        self.tL = tb.L[md.site_ls[r]] if self.hasL else None; self.tR = tb.R[md.site_rs[r]] if self.hasR else None; self.tH = tb.H[md.site_kind[r]]
        self.LH, self.GL, self.RH, self.GR = (cp.asarray(a) for a in (eng.LH[r], eng.GL[r], eng.RH[r+1], eng.GR[r+1]))
        n = self.n; self.Mb = cp.empty(n); self.Ob = cp.empty(n); self.U = cp.empty(n); self.oU = cp.empty(n)
        self.SL, self.SR = self._slabs(max(1, int(self.SLoff_h[-1])), max(1, int(self.SRoff_h[-1])))
        # views, made once: (LH_i, M_i, out_i, GL_i, SL_i) per left label, (U_j, RH_j, oU_j, SR_j, GR_j) per right label
        self.left = []; self.right = []
        for i in range(p.nL):
            Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
            if Di and Ci:
                a, b = int(p.Moff[i]), int(p.Moff[i+1]); st = W and self.hasL
                self.left.append((self.LH[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(Di, Di) if r > 0 else None, self.Mb[a:b].reshape(Di, Ci), self.Ob[a:b].reshape(Di, Ci),
                                  self.GL[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(Di, W) if st else None,
                                  self.SL[int(self.SLoff_h[i]):int(self.SLoff_h[i+1])].reshape(W, Ci) if st else None))
        for j in range(p.nR):
            Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
            if Dj and Rj:
                a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); st = W and self.hasR
                self.right.append((self.U[a:b].reshape(Rj, Dj), self.RH[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(Dj, Dj) if r < md.n-1 else None, self.oU[a:b].reshape(Rj, Dj),
                                   self.SR[int(self.SRoff_h[j]):int(self.SRoff_h[j+1])].reshape(Rj, W) if st else None,
                                   self.GR[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, Dj) if st else None))
        self._t('upload', t0)

    def _slabs(self, nl, nr):
        """The buffers of S^L (nl numbers) and S^R (nr numbers); two blocks here, one shared block in edc.dmrg.gpu."""
        return cp.empty(nl), cp.empty(nr)

    def _t(self, key, t0):
        cp.cuda.Device().synchronize(); t1 = time.perf_counter(); self.prof[key] = self.prof.get(key, 0.0) + t1 - t0
        return t1

    def to_u(self, x):
        """U layout (device) of a tensor given in the M layout (device)."""
        self.Mb[...] = x; n = self.n
        _launch('m2u', n, (self.Mb, self.U, np.int64(n), np.int32(self.nR), np.int32(self.S), self.Uoff, self.DR, self.cumr, self.ul, self.Moff, self.C, self.cst))
        return self.U

    def apply(self, v):
        i32, i64 = np.int32, np.int64; n = self.n; t = time.perf_counter(); self.Mb[...] = v; self.Ob.fill(0.0); self.oU.fill(0.0); t = self._t('copy', t)
        if self.hasL:
            ptr, ein, ev = self.tL
            _launch('sl_build', self.SL.size, (self.Mb, self.SL, i64(self.SL.size), i32(self.nL), i32(self.S), i32(self.NTL), self.SLoff, self.C, self.DL,
                                               self.srcL, self.wstL, self.cst, self.cumc, self.Moff, ptr, ein, ev))
        t = self._t('slab', t)
        for LH, M, O, GL, SL in self.left:
            if LH is not None:
                cp.matmul(LH, M, out=O)
            if GL is not None:
                O += GL @ SL
        t = self._t('gemm', t)
        _launch('m2u', n, (self.Mb, self.U, i64(n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.cumr, self.ul, self.Moff, self.C, self.cst))
        t = self._t('layout', t)
        if self.hasR:
            ptr, ein, ev = self.tR
            _launch('sr_build', self.SR.size, (self.U, self.SR, i64(self.SR.size), i32(self.nR), i32(self.S), i32(self.NTR), self.SRoff, self.WRg, self.DR,
                                               self.srcR, self.wstR, self.rst, self.cumr, self.Uoff, ptr, ein, ev))
        t = self._t('slab', t)
        for U, RH, oU, SR, GR in self.right:
            if RH is not None:
                cp.matmul(U, RH, out=oU)
            if GR is not None:
                oU += SR @ GR
        t = self._t('gemm', t)
        ptr, ein, ev = self.tH
        _launch('hr_add', n, (self.U, self.oU, i64(n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.rst, self.cumr, ptr, ein, ev))
        t = self._t('slab', t)
        _launch('u2m_add', n, (self.oU, self.Ob, i64(n), i32(self.nL), i32(self.S), self.Moff, self.C, self.cumc, self.mr, self.Uoff, self.DR, self.rst))
        t = self._t('layout', t)
        out = self.Ob.copy(); self._t('copy', t)
        return out


class DMRGGPU(ed.DMRG):
    """edc.dmrg.layer.DMRG with the layer solves on the GPU (version 0: everything else on the host)."""
    version = 'dmrg-solve'
    product_cls = Product                                              # the layer product (excited states wrap it)

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.tables = Tables(self.model); self.prof = {}; self.peak = 0; self.host = False; self.keep_dev = False; self._dev = None

    def solve(self, r, tol=1e-6, maxit=40):
        if self.host:
            return super().solve(r, tol, maxit)
        t00 = time.perf_counter(); pr = self.prof; H = self.product_cls(self, r, pr); n = H.n; t0 = time.perf_counter()
        v = cp.asarray(self.M[r]); v /= cp.linalg.norm(v)
        if self.noise > 0:
            xi = cp.asarray(self.rng.standard_normal(n)); v = v + (self.noise/float(cp.linalg.norm(xi)))*xi; v /= cp.linalg.norm(v)
        m = min(maxit, n); V = cp.empty((m, n)); V[0] = v; al = []; be = []; E = None; y = np.array([1.0]); k = 1
        t0 = H._t('lanczos', t0)
        for it in range(m):
            w = H.apply(V[it]); self.stats['products'] += 1; t0 = time.perf_counter()
            a = float(V[it] @ w); al.append(a); w -= a*V[it]
            if be:
                w -= be[-1]*V[it-1]
            w -= V[:k].T @ (V[:k] @ w); b = float(cp.linalg.norm(w))
            ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
            stop = b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or k == n or k == m
            if not stop:
                be.append(b); V[k] = w/b; k += 1
            t0 = H._t('lanczos', t0)
            if stop:
                break
        x = cp.asarray(y[:k]) @ V[:k]; x /= cp.linalg.norm(x); self.M[r] = cp.asnumpy(x); H._t('download', t0)
        self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes())
        self._dev = (r, H, x) if self.keep_dev else None
        del V, v
        self.stats['solves'] += 1; self.stats['t_products'] += time.perf_counter()-t00
        return E


class DMRGGPU1(DMRGGPU):
    """Version 1 = version 0 with ONE change: the factorisation of the tall blocks in the moves.  Version 0 hands every
    block (R_j x D_j, R_j up to 2^(layer spins) times D_j) to LAPACK's SVD on the host.  Here the solved tensor stays on
    the device, each block is factored there with matrix products only (edc.dmrg.gpu.tall_qr: Gram matrix and two
    Cholesky passes) and the host decomposes only the small square factor.  Blocks that are not tall or not of full
    rank to working precision take the old path.  The sketch of the expansion, the plans and the growth of the
    environments are unchanged (host)."""
    version = 'dmrg-svd-all'                                                # first attempt: every block through the device (slower than version 0)
    min_cols = 0; min_ratio = 1                                       # a block goes to the device if it has >= min_cols columns and >= min_ratio times as many rows

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.keep_dev = True; self.blocks_dev = 0; self.blocks_host = 0

    def _host_svd(self, A):
        t = time.perf_counter(); out = ('host',) + tuple(np.linalg.svd(A, full_matrices=False)); self.blocks_host += 1
        self.prof['mv_host_svd'] = self.prof.get('mv_host_svd', 0.0) + time.perf_counter() - t
        return out

    def _acc(self, key, t0):
        cp.cuda.Device().synchronize(); t1 = time.perf_counter(); self.prof[key] = self.prof.get(key, 0.0) + t1 - t0
        return t1

    def _factor(self, A):
        """A (device, tall): ('dev', Q, Uc, s, Vh) with A = (Q Uc) s Vh, Q on the device and the rest small on the host;
        or ('host', Us, s, Vh) from an ordinary SVD."""
        t = time.perf_counter(); out = tall_qr(A, cp, cp.asnumpy, cp.asarray) if A.shape[1] else None
        if out is None:
            self.blocks_host += 1; Us, s, Vh = np.linalg.svd(cp.asnumpy(A), full_matrices=False); self._acc('mv_fallback', t)
            return ('host', Us, s, Vh)
        t = self._acc('mv_gram_cholesky', t); Uc, s, Vh = np.linalg.svd(out[1]); self.blocks_dev += 1; self._acc('mv_small_svd', t)
        return ('dev', out[0], Uc, s, Vh)

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        dev = self._dev
        if self.host or dev is None or dev[0] != r:
            return super().move_right(r, Dmax, alpha, cutoff)
        _, H, x = dev; self._dev = None; _p = ed._p
        p = self.plan[r]; lib = self.lib; md = self.model; t0 = time.perf_counter()
        kv = self._sketch(p.DR, p.WR, p.R-p.DR, alpha, int(p.DR.sum()) < Dmax)
        eoff = ed._off(p.R.astype(np.int64)*kv); ooff = ed._off(p.WR.astype(np.int64)*kv)
        Om = self.rng.standard_normal(max(1, int(ooff[-1]))); E = np.zeros(max(1, int(eoff[-1])))
        if kv.any() or self.min_cols:
            U = np.empty(p.size); lib.m2u(p.ref, _p(self.M[r]), _p(U))
        if kv.any():
            lib.sr_apply(p.ref, _p(Om), _p(ooff), _p(kv), _p(U), _p(E), _p(eoff))
        t = self._acc('mv_sketch', t0); Ud = H.to_u(x); res = {}
        for j in np.nonzero((p.R > 0) & (p.DR+kv > 0))[0]:
            Rj, Dj = int(p.R[j]), int(p.DR[j]); n = Dj + int(kv[j]); B = None
            if kv[j]:
                B = E[eoff[j]:eoff[j+1]].reshape(p.R[j], kv[j])/math.sqrt(kv[j]) + (self.random/math.sqrt(p.R[j]))*self.rng.standard_normal((p.R[j], kv[j]))
            if n >= self.min_cols and Rj >= self.min_ratio*n:
                A = Ud[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(Rj, Dj)
                res[j] = self._factor(A if B is None else cp.concatenate([A, cp.asarray(alpha*B)], axis=1))
            else:
                A = U[p.Uoff[j]:p.Uoff[j+1]].reshape(Rj, Dj); res[j] = self._host_svd(A if B is None else np.concatenate([A, alpha*B], axis=1))
        keep = self._keep({j: v[-2] for j, v in res.items()}, Dmax, cutoff)
        pn = self.plan[r+1]; Mn = self.M[r+1]; old = p.DR.copy(); new = np.zeros_like(old)
        for j, k in keep.items():
            new[j] = k
        self.bond[r+1].dims[:] = new; p2 = ed.Plan(md, r, self.bond[r], self.bond[r+1]); pn2 = ed.Plan(md, r+1, self.bond[r+1], self.bond[r+2])
        t = time.perf_counter(); U2d = cp.zeros(p2.size); Mn2 = np.zeros(pn2.size); kept = 0.0
        for j, v in res.items():
            k = int(new[j]); s, Vh = v[-2], v[-1]
            if not k:
                continue
            if v[0] == 'dev':
                U2d[int(p2.Uoff[j]):int(p2.Uoff[j+1])] = (v[1] @ cp.asarray(np.ascontiguousarray(v[2][:, :k]))).ravel()
            else:
                U2d[int(p2.Uoff[j]):int(p2.Uoff[j+1])] = cp.asarray(np.ascontiguousarray(v[1][:, :k]).ravel())
            if old[j] and pn.C[j]:
                Cm = s[:k, None]*Vh[:k, :old[j]]; kept += float(np.sum(Cm*Cm))
                Mn2[pn2.Moff[j]:pn2.Moff[j+1]] = (Cm @ Mn[pn.Moff[j]:pn.Moff[j+1]].reshape(old[j], pn.C[j])).reshape(-1)
        U2 = cp.asnumpy(U2d); self._acc('mv_assemble', t); del res, U2d, H, x, Ud
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        M2 = np.zeros(p2.size); lib.u2m(p2.ref, _p(U2), _p(M2), 0)
        self.plan[r] = p2; self.M[r] = M2; self.plan[r+1] = pn2; self.M[r+1] = Mn2/np.linalg.norm(Mn2)
        t0 = time.perf_counter(); self._grow_left(r); self.stats['t_env'] += time.perf_counter()-t0

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        dev = self._dev
        if self.host or dev is None or dev[0] != r:
            return super().move_left(r, Dmax, alpha, cutoff)
        _, H, x = dev; self._dev = None; _p = ed._p
        p = self.plan[r]; lib = self.lib; md = self.model; t0 = time.perf_counter(); M = self.M[r]
        kv = self._sketch(p.DL, p.WL, p.C-p.DL, alpha, int(p.DL.sum()) < Dmax)
        eoff = ed._off(kv.astype(np.int64)*p.C); ooff = ed._off(kv.astype(np.int64)*p.WL)
        Om = self.rng.standard_normal(max(1, int(ooff[-1]))); E = np.zeros(max(1, int(eoff[-1])))
        if kv.any():
            lib.sl_apply(p.ref, _p(Om), _p(ooff), _p(kv), _p(M), _p(E), _p(eoff))
        self._acc('mv_sketch', t0); res = {}
        for i in np.nonzero((p.C > 0) & (p.DL+kv > 0))[0]:
            Di, Ci = int(p.DL[i]), int(p.C[i]); n = Di + int(kv[i]); B = None
            if kv[i]:
                B = E[eoff[i]:eoff[i+1]].reshape(kv[i], p.C[i])/math.sqrt(kv[i]) + (self.random/math.sqrt(p.C[i]))*self.rng.standard_normal((kv[i], p.C[i]))
            if not (n >= self.min_cols and Ci >= self.min_ratio*n):
                A = M[p.Moff[i]:p.Moff[i+1]].reshape(Di, Ci); res[i] = self._host_svd(A if B is None else np.concatenate([A, alpha*B], axis=0)); continue
            A = x[int(p.Moff[i]):int(p.Moff[i+1])].reshape(Di, Ci)
            if B is not None:
                A = cp.concatenate([A, cp.asarray(alpha*B)], axis=0)
            v = self._factor(cp.ascontiguousarray(A.T))                # A^T = (Q Uc) s Vh  ->  A = Vh^T s (Q Uc)^T
            res[i] = ('dev', v[1], v[2], v[3], v[4].T) if v[0] == 'dev' else ('host', v[3].T, v[2], v[1].T)   # host: (Us, s, Vh) of A
        keep = self._keep({i: (v[3] if v[0] == 'dev' else v[2]) for i, v in res.items()}, Dmax, cutoff)
        pp = self.plan[r-1]; Up = np.empty(pp.size); lib.m2u(pp.ref, _p(self.M[r-1]), _p(Up)); old = p.DL.copy(); new = np.zeros_like(old)
        for i, k in keep.items():
            new[i] = k
        self.bond[r].dims[:] = new; p2 = ed.Plan(md, r, self.bond[r], self.bond[r+1]); pp2 = ed.Plan(md, r-1, self.bond[r-1], self.bond[r])
        t = time.perf_counter(); M2d = cp.zeros(p2.size); Up2 = np.zeros(pp2.size); kept = 0.0
        for i, v in res.items():
            k = int(new[i])
            if not k:
                continue
            if v[0] == 'dev':                                         # rows of the new tensor: (Q Uc[:, :k])^T ; Us of A = v[4]
                _, Q, Uc, s, Us = v; M2d[int(p2.Moff[i]):int(p2.Moff[i+1])] = cp.ascontiguousarray((Q @ cp.asarray(np.ascontiguousarray(Uc[:, :k]))).T).ravel()
            else:
                _, Us, s, Vh = v; M2d[int(p2.Moff[i]):int(p2.Moff[i+1])] = cp.asarray(np.ascontiguousarray(Vh[:k]).ravel())
            if old[i] and pp.R[i]:
                Cm = Us[:old[i], :k]*s[:k]; kept += float(np.sum(Cm*Cm))
                Up2[pp2.Uoff[i]:pp2.Uoff[i+1]] = (Up[pp.Uoff[i]:pp.Uoff[i+1]].reshape(pp.R[i], old[i]) @ Cm).reshape(-1)
        M2 = cp.asnumpy(M2d); self._acc('mv_assemble', t); del res, M2d, H, x
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        Mp2 = np.zeros(pp2.size); lib.u2m(pp2.ref, _p(Up2), _p(Mp2), 0)
        self.plan[r] = p2; self.M[r] = M2; self.plan[r-1] = pp2; self.M[r-1] = Mp2/np.linalg.norm(Mp2)
        t0 = time.perf_counter(); self._grow_right(r); self.stats['t_env'] += time.perf_counter()-t0


class DMRGGPU1b(DMRGGPU1):
    """Version 1: as the first attempt, but only the heavy blocks go to the device (at least 48 columns and at least four
    times as many rows); the many small blocks keep the host SVD, which costs them 0.02 to 0.2 ms each."""
    version = 'dmrg-svd'
    min_cols = 48; min_ratio = 4


def run(model, D, nup=None, K=0, cls=DMRGGPU, sweeps=None, tol=3e-5, seed=0, log=print):
    """The schedule of edc.dmrg.layer.ground_state with the time, energy and profile of every sweep recorded."""
    nup = model.lat.N//2 if nup is None else nup; eng = cls(model, nup, K, seed=seed); alphas = list(ed.ALPHAS)
    alphas = alphas[:sweeps] if sweeps and sweeps <= len(alphas) else alphas + [0.0]*((sweeps or 0)-len(alphas))
    gpu = hasattr(eng, 'prof'); rows = []; t0 = time.perf_counter()
    sched = [(max(min(D, 64), D//4), 1e-2, tol, 1e-2), (max(min(D, 64), D//2), 1e-2, tol, 1e-2)] + [(D, al, tol if al > 0 else tol/30, 0.0) for al in alphas]
    for sw, (Dw, al, tl, noise) in enumerate(sched):
        ts = time.perf_counter(); p0 = eng.stats['products']; before = dict(eng.prof) if gpu else {}
        s0 = {k: eng.stats[k] for k in ('t_products', 't_svd', 't_env')}
        E = eng.sweep(Dw, al, tl, noise=noise); te = time.perf_counter()
        if sw < 2:
            eng.stats['energies'].pop()
        row = dict(sweep=sw+1, D=Dw, expansion=al, E=E, seconds=te-ts, elapsed=te-t0, products=eng.stats['products']-p0, largest_bond=max(eng.bond_sizes()),
                   solve=eng.stats['t_products']-s0['t_products'], svd=eng.stats['t_svd']-s0['t_svd'], env=eng.stats['t_env']-s0['t_env'])
        if gpu:
            row['gpu'] = {k: eng.prof[k]-before.get(k, 0.0) for k in eng.prof}; row['peak_pool_GiB'] = eng.peak/2**30
        rows.append(row)
        if log:
            extra = (' | device: ' + ', '.join(f'{k} {v:.2f}' for k, v in sorted(row['gpu'].items())) + f' | pool peak {row["peak_pool_GiB"]:.2f} GiB') if gpu else ''
            log(f'  sweep {sw+1:2d} D={Dw:5d} exp={al:.0e}: E = {E:.10f} | {row["seconds"]:7.2f} s (elapsed {row["elapsed"]:8.2f}) | products {row["products"]:5d} | '
                f'solve {row["solve"]:.2f}, svd {row["svd"]:.2f}, env {row["env"]:.2f}{extra}')
    return E, eng, rows


# ============================== dmrg_devenv (was src/edc/dmrg/gpu.py)
# ------------------------------------------------------------------ device growth of the environments
_SCALED = {}


def _scaled(model):
    """Stacks with their coefficients folded in (the host library's scale = 1 builds): {stack index: csr} for the
    left stacks and the right stacks."""
    if id(model) not in _SCALED:
        L, R = {}, {}
        for r in range(model.n):
            S = model.kinds[model.site_kind[r]].S
            for idx, stacks, out in ((model.site_ls[r], model.lstacks, L), (model.site_rs[r], model.rstacks, R)):
                if idx >= 0 and idx not in out:
                    st = stacks[idx]; out[idx] = _csr([(o, i, np.asarray(v)*f) for (o, i, v), f in zip(st.ops, st.scale)], S)
        _SCALED[id(model)] = (L, R)
    return _SCALED[id(model)]


class PlanDev:
    """The offset tables of one plan on the device and the slab kernels of edc.dmrg.gpu on them."""
    def __init__(self, p):
        g = lambda a, dt: cp.asarray(np.ascontiguousarray(a, dtype=dt))
        self.p = p; self.n = p.size; self.nL, self.nR, self.S = p.nL, p.nR, p.c.S; self.NTL, self.NTR = max(1, p.c.NTL), max(1, p.c.NTR)
        self.DL, self.DR, self.C = g(p.DL, np.int32), g(p.DR, np.int32), g(p.C, np.int32)
        self.cst, self.rst, self.ul, self.mr = (g(a, np.int32) for a in (p.cst, p.rst, p.ul, p.mr))
        self.cumc = g(np.cumsum(p.cw, axis=1) - p.cw, np.int32); self.cumr = g(np.cumsum(p.rh, axis=1) - p.rh, np.int32)
        self.Moff, self.Uoff = g(p.Moff, np.int64), g(p.Uoff, np.int64)
        self.srcL, self.wstL, self.srcR, self.wstR = (g(a, np.int32) for a in (p.srcL, p.wstL, p.srcR, p.wstR)); self.WRg = g(p.WR, np.int32)
        self.SLoff_h = ed._off(p.WL.astype(np.int64)*p.C); self.SRoff_h = ed._off(p.R.astype(np.int64)*p.WR)
        self.SLoff, self.SRoff = g(self.SLoff_h, np.int64), g(self.SRoff_h, np.int64)

    def m2u(self, M):
        U = cp.empty(self.n); i32, i64 = np.int32, np.int64
        _launch('m2u', self.n, (M, U, i64(self.n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.cumr, self.ul, self.Moff, self.C, self.cst))
        return U

    def u2m_add(self, oU, out):
        i32, i64 = np.int32, np.int64
        _launch('u2m_add', self.n, (oU, out, i64(self.n), i32(self.nL), i32(self.S), self.Moff, self.C, self.cumc, self.mr, self.Uoff, self.DR, self.rst))

    def sl(self, M, table):
        SL = cp.empty(max(1, int(self.SLoff_h[-1]))); ptr, ein, ev = table; i32, i64 = np.int32, np.int64
        _launch('sl_build', int(self.SLoff_h[-1]), (M, SL, i64(int(self.SLoff_h[-1])), i32(self.nL), i32(self.S), i32(self.NTL), self.SLoff, self.C, self.DL,
                                                         self.srcL, self.wstL, self.cst, self.cumc, self.Moff, ptr, ein, ev))
        return SL

    def sr(self, U, table):
        SR = cp.empty(max(1, int(self.SRoff_h[-1]))); ptr, ein, ev = table; i32, i64 = np.int32, np.int64
        _launch('sr_build', int(self.SRoff_h[-1]), (U, SR, i64(int(self.SRoff_h[-1])), i32(self.nR), i32(self.S), i32(self.NTR), self.SRoff, self.WRg, self.DR,
                                                         self.srcR, self.wstR, self.rst, self.cumr, self.Uoff, ptr, ein, ev))
        return SR

    def hr_add(self, U, oU, table):
        ptr, ein, ev = table; i32, i64 = np.int32, np.int64
        _launch('hr_add', self.n, (U, oU, i64(self.n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.rst, self.cumr, ptr, ein, ev))


def grow_left_dev(model, tables, r, p, Md, LH, GL):
    """Left environment of layer r + 1 from the left-orthonormal tensor of layer r (device, M layout) and the left
    environment of layer r (device).  Returns LH[r+1] (layout p.RHoff) and GL[r+1] (layout p.GLoffR)."""
    assert p.c.NTH == 0 and np.array_equal(p.WRp, p.WR), 'couplings two layers apart: not in the GPU back end'
    T = PlanDev(p); n = p.size; phi = cp.zeros(n); hasL = model.site_ls[r] >= 0 and r > 0; hasR = model.site_rs[r] >= 0 and r < model.n-1
    SL = T.sl(Md, tables.L[model.site_ls[r]]) if hasL else None
    for i in range(p.nL):
        Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
        if not (Di and Ci):
            continue
        a, b = int(p.Moff[i]), int(p.Moff[i+1]); Mi = Md[a:b].reshape(Di, Ci); out = phi[a:b].reshape(Di, Ci)
        if r > 0:
            cp.matmul(LH[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(Di, Di), Mi, out=out)
        if W and hasL:
            out += GL[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(Di, W) @ SL[int(T.SLoff_h[i]):int(T.SLoff_h[i+1])].reshape(W, Ci)
    U = T.m2u(Md); pU = T.m2u(phi); T.hr_add(U, pU, tables.H[model.site_kind[r]])
    LHn = cp.zeros(max(1, int(p.RHoff[-1]))); GLn = cp.zeros(max(1, int(p.GLoffR[-1])))
    SR = T.sr(U, _scaled(model)[1][model.site_rs[r]]) if hasR else None
    for j in range(p.nR):
        Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
        if not (Dj and Rj):
            continue
        a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); Uj = U[a:b].reshape(Rj, Dj); H = Uj.T @ pU[a:b].reshape(Rj, Dj)
        LHn[int(p.RHoff[j]):int(p.RHoff[j+1])] = (0.5*(H + H.T)).ravel()
        if W and hasR:
            GLn[int(p.GLoffR[j]):int(p.GLoffR[j+1])] = (Uj.T @ SR[int(T.SRoff_h[j]):int(T.SRoff_h[j+1])].reshape(Rj, W)).ravel()
    return LHn, GLn


def grow_right_dev(model, tables, r, p, Md, RH, GR):
    """Right environment of layer r from the right-orthonormal tensor of layer r (device, M layout) and the right
    environment of layer r + 1 (device).  Returns RH[r] (layout p.LHoff) and GR[r] (layout p.GRoffL)."""
    assert p.c.NTH == 0 and np.array_equal(p.WLq, p.WL), 'couplings two layers apart: not in the GPU back end'
    T = PlanDev(p); n = p.size; U = T.m2u(Md); oU = cp.zeros(n); hasL = model.site_ls[r] >= 0 and r > 0; hasR = model.site_rs[r] >= 0 and r < model.n-1
    SR = T.sr(U, tables.R[model.site_rs[r]]) if hasR else None
    for j in range(p.nR):
        Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
        if not (Dj and Rj):
            continue
        a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); Uj = U[a:b].reshape(Rj, Dj); out = oU[a:b].reshape(Rj, Dj)
        if r < model.n-1:
            cp.matmul(Uj, RH[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(Dj, Dj), out=out)
        if W and hasR:
            out += SR[int(T.SRoff_h[j]):int(T.SRoff_h[j+1])].reshape(Rj, W) @ GR[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, Dj)
    T.hr_add(U, oU, tables.H[model.site_kind[r]]); phi = cp.zeros(n); T.u2m_add(oU, phi)
    RHn = cp.zeros(max(1, int(p.LHoff[-1]))); GRn = cp.zeros(max(1, int(p.GRoffL[-1])))
    SLs = T.sl(Md, _scaled(model)[0][model.site_ls[r]]) if hasL else None
    for i in range(p.nL):
        Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
        if not (Di and Ci):
            continue
        a, b = int(p.Moff[i]), int(p.Moff[i+1]); Mi = Md[a:b].reshape(Di, Ci); H = phi[a:b].reshape(Di, Ci) @ Mi.T
        RHn[int(p.LHoff[i]):int(p.LHoff[i+1])] = (0.5*(H + H.T)).ravel()
        if W and hasL:
            GRn[int(p.GRoffL[i]):int(p.GRoffL[i+1])] = (SLs[int(T.SLoff_h[i]):int(T.SLoff_h[i+1])].reshape(W, Ci) @ Mi.T).ravel()
    return RHn, GRn


class DMRGGPU2(DMRGGPU1b):
    version = 'dmrg-env'

    def __init__(self, *a, **k):
        super().__init__(*a, **k)                                      # the start (bond dimension 2) is grown on the host
        assert all(f < 0 for f in self.model.far_kind), 'couplings two layers apart: not in the GPU back end'
        for lst in (self.LH, self.GL, self.RH, self.GR, self.Q, self.P):
            for r in range(len(lst)):
                if lst[r] is not None:                                  # environments not grown yet stay None
                    lst[r] = cp.asarray(lst[r])
        self._env_dev = True

    def _grow_left(self, r):
        if not getattr(self, '_env_dev', False):
            return super()._grow_left(r)
        t = time.perf_counter(); Md = cp.asarray(self.M[r]); t = self._acc('env_upload', t)
        LHn, GLn = grow_left_dev(self.model, self.tables, r, self.plan[r], Md, self.LH[r], self.GL[r])
        self.LH[r+1] = LHn; self.GL[r+1] = GLn; self.Q[r+1] = GLn; self._acc('env_device', t)

    def _grow_right(self, r):
        if not getattr(self, '_env_dev', False):
            return super()._grow_right(r)
        t = time.perf_counter(); Md = cp.asarray(self.M[r]); t = self._acc('env_upload', t)
        RHn, GRn = grow_right_dev(self.model, self.tables, r, self.plan[r], Md, self.RH[r+1], self.GR[r+1])
        self.RH[r] = RHn; self.GR[r] = GRn; self.P[r] = GRn; self._acc('env_device', t)


# ============================== dmrg_devmove (was src/edc/dmrg/gpu.py)
def _pdev(p):
    """The device offset tables of a plan, made once per plan."""
    T = getattr(p, '_pdev', None)
    if T is None:
        T = p._pdev = PlanDev(p)
    return T


class DMRGGPU3(DMRGGPU2):
    version = 'dmrg-move'; factor = 'host'
    product_cls = Product

    def __init__(self, model, nup, K=0, D0=2, seed=0):
        super().__init__(model, nup, K, D0, seed); cp.random.seed(seed)
        self.M = [cp.asarray(m) if m is not None else None for m in self.M]

    # ---- layer solve: as version 0 (edc.dmrg.gpu.DMRGGPU.solve), but the start comes from and the result stays on the device
    def solve(self, r, tol=1e-6, maxit=40):
        assert not self.host
        t00 = time.perf_counter(); H = self.product_cls(self, r, self.prof); n = H.n; t0 = time.perf_counter()
        v = self.M[r]/cp.linalg.norm(self.M[r])
        if self.noise > 0:
            xi = cp.random.standard_normal(n); v = v + (self.noise/float(cp.linalg.norm(xi)))*xi; v /= cp.linalg.norm(v)
        m = min(maxit, n); V = cp.empty((m, n)); V[0] = v; al = []; be = []; E = None; y = np.array([1.0]); k = 1
        t0 = H._t('lanczos', t0)
        for it in range(m):
            w = H.apply(V[it]); self.stats['products'] += 1; t0 = time.perf_counter()
            a = float(V[it] @ w); al.append(a); w -= a*V[it]
            if be:
                w -= be[-1]*V[it-1]
            w -= V[:k].T @ (V[:k] @ w); b = float(cp.linalg.norm(w))
            ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
            stop = b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or k == n or k == m
            if not stop:
                be.append(b); V[k] = w/b; k += 1
            t0 = H._t('lanczos', t0)
            if stop:
                break
        x = cp.asarray(y[:k]) @ V[:k]; x /= cp.linalg.norm(x); self.M[r] = x; H._t('lanczos', t0)
        self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes()); self._dev = (r, H, x)
        del V, v
        self.stats['solves'] += 1; self.stats['t_products'] += time.perf_counter()-t00
        return E

    # ---- factorisation of the blocks of one move: every block A (m x n, device) as A = U s V^T
    #      results: ('host', s, Us, Vh) | ('devh', s, Q, Uc, Vh) with U = Q Uc | ('devd', s, Q1, T2, Uc, C) with U = Q1 T2 Uc, s V^T = Uc^T C
    def _heavy(self, A):
        return A.shape[1] >= self.min_cols and A.shape[0] >= self.min_ratio*A.shape[1]

    def _host_svds(self, blocks):
        if not blocks:
            return {}
        t = time.perf_counter(); keys = list(blocks); flat = cp.asnumpy(cp.concatenate([blocks[q].ravel() for q in keys])); out = {}; o = 0
        for q in keys:
            m, n = blocks[q].shape; Us, s, Vh = ed.svd(flat[o:o+m*n].reshape(m, n), full_matrices=False); o += m*n; out[q] = ('host', s, Us, Vh)
        self.blocks_host += len(keys); self._acc('mv_host_svd', t)
        return out

    def _factor_host(self, blocks):                                   # version 1's route, block by block
        out = {}
        for q, A in blocks.items():
            t = time.perf_counter(); f = tall_qr(A, cp, cp.asnumpy, cp.asarray)
            if f is None:
                self._acc('mv_fallback', t); out.update(self._host_svds({q: A})); continue
            t = self._acc('mv_gram_cholesky', t); Uc, s, Vh = ed.svd(f[1], full_matrices=True); self.blocks_dev += 1; self._acc('mv_small_svd', t)
            out[q] = ('devh', s, f[0], Uc, Vh)
        return out

    def _factor_device(self, blocks):
        if not blocks:
            return {}
        t = time.perf_counter(); pend = {}
        for q, A in blocks.items():
            n = A.shape[1]; I = cp.eye(n)
            G = A.T @ A; d = cp.sqrt(cp.diag(G)); L1 = cp.linalg.cholesky(G/cp.outer(d, d))
            T1 = solve_triangular(L1, cp.diag(1.0/d), lower=True).T                     # D^-1 L1^-T
            Q1 = A @ T1; G2 = Q1.T @ Q1; L2 = cp.linalg.cholesky(G2); T2 = solve_triangular(L2, I, lower=True).T   # L2^-T
            C = (L2.T @ L1.T)*d[None, :]                                               # A = Q1 T2 C
            w, Uc = cp.linalg.eigh(C @ C.T)
            ok = cp.isfinite(C).all() & cp.isfinite(w).all() & (cp.abs(G2 - I).max() < 0.05) & (d > 0).all()
            pend[q] = (Q1, T2, Uc[:, ::-1], cp.sqrt(cp.maximum(w[::-1], 0.0)), C, ok)
        t = self._acc('mv_factor_dev', t)
        flags = cp.asnumpy(cp.stack([v[5] for v in pend.values()])); sv = cp.asnumpy(cp.concatenate([v[3] for v in pend.values()]))
        self._acc('mv_factor_dev', t); out = {}; bad = {}; o = 0
        for (q, v), f in zip(pend.items(), flags):
            n = v[3].size; s = sv[o:o+n]; o += n
            if f:
                out[q] = ('devd', s, v[0], v[1], v[2], v[4]); self.blocks_dev += 1
            else:
                bad[q] = blocks[q]
        out.update(self._host_svds(bad))
        return out

    def _factor_all(self, blocks):
        heavy = {q: A for q, A in blocks.items() if self._heavy(A)}; small = {q: A for q, A in blocks.items() if q not in heavy}
        res = self._host_svds(small)
        res.update(self._factor_host(heavy) if self.factor == 'host' else self._factor_device(heavy))
        return res

    def _assemble(self, res, new, carry):
        """For every label q with new[q] > 0: U_k (device, m x k) and, where carry[q] > 0, Cm = s_k V^T[:k, :carry[q]]
        (device, k x carry[q]); and the kept weight sum |Cm|^2.  The small host pieces travel in one upload."""
        parts = []
        for q, v in res.items():
            k, c = int(new[q]), int(carry[q])
            if not k or v[0] == 'devd':
                continue
            parts.append((q, 'U', v[2][:, :k] if v[0] == 'host' else v[3][:, :k]))
            if c:
                parts.append((q, 'C', v[1][:k, None]*v[-1][:k, :c]))
        kept = sum(float(np.sum(a*a)) for _, w, a in parts if w == 'C'); up = {}
        if parts:
            flat = cp.asarray(np.concatenate([np.ascontiguousarray(a).ravel() for _, _, a in parts])); o = 0
            for q, w, a in parts:
                up[(q, w)] = flat[o:o+a.size].reshape(a.shape); o += a.size
        out = {}; kd = []
        for q, v in res.items():
            k, c = int(new[q]), int(carry[q])
            if not k:
                continue
            if v[0] == 'host':
                out[q] = (up[(q, 'U')], up.get((q, 'C')))
            elif v[0] == 'devh':
                out[q] = (v[2] @ up[(q, 'U')], up.get((q, 'C')))
            else:
                _, s, Q1, T2, Uc, C = v; Y = Uc[:, :k]; Cm = (Y.T @ C[:, :c]) if c else None
                if Cm is not None:
                    kd.append(cp.sum(Cm*Cm))
                out[q] = (Q1 @ (T2 @ Y), Cm)
        if kd:
            kept += float(cp.sum(cp.stack(kd)))
        return out, kept

    # ---- moves
    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        rr, H, x = self._dev; self._dev = None; assert rr == r and not self.host
        p = self.plan[r]; md = self.model; t0 = time.perf_counter(); i32, i64 = np.int32, np.int64
        kv = self._sketch(p.DR, p.WR, p.R-p.DR, alpha, int(p.DR.sum()) < Dmax); Ud = H.to_u(x); sk = bool(kv.any()) and H.hasR
        if sk:
            ptr, ein, ev = H.tR
            _launch('sr_build', H.SR.size, (Ud, H.SR, i64(H.SR.size), i32(H.nR), i32(H.S), i32(H.NTR), H.SRoff, H.WRg, H.DR,
                                               H.srcR, H.wstR, H.rst, H.cumr, H.Uoff, ptr, ein, ev))
        blocks = {}
        for j in np.nonzero((p.R > 0) & (p.DR+kv > 0))[0]:
            Rj, Dj, w, W = int(p.R[j]), int(p.DR[j]), int(kv[j]), int(p.WR[j]); A = Ud[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(Rj, Dj)
            if w:
                B = cp.random.standard_normal((Rj, w))*(self.random/math.sqrt(Rj))
                if sk and W:
                    B += (H.SR[int(H.SRoff_h[j]):int(H.SRoff_h[j+1])].reshape(Rj, W) @ cp.random.standard_normal((W, w)))*(1.0/math.sqrt(w))
                A = cp.concatenate([A, alpha*B], axis=1)
            blocks[j] = A
        self._acc('mv_sketch', t0); res = self._factor_all(blocks)
        keep = self._keep({j: v[1] for j, v in res.items()}, Dmax, cutoff)
        pn = self.plan[r+1]; Mn = self.M[r+1]; old = p.DR.copy(); new = np.zeros_like(old)
        for j, k in keep.items():
            new[j] = k
        t = time.perf_counter(); self.bond[r+1].dims[:] = new; p2 = ed.Plan(md, r, self.bond[r], self.bond[r+1]); pn2 = ed.Plan(md, r+1, self.bond[r+1], self.bond[r+2])
        t = self._acc('mv_plans', t); out, kept = self._assemble(res, new, np.where(pn.C > 0, old, 0))
        U2 = cp.zeros(p2.size); Mn2 = cp.zeros(pn2.size)
        for j, (Uk, Cm) in out.items():
            U2[int(p2.Uoff[j]):int(p2.Uoff[j+1])] = Uk.ravel()
            if Cm is not None:
                Mn2[int(pn2.Moff[j]):int(pn2.Moff[j+1])] = (Cm @ Mn[int(pn.Moff[j]):int(pn.Moff[j+1])].reshape(int(old[j]), int(pn.C[j]))).ravel()
        M2 = cp.zeros(p2.size); _pdev(p2).u2m_add(U2, M2); Mn2 /= cp.linalg.norm(Mn2)
        self._acc('mv_assemble', t); del res, out, blocks, H, x, Ud, U2
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        self.plan[r] = p2; self.M[r] = M2; self.plan[r+1] = pn2; self.M[r+1] = Mn2
        t0 = time.perf_counter(); self._grow_left(r); self.stats['t_env'] += time.perf_counter()-t0

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        rr, H, x = self._dev; self._dev = None; assert rr == r and not self.host
        p = self.plan[r]; md = self.model; t0 = time.perf_counter(); i32, i64 = np.int32, np.int64
        kv = self._sketch(p.DL, p.WL, p.C-p.DL, alpha, int(p.DL.sum()) < Dmax); sk = bool(kv.any()) and H.hasL
        if sk:
            ptr, ein, ev = H.tL
            _launch('sl_build', H.SL.size, (x, H.SL, i64(H.SL.size), i32(H.nL), i32(H.S), i32(H.NTL), H.SLoff, H.C, H.DL,
                                               H.srcL, H.wstL, H.cst, H.cumc, H.Moff, ptr, ein, ev))
        blocks = {}
        for i in np.nonzero((p.C > 0) & (p.DL+kv > 0))[0]:
            Ci, Di, w, W = int(p.C[i]), int(p.DL[i]), int(kv[i]), int(p.WL[i]); A = x[int(p.Moff[i]):int(p.Moff[i+1])].reshape(Di, Ci)
            if w:
                B = cp.random.standard_normal((w, Ci))*(self.random/math.sqrt(Ci))
                if sk and W:
                    B += (cp.random.standard_normal((w, W)) @ H.SL[int(H.SLoff_h[i]):int(H.SLoff_h[i+1])].reshape(W, Ci))*(1.0/math.sqrt(w))
                A = cp.concatenate([A, alpha*B], axis=0)
            blocks[i] = cp.ascontiguousarray(A.T)                         # A^T = U s V^T  ->  new rows U_k^T, carried part V s
        self._acc('mv_sketch', t0); res = self._factor_all(blocks)
        keep = self._keep({i: v[1] for i, v in res.items()}, Dmax, cutoff)
        pp = self.plan[r-1]; old = p.DL.copy(); new = np.zeros_like(old)
        for i, k in keep.items():
            new[i] = k
        t = time.perf_counter(); self.bond[r].dims[:] = new; p2 = ed.Plan(md, r, self.bond[r], self.bond[r+1]); pp2 = ed.Plan(md, r-1, self.bond[r-1], self.bond[r])
        t = self._acc('mv_plans', t); Up = _pdev(pp).m2u(self.M[r-1]); out, kept = self._assemble(res, new, np.where(pp.R > 0, old, 0))
        M2 = cp.zeros(p2.size); Up2 = cp.zeros(pp2.size)
        for i, (Uk, Cm) in out.items():
            M2[int(p2.Moff[i]):int(p2.Moff[i+1])] = cp.ascontiguousarray(Uk.T).ravel()
            if Cm is not None:
                Up2[int(pp2.Uoff[i]):int(pp2.Uoff[i+1])] = (Up[int(pp.Uoff[i]):int(pp.Uoff[i+1])].reshape(int(pp.R[i]), int(old[i])) @ Cm.T).ravel()
        Mp2 = cp.zeros(pp2.size); _pdev(pp2).u2m_add(Up2, Mp2); Mp2 /= cp.linalg.norm(Mp2)
        self._acc('mv_assemble', t); del res, out, blocks, H, x, Up, Up2
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        self.plan[r] = p2; self.M[r] = M2; self.plan[r-1] = pp2; self.M[r-1] = Mp2
        t0 = time.perf_counter(); self._grow_right(r); self.stats['t_env'] += time.perf_counter()-t0


# ============================== dmrg_solvelog (was src/edc/dmrg/gpu.py)
class DMRGGPU3r(DMRGGPU3):
    version = 'dmrg-solve-log'

    def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
        if not hasattr(self, 'reslog'):
            self.reslog = []; self.sweep_no = 0
        self.sweep_no += 1; self.sweep_D = Dmax
        return super().sweep(Dmax, alpha, tol, noise)

    def solve(self, r, tol=1e-6, maxit=40):
        assert not self.host
        t00 = time.perf_counter(); H = self.product_cls(self, r, self.prof); n = H.n; t0 = time.perf_counter()
        v = self.M[r]/cp.linalg.norm(self.M[r])
        if self.noise > 0:
            xi = cp.random.standard_normal(n); v = v + (self.noise/float(cp.linalg.norm(xi)))*xi; v /= cp.linalg.norm(v)
        m = min(maxit, n); V = cp.empty((m, n)); V[0] = v; al = []; be = []; E = None; y = np.array([1.0]); k = 1
        t0 = H._t('lanczos', t0)
        for it in range(m):
            w = H.apply(V[it]); self.stats['products'] += 1; t0 = time.perf_counter()
            a = float(V[it] @ w); al.append(a); w -= a*V[it]
            if be:
                w -= be[-1]*V[it-1]
            w -= V[:k].T @ (V[:k] @ w); b = float(cp.linalg.norm(w))
            ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
            stop = b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or k == n or k == m
            if not stop:
                be.append(b); V[k] = w/b; k += 1
            t0 = H._t('lanczos', t0)
            if stop:
                break
        res = b*abs(y[-1]); ta = tol*max(1.0, abs(E))                  # the record: nothing below depends on it
        if hasattr(self, 'reslog'):
            self.reslog.append(dict(sweep=self.sweep_no, D=int(self.sweep_D), layer=r, n=int(n), k=k, residual=res, tolerance=ta, capped=bool(k == m and res >= ta and m < n)))
        x = cp.asarray(y[:k]) @ V[:k]; x /= cp.linalg.norm(x); self.M[r] = x; H._t('lanczos', t0)
        self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes()); self._dev = (r, H, x)
        del V, v
        self.stats['solves'] += 1; self.stats['t_products'] += time.perf_counter()-t00
        return E


def cap_table(eng, maxit=40):
    rows = []
    for s in sorted({e['sweep'] for e in eng.reslog}):
        es = [e for e in eng.reslog if e['sweep'] == s]; full = [e for e in es if e['k'] >= min(maxit, e['n'])]; cap = [e for e in es if e['capped']]
        nmax = max(e['n'] for e in es); big = [e for e in es if e['n'] >= 0.8*nmax]
        rows.append(dict(sweep=s, D=es[0]['D'], tolerance=es[0]['tolerance'], solves=len(es), used_all=len(full), above_tolerance=len(cap),
                         largest_ratio=max((e['residual']/e['tolerance'] for e in cap), default=0.0), largest_residual=max((e['residual'] for e in cap), default=0.0),
                         largest_tensors=len(big), largest_tensors_above_tolerance=sum(e['capped'] for e in big), last_solve_ratio=es[-1]['residual']/es[-1]['tolerance']))
    return rows


# ============================== dmrg_grouped (was src/edc/dmrg/gpu.py)
_LIB = None


def _cublas():
    """The libcublas cupy uses, with cublasDgemmGroupedBatched, or None."""
    global _LIB
    if _LIB is None:
        if not hasattr(cp.cuda, 'device'):                              # CPU stand-in (bench/dmrg/gpu/fakecupy): no cuBLAS
            _LIB = False
            return None
        cp.cuda.device.get_cublas_handle()                              # cupy loads its libcublas first
        names = ['libcublas.so.12', 'libcublas.so.13', 'libcublas.so']
        try:
            names = [l.split()[-1] for l in open('/proc/self/maps') if 'libcublas.so' in l and 'Lt' not in l][:1] + names
        except OSError:
            pass
        _LIB = False
        for n in names:
            try:
                L = ctypes.CDLL(n); f = L.cublasDgemmGroupedBatched
            except (OSError, AttributeError):
                continue
            P = ctypes.c_void_p
            f.argtypes = [P, P, P, P, P, P, P, P, P, P, P, P, P, P, ctypes.c_int, P]; f.restype = ctypes.c_int
            _LIB = L; break
    return _LIB or None


class Grouped:
    """One grouped call: C_p (+)= op(A_p) op(B_p) for every problem p (row-major cupy views, C-contiguous); op is the
    transpose when ta (tb) is set.  Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T, so cuBLAS gets the
    transposition flags swapped (tb, ta), A' = B with ld B.shape[1], B' = A with ld A.shape[1]."""
    def __init__(self, probs, beta, ta=False, tb=False):
        inner = (lambda A: A.shape[0]) if ta else (lambda A: A.shape[1])
        probs = [(A, B, C) for A, B, C in probs if A is not None and B is not None and C.size and inner(A)]
        self.n = n = len(probs)
        if not n:
            return
        for A, B, C in probs:
            oa = A.T if ta else A; ob = B.T if tb else B
            assert A.flags.c_contiguous and B.flags.c_contiguous and C.flags.c_contiguous and oa.shape[1] == ob.shape[0] and C.shape == (oa.shape[0], ob.shape[1])
        I = ctypes.c_int * n; Dd = ctypes.c_double * n
        self.ta = I(*([int(bool(tb))]*n)); self.tb = I(*([int(bool(ta))]*n))  # CUBLAS_OP_N = 0, CUBLAS_OP_T = 1
        self.m = I(*[C.shape[1] for A, B, C in probs]); self.nn = I(*[C.shape[0] for A, B, C in probs]); self.k = I(*[inner(A) for A, B, C in probs])
        self.lda = I(*[B.shape[1] for A, B, C in probs]); self.ldb = I(*[A.shape[1] for A, B, C in probs]); self.ldc = I(*[C.shape[1] for A, B, C in probs])
        self.alpha = Dd(*([1.0]*n)); self.beta = Dd(*([float(beta)]*n)); self.gs = I(*([1]*n))
        self.Ap = cp.asarray(np.array([B.data.ptr for A, B, C in probs], dtype=np.uint64))
        self.Bp = cp.asarray(np.array([A.data.ptr for A, B, C in probs], dtype=np.uint64))
        self.Cp = cp.asarray(np.array([C.data.ptr for A, B, C in probs], dtype=np.uint64))
        self.keep = probs                                                   # the views must outlive the pointers
        self.flops = 2.0*sum(C.shape[0]*C.shape[1]*inner(A) for A, B, C in probs)

    def __call__(self):
        if not self.n:
            return
        r = ctypes.addressof
        st = _LIB.cublasDgemmGroupedBatched(ctypes.c_void_p(cp.cuda.device.get_cublas_handle()), r(self.ta), r(self.tb), r(self.m), r(self.nn), r(self.k), r(self.alpha),
                                            ctypes.c_void_p(self.Ap.data.ptr), r(self.lda), ctypes.c_void_p(self.Bp.data.ptr), r(self.ldb), r(self.beta),
                                            ctypes.c_void_p(self.Cp.data.ptr), r(self.ldc), self.n, r(self.gs))
        if st != 0:
            raise RuntimeError(f'cublasDgemmGroupedBatched returned {st}')


class ProductG(Product):
    """Product with the label loops of apply() replaced by grouped calls."""
    def __init__(self, eng, r, prof):
        super().__init__(eng, r, prof); self.grouped = _cublas() is not None
        if self.grouped:
            self.gL1 = Grouped([(LH, M, O) for LH, M, O, GL, SL in self.left if LH is not None], 0.0)
            self.gL2 = Grouped([(GL, SL, O) for LH, M, O, GL, SL in self.left if GL is not None], 1.0)
            self.gR1 = Grouped([(U, RH, oU) for U, RH, oU, SR, GR in self.right if RH is not None], 0.0)
            self.gR2 = Grouped([(SR, GR, oU) for U, RH, oU, SR, GR in self.right if SR is not None], 1.0)

    def apply(self, v):
        if not self.grouped:
            return super().apply(v)
        i32, i64 = np.int32, np.int64; n = self.n; t = time.perf_counter(); self.Mb[...] = v; self.Ob.fill(0.0); self.oU.fill(0.0); t = self._t('copy', t)
        if self.hasL:
            ptr, ein, ev = self.tL
            _launch('sl_build', self.SL.size, (self.Mb, self.SL, i64(self.SL.size), i32(self.nL), i32(self.S), i32(self.NTL), self.SLoff, self.C, self.DL,
                                                  self.srcL, self.wstL, self.cst, self.cumc, self.Moff, ptr, ein, ev))
        t = self._t('slab', t)
        self.gL1(); self.gL2()
        t = self._t('gemm', t)
        _launch('m2u', n, (self.Mb, self.U, i64(n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.cumr, self.ul, self.Moff, self.C, self.cst))
        t = self._t('layout', t)
        if self.hasR:
            ptr, ein, ev = self.tR
            _launch('sr_build', self.SR.size, (self.U, self.SR, i64(self.SR.size), i32(self.nR), i32(self.S), i32(self.NTR), self.SRoff, self.WRg, self.DR,
                                                  self.srcR, self.wstR, self.rst, self.cumr, self.Uoff, ptr, ein, ev))
        t = self._t('slab', t)
        self.gR1(); self.gR2()
        t = self._t('gemm', t)
        ptr, ein, ev = self.tH
        _launch('hr_add', n, (self.U, self.oU, i64(n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.rst, self.cumr, ptr, ein, ev))
        t = self._t('slab', t)
        _launch('u2m_add', n, (self.oU, self.Ob, i64(n), i32(self.nL), i32(self.S), self.Moff, self.C, self.cumc, self.mr, self.Uoff, self.DR, self.rst))
        t = self._t('layout', t)
        out = self.Ob.copy(); self._t('copy', t)
        return out


class DMRGGPU3g(DMRGGPU3):
    """v3 (factor = 'host') with ProductG in the layer solves; the moves use the same Product object as in v3."""
    version = 'dmrg-grouped'; product_cls = ProductG


# ============================== dmrg_groupedlog (was src/edc/dmrg/gpu.py)
class DMRGGPU3gr(DMRGGPU3r):
    version = 'dmrg-grouped-log'; product_cls = ProductG; free_pool = True; krylov = 40; krylov_fallback = (24, 16)

    def _free(self):
        if self.free_pool:
            cp.get_default_memory_pool().free_all_blocks()

    def solve(self, r, tol=1e-6, maxit=None):
        first = maxit or self.krylov; caps = [first] + [k for k in self.krylov_fallback if k < first]
        for i, cap in enumerate(caps):                                      # the layer product is self.product_cls
            self._free()
            try:
                return super().solve(r, tol, cap)
            except cp.cuda.memory.OutOfMemoryError:
                if i == len(caps)-1:
                    raise
                if not hasattr(self, 'oom'):
                    self.oom = []
                self.oom.append(dict(sweep=getattr(self, 'sweep_no', 0), layer=int(r), reserve=int(cap)))

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        self._free(); return super().move_right(r, Dmax, alpha, cutoff)

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        self._free(); return super().move_left(r, Dmax, alpha, cutoff)

    def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
        if not hasattr(self, 'sweep_log'):
            self.sweep_log = []
        t0 = time.perf_counter(); self.peak = 0; E = super().sweep(Dmax, alpha, tol, noise)
        self.sweep_log.append(dict(D=int(Dmax), alpha=float(alpha), tol=float(tol), E=float(E), discarded=float(self.stats['truncation']),
                                   largest_bond=int(max(b.dims.sum() for b in self.bond)), seconds=time.perf_counter()-t0, pool_gib=self.peak/2**30,
                                   oom_retries=len(getattr(self, 'oom', []))))
        self._free()
        return E


# ============================== dmrg_sharedslab (was src/edc/dmrg/gpu.py)
class ProductG1slab(ProductG):
    def _slabs(self, nl, nr):
        buf = cp.empty(max(nl, nr))
        return buf[:nl], buf[:nr]


class DMRGGPU3g1slab(DMRGGPU3gr):
    version = 'dmrg-shared-slab'; product_cls = ProductG1slab

    def __init__(self, *args, trlan=None, trlan_fp32=True, trlan_max_mv=None, **kwargs):
        self.trlan = tuple(trlan) if trlan is not None else None
        self.trlan_fp32 = bool(trlan_fp32)
        self.trlan_max_mv = int(trlan_max_mv) if trlan_max_mv is not None else None
        super().__init__(*args, **kwargs)

    def solve(self, r, tol=1e-6, maxit=None):
        if self.trlan is None:
            return super().solve(r, tol=tol, maxit=maxit)
        assert not self.host
        n = int(self.M[r].size)                 # = the product's n
        max_mv = min(int(maxit or self.trlan_max_mv or self.krylov), n)
        m_max = min(int(self.trlan[0]), n)
        if n <= 64 or max_mv <= m_max:          # no restart needed: the default solve (before any random draw)
            return super().solve(r, tol=tol, maxit=max_mv)
        self._free()
        t00 = time.perf_counter()
        H = self.product_cls(self, r, self.prof)
        assert H.n == n
        v = self.M[r] / cp.linalg.norm(self.M[r])
        if self.noise > 0:
            xi = cp.random.standard_normal(n)
            v = v + (self.noise / float(cp.linalg.norm(xi))) * xi
            v /= cp.linalg.norm(v)

        k_keep = min(int(self.trlan[1]), max(1, m_max - 2))
        v_dtype = cp.float32 if self.trlan_fp32 else cp.float64

        V = cp.empty((m_max, n), dtype=v_dtype)
        tmp = cp.empty(n, dtype=cp.float64)
        acc = cp.empty(n, dtype=cp.float64)
        h_gpu = cp.empty(m_max, dtype=cp.float64)

        cp.copyto(V[0], v)
        T = np.zeros((m_max, m_max), dtype=np.float64)
        k_start = 0
        total_mv = 0
        E = 0.0
        y = np.array([1.0])
        b = 0.0
        m_used = 1
        ta = tol
        stop = False

        while total_mv < max_mv and not stop:
            for m in range(k_start, m_max):
                cp.copyto(acc, V[m])
                t0 = time.perf_counter()
                w = H.apply(acc)
                self.stats['products'] += 1
                total_mv += 1
                t0 = H._t('lanczos', t0)

                h_gpu[:m + 1].fill(0.0)
                for _ in range(2):
                    for j in range(m + 1):
                        cp.copyto(tmp, V[j])
                        c = cp.dot(tmp, w)
                        h_gpu[j] += c
                        w -= c * tmp
                h_cpu = cp.asnumpy(h_gpu[:m + 1])
                T[m, m] = float(h_cpu[m])

                b = float(cp.linalg.norm(w))
                m_used = m + 1
                ev, Sv = np.linalg.eigh(T[:m_used, :m_used])
                E = float(ev[0])
                y = Sv[:, 0]
                ta = tol * max(1.0, abs(E))
                stop = (b * abs(y[-1]) < ta) or (b < 1e-13) or (total_mv == n) or (total_mv == max_mv)
                t0 = H._t('lanczos', t0)
                if stop or m == m_max - 1:
                    break

                T[m, m + 1] = T[m + 1, m] = b
                w /= b
                cp.copyto(V[m + 1], w)

            if stop or total_mv >= max_mv:
                break

            Q_new = cp.empty((k_keep, n), dtype=v_dtype)
            for i in range(k_keep):
                acc.fill(0.0)
                for j in range(m_used):
                    cp.copyto(tmp, V[j])
                    acc += float(Sv[j, i]) * tmp
                cp.copyto(Q_new[i], acc)
            V[:k_keep] = Q_new
            del Q_new

            w /= b
            cp.copyto(V[k_keep], w)
            T.fill(0.0)
            for i in range(k_keep):
                T[i, i] = float(ev[i])
                rc = float(b * Sv[-1, i])
                T[i, k_keep] = rc
                T[k_keep, i] = rc
            k_start = k_keep

        res = float(b * abs(y[-1]))
        if hasattr(self, 'reslog'):
            self.reslog.append(dict(
                sweep=self.sweep_no, D=int(self.sweep_D), layer=r, n=int(n),
                k=total_mv, residual=res, tolerance=ta,
                capped=bool(total_mv == max_mv and res >= ta and total_mv < n),
            ))

        x = cp.zeros(n, dtype=cp.float64)
        for j in range(m_used):
            cp.copyto(tmp, V[j])
            x += float(y[j]) * tmp
        x /= cp.linalg.norm(x)
        self.M[r] = x
        H._t('lanczos', time.perf_counter())
        self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes())
        self._dev = (r, H, x)
        del V, v, tmp, acc, h_gpu
        self.stats['solves'] += 1
        self.stats['t_products'] += time.perf_counter() - t00
        return E
