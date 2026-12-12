"""GPU engine of edc.qcdmrg (one GPU, FP64): the two-site matvec, its diagonal, the growth of the environments and White's
correction run on the device; the MPO, bond labels, Heff2 tables, truncation (host SVD / dsyevd) and measurements are those
of the CPU reference engine edc.qcdmrg.engine, which this class extends.

    eng = QCDMRGGPU(model, n_up, n_down, q, order=None, penalty=0.0, buckets=None, ws_gib=8.0)   # QCDMRG's API
    eng.init_random(M=8) / eng.init_determinants(dets); E = eng.run([(64, 2, 1e-4), (256, 8)])

Device layouts (the environments hold exactly the blocks of the CPU EnvLayout, in another order):
  L, cut c      ket stack: for every ket label l the blocks L_a(l', l) of all channels a, sorted by (bra l', a), one below
                the other, a (sum d_l') x d_l row-major matrix Lstack_l; every block stays contiguous.
  R, cut c      bra stack of transposes: for every bra label r' the blocks R_b(r', r)^T (d_r x d_r'), sorted by (ket r,
                b), one below the other, a (sum d_r) x d_r' matrix Rstack_r'.
  theta         row layout (the Davidson vector): for every left label l the 16 blocks (l, s1 s2) side by side, a
                d_l x C_l matrix Theta_l.
  Ycol          for every right label r' the blocks (l', s1' s2') with that right label, sorted by l', one below the
                other: (sum d_l') x d_r'.
Matvec, for every bucket g of left labels (a contiguous range of labels; the rows of Lstack_l and of Ycol_r' that belong
to it are contiguous since both are sorted by the left label; buckets bound the work space, G = 1 when it fits):
  stage 1   X_l = Lstack_l[rows of g] Theta_l                                       grouped GEMM over l
  stage 2   XU_r'[(l', s1' s2', i), (b, r, j)] = sum_terms c X_l[(l', a), (l, s1 s2)] kernel w2_rows (the Heff2
                                                                                    terms; one thread block per row of XU)
  stage 3   Ycol_r'[rows of g] = XU_r' Rstack_r'                                    grouped GEMM over r'
and Ycol is copied into the row layout.  grow_left: T_l = Lstack_l A_l (GEMM), U = sum_terms w T (kernel), L'_{r'} =
Acol_{r'}^T U_{r'} (GEMM, transA) and a block copy into the ket stack; grow_right: T'_{r'} = Rstack_{r'} Bcol_{r'}^T
(GEMM, transB), Z = sum_terms w T' (kernel), Out_l = Z_l B_l^T (GEMM, transB) and a transposing copy into the bra stack.
White's correction: X_l = Estack_l Phi_l (GEMM; E = L, or for the right side R copied into a ket stack), P = sum_terms w X
(kernel, a chunk of channels at a time, sqrt(w_b) P_b side by side per middle label) and Delta rho_q += P_q P_q^T
(grouped GEMM); Delta rho goes to the host, where the CPU engine's _split_white finishes the step.  The Davidson
iteration (FP64) keeps its vectors on the device.

The grouped GEMMs are cublasDgemmGroupedBatched (cuBLAS >= 12.5, as edc.dmrg.gpu.Grouped) with raw device pointers.

eng.timers (seconds, accumulated; the device is synchronized around each timed call while eng.timing is on): 'solve' (a
whole two-site solve), inside it 'theta' (host theta), 'layout' (the operator's tables and diagonal), 'matvec', 'transfer'
(theta to and from the device); 'split' (the truncation, inside it 'pert' = White's correction on the device; the rest is
host SVD / dsyevd and bookkeeping); 'env' (environment growth during the sweep); 'rebuild' (the right environments built
from scratch at the start of a run).
"""
import collections
import ctypes
import functools
import time

import numpy as np

from .bond import EnvLayout, excl, group_offsets
from .engine import QCDMRG, copy_blocks, lexsort, library
from .model import adjoint, ODD

try:
    import cupy as cp
except ImportError:                                                     # importable without a GPU (docs, static checks)
    cp = None

_SRC = r'''
typedef long long i64;
extern "C" {

/* largest k in [0, n) with a[k] <= x (a ascending, a[0] <= x) */
__device__ __forceinline__ int bs_le(const i64 *a, int n, i64 x) {
  int lo = 0, hi = n - 1;
  while (lo < hi) { int m = (lo + hi + 1) >> 1; if (a[m] <= x) lo = m; else hi = m - 1; }
  return lo;
}

/* block copy: block k (rows x cols at src soff + r sld + c) to dst doff + r dld + c, or transposed to doff + c dld + r */
__global__ void copy_blocks(i64 total, int nb, const i64 *eoff, const i64 *soff, const i64 *sld, const i64 *doff,
                            const i64 *dld, const i64 *cols, int trans, const double *src, double *dst) {
  i64 e = blockIdx.x*(i64)blockDim.x + threadIdx.x;
  if (e >= total) return;
  int k = bs_le(eoff, nb, e);
  i64 w = e - eoff[k], c = cols[k], r = w / c, cc = w - r*c;
  double v = src[soff[k] + r*sld[k] + cc];
  if (trans) dst[doff[k] + cc*dld[k] + r] = v; else dst[doff[k] + r*dld[k] + cc] = v;
}

/* the same with a factor per block */
__global__ void copy_blocks_scaled(i64 total, int nb, const i64 *eoff, const i64 *soff, const i64 *sld, const i64 *doff,
                                   const i64 *dld, const i64 *cols, int trans, const double *scale, const double *src,
                                   double *dst) {
  i64 e = blockIdx.x*(i64)blockDim.x + threadIdx.x;
  if (e >= total) return;
  int k = bs_le(eoff, nb, e);
  i64 w = e - eoff[k], c = cols[k], r = w / c, cc = w - r*c;
  double v = scale[k] * src[soff[k] + r*sld[k] + cc];
  if (trans) dst[doff[k] + cc*dld[k] + r] = v; else dst[doff[k] + r*dld[k] + cc] = v;
}

/* stage 2 of the matvec, one bucket, one thread block per row of XU: XU_r'[(t', i), (b, r, j)] = sum_terms c
   X_l[(Lrow(a, l) - r0[l] + i), coloff(t) + j].  Row `row` of the bucket is row i = row_i[row] of the row block
   rb = row_rb[row] (theta block rb_t[rb] from row rb_row[rb] of XU_r', r' = act_r[k], k = rb_k[rb], XU_r' from act_off[k]
   with act_ncol[k] columns); column col of XU_r' belongs to the block cb = col_cb[colstart[k] + col] of Rstack_r'
   (channel cb_b, ket cb_r, from column cb_col); the W2 terms of (pair, b) are group gof[pair nb + b] (-1: none).  The
   threads run along the columns, so the writes of XU are contiguous and the reads of X are contiguous inside a block. */
__global__ void w2_rows(const int *row_rb, const int *row_i, const int *rb_k, const int *rb_t, const i64 *rb_row,
                        const i64 *act_off, const i64 *act_ncol, const i64 *colstart, const int *col_cb,
                        const int *cb_b, const int *cb_r, const i64 *cb_col, const int *gof, int nb,
                        const i64 *gptr, const int *ga, const int *gs, const double *gc,
                        int nl, const int *invL, const i64 *Lrow, const i64 *r0, const i64 *xoff, const i64 *Cl,
                        const int *th_right, const i64 *th_coloff, const double *X, double *XU, int *bad) {
  i64 row = blockIdx.x;
  int rb = row_rb[row], k = rb_k[rb], tp = rb_t[rb];
  i64 i = row_i[row];
  int lp = tp / 16, pair = tp % 16;
  i64 ncol = act_ncol[k], out = act_off[k] + (rb_row[rb] + i)*ncol, cs = colstart[k];
  for (i64 col = threadIdx.x; col < ncol; col += blockDim.x) {
    int cb = col_cb[cs + col];
    int b = cb_b[cb], r = cb_r[cb];
    i64 j = col - cb_col[cb];
    int g = gof[pair*nb + b];
    double s = 0.0;
    if (g >= 0) {
      for (i64 q = gptr[g]; q < gptr[g+1]; q++) {
        int a = ga[q], l = invL[(i64)a*nl + lp];
        if (l < 0) continue;
        int t = l*16 + gs[q];
        int tr = th_right[t];
        if (tr < 0) continue;
        if (tr != r) { atomicAdd(bad, 1); continue; }
        i64 lr = Lrow[(i64)a*nl + l];
        if (lr < 0) continue;
        s += gc[q] * X[xoff[l] + (lr - r0[l] + i)*Cl[l] + th_coloff[t] + j];
      }
    }
    XU[out + col] = s;
  }
}

/* diagonal of the two-site effective Hamiltonian in the row layout (terms with s = s' and d_a = d_b = 0) */
__global__ void heff_diag(i64 total, int nl, int nr, const i64 *rowbase, const i64 *Cl, const i64 *dl, const i64 *dr,
                          const int *th_right, const i64 *th_coloff, const i64 *th_cols,
                          const i64 *pptr, const int *gb, const i64 *gptr, const int *ga, const int *gs, const double *gc,
                          const int *invL, const i64 *Lrow, const i64 *Lbase, const double *L,
                          const int *invR, const i64 *Rrow, const i64 *Rbase, const double *R, double *y) {
  i64 e = blockIdx.x*(i64)blockDim.x + threadIdx.x;
  if (e >= total) return;
  int l = bs_le(rowbase, nl, e);
  i64 w = e - rowbase[l], C = Cl[l], i = w / C, cpos = w - i*C;
  int pair = -1;
  for (int p = 0; p < 16; p++) {
    int t = l*16 + p;
    if (th_right[t] >= 0 && cpos >= th_coloff[t] && cpos < th_coloff[t] + th_cols[t]) { pair = p; break; }
  }
  double s = 0.0;
  if (pair >= 0) {
    int t = l*16 + pair, rp = th_right[t];
    i64 j = cpos - th_coloff[t];
    for (i64 g = pptr[pair]; g < pptr[pair+1]; g++) {
      int b = gb[g];
      if (invR[(i64)b*nr + rp] != rp) continue;
      i64 rr = Rrow[(i64)b*nr + rp];
      if (rr < 0) continue;
      double Rjj = R[Rbase[rp] + (rr + j)*dr[rp] + j];
      for (i64 q = gptr[g]; q < gptr[g+1]; q++) {
        if (gs[q] != pair) continue;
        int a = ga[q];
        if (invL[(i64)a*nl + l] != l) continue;
        i64 lr = Lrow[(i64)a*nl + l];
        if (lr < 0) continue;
        s += gc[q] * L[Lbase[l] + (lr + i)*dl[l] + i] * Rjj;
      }
    }
  }
  y[e] = s;
}

/* grow_left, middle step: U_r'[(l', so, i), (b, r, j)] = sum_{e: -> b, so} w T_l[(Lrow(a, l) + i), acol(l, si) + j],
   l = Aleft(r, si), for the active new bra labels k (numbers from act_off[k], act_ncol[k] columns), their row blocks
   (l', so) in [rb0[k], rb1[k]) and column blocks (b, ket r) in [cb0[k], cb1[k]). */
__global__ void grow_left_u(i64 total, int nact, const i64 *act_off, const i64 *act_ncol,
                            const i64 *rb0, const i64 *rb1, const int *rb_l, const int *rb_s, const i64 *rb_row,
                            const i64 *cb0, const i64 *cb1, const int *cb_b, const int *cb_r, const i64 *cb_col,
                            const i64 *eptr, const int *ea, const int *eso, const int *esi, const double *ew,
                            int nl, const int *Aleft, const int *Lbra, const i64 *Lrow, const i64 *toff, const i64 *CA,
                            const i64 *acol, const double *T, double *U) {
  i64 e = blockIdx.x*(i64)blockDim.x + threadIdx.x;
  if (e >= total) return;
  int k = bs_le(act_off, nact, e);
  i64 w = e - act_off[k], ncol = act_ncol[k], row = w / ncol, col = w - row*ncol;
  i64 a0 = rb0[k];
  i64 rb = a0 + bs_le(rb_row + a0, (int)(rb1[k] - a0), row);
  int lp = rb_l[rb], so = rb_s[rb]; i64 i = row - rb_row[rb];
  i64 c0 = cb0[k];
  i64 cb = c0 + bs_le(cb_col + c0, (int)(cb1[k] - c0), col);
  int b = cb_b[cb], r = cb_r[cb]; i64 j = col - cb_col[cb];
  double s = 0.0;
  for (i64 q = eptr[b]; q < eptr[b+1]; q++) {
    if (eso[q] != so) continue;
    int a = ea[q], si = esi[q];
    int l = Aleft[r*4 + si];
    if (l < 0) continue;
    if (Lbra[(i64)a*nl + l] != lp) continue;
    i64 lr = Lrow[(i64)a*nl + l];
    if (lr < 0) continue;
    s += ew[q] * T[toff[l] + (lr + i)*CA[l] + acol[l*4 + si] + j];
  }
  U[e] = s;
}

/* grow_right, middle step: Z_l[(a, i'), (si, j)] = sum_{e: a ->, si} w T'_r'[(Rrow(b, r) + j), bcol(l', so) + i'],
   r = Bright(l, si), r' = Rbra(b, r), l' = the bra of (a, l) in the new environment, for the active new ket labels k
   (l = act_l[k]), their row blocks (a, l') in [rb0[k], rb1[k]) and the column blocks si (bc_si/bc_col, 4 per label at
   4 l). */
__global__ void grow_right_z(i64 total, int nact, const i64 *act_off, const i64 *act_ncol, const int *act_l,
                             const i64 *rb0, const i64 *rb1, const int *rb_a, const int *rb_lp, const i64 *rb_row,
                             const i64 *bcol_l,
                             const i64 *eptr, const int *eb, const int *eso, const int *esi, const double *ew,
                             int nr, const int *Bright, const int *Rbra, const i64 *Rrow, const i64 *tpoff,
                             const i64 *NB, const i64 *bcol, const double *Tp, double *Z, int *bad) {
  i64 e = blockIdx.x*(i64)blockDim.x + threadIdx.x;
  if (e >= total) return;
  int k = bs_le(act_off, nact, e);
  i64 w = e - act_off[k], ncol = act_ncol[k], row = w / ncol, col = w - row*ncol;
  int l = act_l[k];
  i64 a0 = rb0[k];
  i64 rb = a0 + bs_le(rb_row + a0, (int)(rb1[k] - a0), row);
  int a = rb_a[rb], lp = rb_lp[rb]; i64 ii = row - rb_row[rb];
  int si = -1;
  for (int s = 0; s < 4; s++) {
    i64 c0 = bcol_l[l*4 + s];
    if (c0 >= 0 && Bright[l*4 + s] >= 0 && col >= c0) si = s;            /* the last block starting at or before col */
  }
  double sum = 0.0;
  if (si >= 0) {
    i64 j = col - bcol_l[l*4 + si];
    int r = Bright[l*4 + si];
    for (i64 q = eptr[a]; q < eptr[a+1]; q++) {
      if (esi[q] != si) continue;
      int b = eb[q], so = eso[q];
      i64 rr = Rrow[(i64)b*nr + r];
      if (rr < 0) continue;
      int rp = Rbra[(i64)b*nr + r];
      int br = Bright[lp*4 + so];
      if (br < 0) continue;
      if (br != rp) { atomicAdd(bad, 1); continue; }
      sum += ew[q] * Tp[tpoff[rp] + (rr + j)*NB[rp] + bcol[lp*4 + so] + ii];
    }
  }
  Z[e] = sum;
}

/* White's correction: P_q[(l', so, i), (b, j)] = sqrt(w_b) sum_{e: b, so} w X_l[(Erow(a, l) + i), phicol(l, si) + j],
   l = Einv(a, l'), for the active middle labels k (numbers from act_off[k], act_ncol[k] columns), their row blocks
   (flat keys blist with row offsets boff in [rb0[k], rb1[k])) and column blocks (channel pc_b, source label pc_src) in
   [cb0[k], cb1[k]). */
__global__ void pert_p(i64 total, int nact, const i64 *act_off, const i64 *act_ncol,
                       const i64 *rb0, const i64 *rb1, const int *blist, const i64 *brow,
                       const i64 *cb0, const i64 *cb1, const int *pc_b, const int *pc_src, const i64 *pc_col,
                       const double *sw, const int *bmid,
                       const i64 *eptr, const int *ea, const int *eso, const int *esi, const double *ew,
                       int nl, const int *Einv, const i64 *Erow, const i64 *xoff, const i64 *CX, const i64 *phicol,
                       const double *X, double *P, int *bad) {
  i64 e = blockIdx.x*(i64)blockDim.x + threadIdx.x;
  if (e >= total) return;
  int k = bs_le(act_off, nact, e);
  i64 w = e - act_off[k], ncol = act_ncol[k], row = w / ncol, col = w - row*ncol;
  i64 a0 = rb0[k];
  i64 rb = a0 + bs_le(brow + a0, (int)(rb1[k] - a0), row);
  int fl = blist[rb], lp = fl / 4, so = fl % 4; i64 i = row - brow[rb];
  i64 c0 = cb0[k];
  i64 cb = c0 + bs_le(pc_col + c0, (int)(cb1[k] - c0), col);
  int b = pc_b[cb], src = pc_src[cb]; i64 j = col - pc_col[cb];
  double s = 0.0;
  for (i64 q = eptr[b]; q < eptr[b+1]; q++) {
    if (eso[q] != so) continue;
    int a = ea[q], si = esi[q];
    int l = Einv[(i64)a*nl + lp];
    if (l < 0) continue;
    i64 er = Erow[(i64)a*nl + l];
    if (er < 0) continue;
    int fi = l*4 + si;
    if (bmid[fi] != src) { atomicAdd(bad, 1); continue; }
    s += ew[q] * X[xoff[l] + (er + i)*CX[l] + phicol[fi] + j];
  }
  P[e] = sw[b] * s;
}

}
'''
_mod = None
BLOCK = 256
W2_THREADS = 128                                                        # threads per row of XU in w2_rows
_CUBLAS = None


def _kernel(name):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC, options=('-std=c++14',))
    return _mod.get_function(name)


def _launch(name, total, args):
    if total > 0:
        _kernel(name)(((int(total) + BLOCK - 1)//BLOCK,), (BLOCK,), args)


def _timed(name):
    """Accumulate the wall time of a method (device synchronized before and after) in eng.timers[name]."""
    def deco(f):
        @functools.wraps(f)
        def g(self, *a, **k):
            eng = self if isinstance(self, QCDMRGGPU) else self.eng
            if not eng.timing or (name == 'env' and eng._rebuilding):
                return f(self, *a, **k)
            cp.cuda.Device().synchronize(); t = time.perf_counter()
            try:
                return f(self, *a, **k)
            finally:
                cp.cuda.Device().synchronize(); eng.timers[name] += time.perf_counter() - t
        return g
    return deco


def _d(a, dtype=None):
    """A host array on the device (at least one element, so that every pointer is valid)."""
    a = np.asarray(a) if dtype is None else np.asarray(a, dtype=dtype)
    if a.size == 0:
        a = np.zeros(1, dtype=a.dtype)
    return cp.asarray(np.ascontiguousarray(a))


def _slab(*items):
    """Several small host arrays on the device with one upload: items are (array, dtype); returns the device views
    (each at least one element, 8-byte aligned)."""
    parts, offs, total = [], [], 0
    for a, dt in items:
        a = np.ascontiguousarray(np.asarray(a, dtype=dt)).ravel()
        if a.size == 0:
            a = np.zeros(1, dtype=dt)
        offs.append((total, a.size, a.dtype)); parts.append((total, a)); total += -(-a.nbytes // 8)*8
    host = np.zeros(total, dtype=np.uint8)
    for o, a in parts:
        host[o:o + a.nbytes] = a.view(np.uint8)
    dev = cp.asarray(host)
    return [cp.ndarray((n,), dtype=dt, memptr=dev.data + o) for o, n, dt in offs]


def _cublas():
    global _CUBLAS
    if _CUBLAS is None:
        from edc.dmrg.gpu import _cublas as find
        _CUBLAS = find() or False
    return _CUBLAS or None


class GemmPlan:
    """C_i = alpha op(A_i) op(B_i) + beta C_i for row-major blocks of the device arrays A, B, C (op(A_i) m_i x k_i,
    offsets and leading dimensions in elements), as one cublasDgemmGroupedBatched call.  Problems with m, n or k = 0
    are left out (their C is not touched).  ta, tb: scalars or arrays of 0/1.  The argument tables and the device
    pointer arrays are built once; calling the plan repeats the product on the current contents of A, B, C (whose
    buffers must stay the same)."""

    def __init__(self, ta, tb, m, n, k, A, aoff, lda, B, boff, ldb, C, coff, ldc, alpha=1.0, beta=0.0):
        m, n, k = (np.asarray(x, dtype=np.int64).ravel() for x in (m, n, k))
        cnt = len(m)
        vec = lambda x: np.broadcast_to(np.asarray(x, dtype=np.int64), (cnt,)).copy()
        aoff, lda, boff, ldb, coff, ldc, ta, tb = (vec(x) for x in (aoff, lda, boff, ldb, coff, ldc, ta, tb))
        keep = (m > 0) & (n > 0) & (k > 0)
        self.cnt = cnt = int(keep.sum())
        if not cnt:
            return
        m, n, k, aoff, lda, boff, ldb, coff, ldc, ta, tb = (x[keep] for x in (m, n, k, aoff, lda, boff, ldb, coff, ldc, ta, tb))
        self.lib = _cublas()
        self.bufs = (A, B, C)                                         # the buffers must outlive the pointers
        if self.lib is None:                                          # no grouped call: one cupy matmul per problem
            self.loop = (ta, tb, m, n, k, aoff, lda, boff, ldb, coff, ldc, float(alpha), float(beta))
            return
        I = ctypes.c_int*cnt; Dd = ctypes.c_double*cnt
        # row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T
        i32 = lambda x: np.ascontiguousarray(x, dtype=np.int32)
        self.tra, self.trb = I.from_buffer_copy(i32(tb)), I.from_buffer_copy(i32(ta))
        self.mm, self.nn, self.kk = I.from_buffer_copy(i32(n)), I.from_buffer_copy(i32(m)), I.from_buffer_copy(i32(k))
        self.la, self.lb, self.lc = I.from_buffer_copy(i32(ldb)), I.from_buffer_copy(i32(lda)), I.from_buffer_copy(i32(ldc))
        self.al, self.be = Dd.from_buffer_copy(np.full(cnt, float(alpha))), Dd.from_buffer_copy(np.full(cnt, float(beta)))
        self.gs = I.from_buffer_copy(np.ones(cnt, dtype=np.int32))
        ptrs = np.concatenate([np.uint64(B.data.ptr) + 8*boff.astype(np.uint64), np.uint64(A.data.ptr) + 8*aoff.astype(np.uint64),
                               np.uint64(C.data.ptr) + 8*coff.astype(np.uint64)])
        self.ptrs = cp.asarray(ptrs)                                  # one upload: A', B', C' pointer arrays
        self.loop = None

    def __call__(self):
        if not self.cnt:
            return
        if self.loop is not None:
            A, B, C = self.bufs
            ta, tb, m, n, k, aoff, lda, boff, ldb, coff, ldc, alpha, beta = self.loop
            for i in range(self.cnt):
                def view(base, off, rows, cols, ld):
                    mp = base.data + int(off)*8
                    return cp.ndarray((int(rows), int(cols)), dtype=cp.float64, memptr=mp, strides=(int(ld)*8, 8))
                a = view(A, aoff[i], k[i] if ta[i] else m[i], m[i] if ta[i] else k[i], lda[i])
                b = view(B, boff[i], n[i] if tb[i] else k[i], k[i] if tb[i] else n[i], ldb[i])
                c = view(C, coff[i], m[i], n[i], ldc[i])
                r = alpha*((a.T if ta[i] else a) @ (b.T if tb[i] else b))
                c[...] = r if beta == 0.0 else r + beta*c
            return
        r, cnt, base = ctypes.addressof, self.cnt, self.ptrs.data.ptr
        st = self.lib.cublasDgemmGroupedBatched(ctypes.c_void_p(cp.cuda.device.get_cublas_handle()), r(self.tra), r(self.trb),
                                                r(self.mm), r(self.nn), r(self.kk), r(self.al), ctypes.c_void_p(base),
                                                r(self.la), ctypes.c_void_p(base + 8*cnt), r(self.lb), r(self.be),
                                                ctypes.c_void_p(base + 16*cnt), r(self.lc), cnt, r(self.gs))
        if st != 0:
            raise RuntimeError(f'cublasDgemmGroupedBatched returned {st}')


def gemm(ta, tb, m, n, k, A, aoff, lda, B, boff, ldb, C, coff, ldc, alpha=1.0, beta=0.0):
    """One GemmPlan, called once."""
    GemmPlan(ta, tb, m, n, k, A, aoff, lda, B, boff, ldb, C, coff, ldc, alpha, beta)()


class BlockCopy:
    """Copies of blocks between device arrays (rows x cols at src soff with ld sld to dst doff with ld dld, transposed
    when trans), one kernel launch; the tables are uploaded once."""

    def __init__(self, soff, sld, doff, dld, rows, cols, trans=False, scale=None):
        rows, cols = np.asarray(rows, dtype=np.int64).ravel(), np.asarray(cols, dtype=np.int64).ravel()
        keep = (rows > 0) & (cols > 0)
        vec = lambda x: np.broadcast_to(np.asarray(x, dtype=np.int64), keep.shape)[keep]
        soff, sld, doff, dld = vec(soff), vec(sld), vec(doff), vec(dld)
        rows, cols = rows[keep], cols[keep]
        eoff, self.total = excl(rows*cols)
        self.nb = len(rows)
        self.trans = int(bool(trans))
        if scale is None:
            self.t = _slab(*[(x, np.int64) for x in (eoff, soff, sld, doff, dld, cols)])
            self.scale = None
        else:
            sc = np.broadcast_to(np.asarray(scale, dtype=np.float64), keep.shape)[keep]
            *self.t, self.scale = _slab(*[(x, np.int64) for x in (eoff, soff, sld, doff, dld, cols)], (sc, np.float64))

    def __call__(self, src, dst):
        if not self.total:
            return
        if self.scale is None:
            _launch('copy_blocks', self.total, (np.int64(self.total), np.int32(self.nb), *self.t, np.int32(self.trans), src, dst))
        else:
            _launch('copy_blocks_scaled', self.total, (np.int64(self.total), np.int32(self.nb), *self.t, np.int32(self.trans),
                                                      self.scale, src, dst))


_ORDER_TMP = np.empty(0, dtype=np.int64)


def block_order(lay, mode, keep=None):
    """The present blocks of an EnvLayout (only the channels with keep, if given) sorted by (ket, bra, channel) (mode 0),
    (bra, ket, channel) (mode 1) or (ket, channel) (mode 2), by counting sorts in C."""
    global _ORDER_TMP
    m = lay.nch*lay.bond.n
    if _ORDER_TMP.size < max(m, 1):
        _ORDER_TMP = np.empty(max(m, 1), dtype=np.int64)             # work space, kept between calls
    out, tmp = np.empty(max(m, 1), dtype=np.int64), _ORDER_TMP
    k = None if keep is None else np.ascontiguousarray(keep, dtype=np.uint8)
    c = library().block_order(lay.nch, lay.bond.n, lay.off.ctypes.data, lay.bra.ctypes.data,
                              None if k is None else k.ctypes.data, mode, out.ctypes.data, tmp.ctypes.data)
    return out[:c]


def ket_stack(lay):
    """Device offsets of the ket stack of an EnvLayout: base[l] and rows srows[l] of Lstack_l, row[ch n + l] (row of
    block (ch, ket l) inside Lstack_l, -1 if absent) and goff (its offset)."""
    n, d = lay.bond.n, lay.bond.dims
    idx = block_order(lay, 0)
    a, l, lp = idx // n, idx % n, lay.bra[idx].astype(np.int64)
    rowin, srows = group_offsets(l, d[lp], n)
    base, size = excl(srows*d)
    row = np.full(lay.nch*n, -1, dtype=np.int64); row[idx] = rowin
    goff = np.full(lay.nch*n, -1, dtype=np.int64); goff[idx] = base[l] + rowin*d[l]
    return dict(base=base, srows=srows, row=row, goff=goff, size=size, blk=idx, l=l, lp=lp, a=a)


def bra_stack(lay):
    """Device offsets of the bra stack of transposes of an EnvLayout: base[r'] and rows srows[r'] of Rstack_r', row[ch n +
    r] (row of the transposed block (ch, ket r) inside Rstack of its bra, -1 if absent), goff, and the blocks of every
    stack in order (cptr[r'], b, r, row)."""
    n, d = lay.bond.n, lay.bond.dims
    idx = block_order(lay, 1)
    b, r, rp = idx // n, idx % n, lay.bra[idx].astype(np.int64)
    rowin, srows = group_offsets(rp, d[r], n)
    base, size = excl(srows*d)
    row = np.full(lay.nch*n, -1, dtype=np.int64); row[idx] = rowin
    goff = np.full(lay.nch*n, -1, dtype=np.int64); goff[idx] = base[rp] + rowin*d[rp]
    cptr = np.searchsorted(rp, np.arange(n+1)).astype(np.int64)
    return dict(base=base, srows=srows, row=row, goff=goff, size=size, blk=idx, b=b, r=r, rp=rp, rowin=rowin, cptr=cptr)


class GEnv:
    """An environment on the device: the CPU EnvLayout `lay`, the stack offsets `st` (ket stack for L, bra stack for R)
    and the data."""

    def __init__(self, lay, st, data, side):
        self.lay, self.st, self.data, self.side = lay, st, data, side
        self._dev = {}

    def dev(self, name, dtype):
        """A table of the layout or the stack on the device (cached)."""
        if name not in self._dev:
            src = getattr(self.lay, name) if hasattr(self.lay, name) else self.st[name]
            self._dev[name] = _d(src, dtype)
        return self._dev[name]

    def to_cpu(self):
        """The data in the CPU EnvLayout order (host), for checks."""
        lay, d = self.lay, self.lay.bond.dims
        n = lay.bond.n
        h = cp.asnumpy(self.data)
        out = np.zeros(lay.size)
        idx = self.st['blk']
        ch, ket = idx // n, idx % n
        bra = lay.bra[idx]
        for x, c, k, b in zip(idx, ch, ket, bra):
            rows, cols = d[b], d[k]
            src = h[self.st['goff'][x]:self.st['goff'][x]+rows*cols]
            blk = src.reshape(rows, cols) if self.side == 'L' else src.reshape(cols, rows).T
            out[lay.off[x]:lay.off[x]+rows*cols] = blk.ravel()
        return out


class QCDMRGGPU(QCDMRG):
    """QCDMRG with the sweep on the device.  buckets: the number G of left-label buckets of the matvec (None: from the
    work space bound ws_gib); pert_gib: the bound of the P buffer of White's correction (channels in chunks)."""

    def __init__(self, *args, buckets=None, ws_gib=8.0, pert_gib=1.0, fold=True, device_expect=None, maxsub=24, **kw):
        """fold: grow only one channel of every adjoint pair (and the self-adjoint ones) and fill its partner by the
        Hermitian folding law L[adj(a)] = eta_a L[a]^T (eta = -1 for the odd channels), the same for R; the tables come
        from the MPO (mpo.adj, mpo.eta) when it has them (edc.qcdmrg.lattice), else from the channel names.
        device_expect: expect() (energy, s2) on the device; None: on for models with their own MPO (lattice), off for
        the active-space models.  maxsub: the Davidson subspace (davidson_dev; 2 maxsub vectors of theta's size on the
        device)."""
        self.fold = bool(fold)
        super().__init__(*args, **kw)
        self.device_expect = self._own_mpo if device_expect is None else bool(device_expect)
        self.buckets, self.ws_gib, self.pert_gib = buckets, float(ws_gib), float(pert_gib)
        self._dheff = {}
        self._dW = {}
        self._bad = cp.zeros(1, dtype=cp.int32)
        self.timers, self.timing, self._rebuilding = collections.defaultdict(float), True, False
        self.maxsub = int(maxsub)
        self.dev_used_hw = self.dev_last = self.dev_total = self.need_hw = 0   # bytes; see mem_sample
        self.where = None                                              # (half, p, section) of the sweep step running

    def mem_sample(self):
        """Device memory in use (cudaMemGetInfo total - free: cupy pool blocks, used or cached, plus the CUDA context and
        the cuBLAS / cuSOLVER work spaces) into its high water self.dev_used_hw, and the memory the sweep needs (the pool's
        used bytes plus what lies outside the pool: in use minus the pool's total) into self.need_hw.  The pool keeps the
        blocks it freed until an allocation fails, then returns them and retries, so dev_used_hw grows towards the device
        size whatever the sweep needs; need_hw is the number to compare with the device.  sweep() resets both at its
        start and samples after every solve and every split."""
        free, total = cp.cuda.runtime.memGetInfo()
        self.dev_last, self.dev_total = int(total - free), int(total)
        self.dev_used_hw = max(self.dev_used_hw, self.dev_last)
        pool = cp.get_default_memory_pool()
        self.need_hw = max(self.need_hw, int(pool.used_bytes()) + max(self.dev_last - int(pool.total_bytes()), 0))
        return self.dev_used_hw

    @staticmethod
    def release_pool():
        """Return the cached free blocks of cupy's default pool to the device (after the default stream is idle)."""
        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()

    def set_penalty(self, penalty):
        super().set_penalty(penalty)
        self._dheff, self._dW, self._folds = {}, {}, {}                # device copies and fold tables of the previous MPO

    def _fold_table(self, c):
        """Channels of cut c: computed (one of every adjoint pair, the self-adjoint and the unpaired ones), the index of
        the adjoint (-1 if not at this cut) and eta."""
        if c not in self._folds and getattr(self.mpo, 'adj', None) is not None:
            # the MPO gives the tables (edc.qcdmrg.lattice): its channel names are not those of `adjoint`
            adj = np.asarray(self.mpo.adj[c], dtype=np.int64)
            eta = np.asarray(self.mpo.eta[c], dtype=np.float64)
            comp = (adj < 0) | (adj >= np.arange(len(adj)))
            self._folds[c] = (comp, adj, eta)
        if c not in self._folds:
            keys = self.mpo.keys[c]; index = {k: i for i, k in enumerate(keys)}
            adj = np.full(len(keys), -1, dtype=np.int64)
            for i, k in enumerate(keys):
                try:
                    adj[i] = index.get(adjoint(k, self.model.mom), -1)
                except KeyError:
                    pass
            comp = (adj < 0) | (adj >= np.arange(len(keys)))
            eta = np.array([-1.0 if k[0] in ODD else 1.0 for k in keys])
            self._folds[c] = (comp, adj, eta)
        return self._folds[c]

    def _fill_adjoint(self, N, st, out, c, side):
        """The blocks of the channels not computed at cut c from their partners: logical block (adj(a), ket y) =
        eta_a (logical block (a, ket x))^T, y the bra of (a, x); both stacks store the transposes of each other's
        blocks, so it is one transposed copy either way."""
        comp, adj, eta = self._fold_table(c)
        n, d = N.bond.n, N.bond.dims
        blk = np.ascontiguousarray(st['blk'], dtype=np.int64); m = len(blk)
        o = [np.empty(max(m, 1), dtype=np.int64) for _ in range(5)]
        cu, ad = np.ascontiguousarray(comp, dtype=np.uint8), np.ascontiguousarray(adj, dtype=np.int64)
        c_ = library().fold_pairs(m, blk.ctypes.data, n, cu.ctypes.data, ad.ctypes.data, N.bra.ctypes.data,
                                  N.off.ctypes.data, *[x_.ctypes.data for x_ in o])
        blk, a, x, y, part = [x_[:c_] for x_ in o]
        if side == 'L':      # source stored d[x] x d[y] (bra x, ket y) -> destination d[y] x d[x]
            BlockCopy(st['goff'][part], d[y], st['goff'][blk], d[x], d[x], d[y], trans=True, scale=eta[a])(out, out)
        else:                # source stored d[y] x d[x] (ket y, bra x) -> destination d[x] x d[y]
            BlockCopy(st['goff'][part], d[x], st['goff'][blk], d[y], d[y], d[x], trans=True, scale=eta[a])(out, out)

    def _check_dev(self):
        b = int(self._bad.get()[0])
        if b:
            self._bad.fill(0)
            raise RuntimeError(f'qcdmrg GPU kernels: {b} structural mismatches')

    # ---------------------------------------------------------------- device copies of the MPO
    def _heff_dev(self, p):
        if p not in self._dheff:
            hf = self._heff2(p)
            self._dheff[p] = [_d(hf.pptr, np.int64), _d(hf.gb, np.int32), _d(hf.gptr, np.int64), _d(hf.ga, np.int32),
                              _d(hf.gs, np.int32), _d(hf.gc, np.float64)]
        return self._dheff[p]

    def _gof_dev(self, p):
        """The W2 term group of (pair, b) of sites p, p+1 as a dense table gof[pair nb + b] (-1: none) on the device, and nb."""
        if ('gof', p) not in self._dheff:
            hf, nb = self._heff2(p), self.mpo.W[p+1].nb
            gof = np.full(16*nb, -1, dtype=np.int32)
            for pair in range(16):
                g = np.arange(hf.pptr[pair], hf.pptr[pair+1])
                gof[pair*nb + hf.gb[g]] = g
            self._dheff[('gof', p)] = (_d(gof), np.int32(nb))
        return self._dheff[('gof', p)]

    def _w_dev(self, p, which, mpo=None):
        """Site tensor p of the engine's MPO (or of `mpo`) on the device, grouped for left ('dst') or right ('src')
        growth.  The engine's MPO and full MPOs (with keys: those of energy(), s2(), expect()) are cached; the one-channel
        pieces of edc.qcdmrg.obs are uploaded at every call (a few entries, one upload)."""
        own = mpo is None or mpo is self.mpo
        if own:
            mpo = self.mpo
        key = (p, which) if own else (id(mpo), p, which)
        if key in self._dW:
            return self._dW[key][0] if not own else self._dW[key]
        W = mpo.W[p]
        ptr, (c, so, si, v) = (W.dst_ptr, W.dst) if which == 'dst' else (W.src_ptr, W.src)
        dev = list(_slab((ptr, np.int64), (c, np.int32), (so, np.int32), (si, np.int32), (v, np.float64))) if not own else \
            [_d(ptr, np.int64), _d(c, np.int32), _d(so, np.int32), _d(si, np.int32), _d(v, np.float64)]
        if own:
            self._dW[key] = dev
        elif hasattr(mpo, 'keys'):
            self._dW[key] = (dev, mpo)                                  # the MPO is held so that its id stays unique
        return dev

    # ---------------------------------------------------------------- site tensors in row / column layouts
    def _site_row(self, p, Td):
        """Site tensor p (Td: its data on the device) as Arow_l = [A(l, 0) | A(l, 1) | A(l, 2) | A(l, 3)]: (data, base[l],
        ncol[l], col[4 l + s] (-1 if absent))."""
        lay, bl, br = self.lays[p], self.bonds[p], self.bonds[p+1]
        blk = np.nonzero(lay.off >= 0)[0]; l, r = blk // 4, lay.right[blk]
        colin, ncol = group_offsets(l, br.dims[r], bl.n)
        base, size = excl(bl.dims*ncol)
        out = cp.zeros(max(size, 1))
        BlockCopy(lay.off[blk], br.dims[r], base[l] + colin, ncol[l], bl.dims[l], br.dims[r])(Td, out)
        col = np.full(4*bl.n, -1, dtype=np.int64); col[blk] = colin
        return out, base, ncol, col

    def _site_col(self, p, Td):
        """Site tensor p (Td: its data on the device) as Acol_r = the blocks (l, s) -> r one below the other, sorted by (l, s): (data, base[r], nrow[r],
        row[4 l + s] (-1 if absent), the blocks)."""
        lay, bl, br = self.lays[p], self.bonds[p], self.bonds[p+1]
        blk = np.nonzero(lay.off >= 0)[0]; r = lay.right[blk].astype(np.int64)
        o = lexsort((r,), (br.n,)); blk, r = blk[o], r[o]                # blk is ascending already
        l = blk // 4
        rowin, nrow = group_offsets(r, bl.dims[l], br.n)
        base, size = excl(nrow*br.dims)
        out = cp.zeros(max(size, 1))
        BlockCopy(lay.off[blk], br.dims[r], base[r] + rowin*br.dims[r], br.dims[r], bl.dims[l], br.dims[r])(Td, out)
        row = np.full(4*bl.n, -1, dtype=np.int64); row[blk] = rowin
        return out, base, nrow, row, blk, r, rowin

    # ---------------------------------------------------------------- environments
    def _gleft0(self, q=None):
        """The left boundary (cut 0) on the device, for the channels of the engine's MPO or the charges q."""
        lay = EnvLayout(self.bonds[0], self.mpo.q[0] if q is None else q); st = ket_stack(lay)
        d = cp.zeros(max(st['size'], 1)); d[cp.asarray(st['goff'][st['blk']])] = 1.0
        return GEnv(lay, st, d, 'L')

    def _grightK(self, q=None):
        lay = EnvLayout(self.bonds[self.K], self.mpo.q[self.K] if q is None else q); st = bra_stack(lay)
        d = cp.zeros(max(st['size'], 1)); d[cp.asarray(st['goff'][st['blk']])] = 1.0
        return GEnv(lay, st, d, 'R')

    # ---------------------------------------------------------------- measurements on the device
    def site_dev(self, p, cache=None):
        """Site tensor p on the device; with a dict `cache` (one measurement pass) uploaded once per tensor."""
        if cache is None:
            return cp.asarray(self.T[p])
        hit = cache.get(p)
        if hit is None or hit[0] is not self.T[p]:
            hit = cache[p] = (self.T[p], cp.asarray(self.T[p]))
        return hit[1]

    def expect(self, mpo, device=None):
        """QCDMRG.expect on the device (a full left contraction with ggrow_left, no folding): <psi| O |psi> / <psi|psi>
        for every output channel of the MPO, and so energy(), s2() (and rdm1()).  device None: self.device_expect (the
        constructor's choice: on for models with their own MPO, edc.qcdmrg.lattice; off for the active-space models, whose
        measurements stay the CPU contraction of QCDMRG bit for bit); False: the CPU contraction."""
        if not (self.device_expect if device is None else device):
            keep, self.device_expect = self.device_expect, False     # the norm inside QCDMRG.expect on the host as well
            try:
                return super().expect(mpo)
            finally:
                self.device_expect = keep
        env = self._gleft0(mpo.q[0])
        for p in range(self.K):
            env = self.ggrow_left(env, p, mpo)
        goff = env.st['goff'].reshape(len(mpo.outputs), -1)[:, 0]
        h = cp.asnumpy(env.data)
        val = np.where(goff >= 0, h[np.maximum(goff, 0)], 0.0)
        if not hasattr(self, '_norm_mpo'):
            self._norm_mpo = self._build_mpo(norm=True)
        self._check_dev()
        if mpo is self._norm_mpo:
            return val
        nrm = self.expect(self._norm_mpo, device=True)[0]
        return val / nrm

    @_timed('env')
    def ggrow_left(self, L, p, mpo=None, Td=None):
        """L at cut p (device) -> L at cut p+1, through site p, with the engine's MPO or `mpo` (then no folding; an
        object with W[p] and q[p], q[p+1] as QCDMRG.grow_left takes).  Td: site tensor p already on the device."""
        own = mpo is None or mpo is self.mpo
        mpo = self.mpo if own else mpo
        fold = self.fold and own
        bl, br = self.bonds[p], self.bonds[p+1]
        lay = self.lays[p]
        N = EnvLayout(br, mpo.q[p+1]); st = ket_stack(N)
        out = cp.zeros(max(st['size'], 1))
        if Td is None:
            Td = cp.asarray(self.T[p])                                 # one upload for both layouts
        Arow, abase, acols, acol = self._site_row(p, Td)
        Acol, cbase, crows, crow, cblk, cr, crowin = self._site_col(p, Td)
        Ls = L.st
        # T_l = Lstack_l Arow_l
        toff, tsize = excl(Ls['srows']*acols)
        T = cp.zeros(max(tsize, 1))
        gemm(0, 0, Ls['srows'], acols, bl.dims, L.data, Ls['base'], bl.dims, Arow, abase, acols, T, toff, acols)
        # U_r': rows = the blocks (l', so) -> r' (as Acol_r'), columns = the new blocks (b, ket r) with bra r'
        nblk = block_order(N, 1, self._fold_table(p+1)[0] if fold else None)
        nb_b, nb_r = nblk // br.n, nblk % br.n
        nb_rp = N.bra[nblk].astype(np.int64)
        ucol, ncolU = group_offsets(nb_rp, br.dims[nb_r], br.n)
        act = np.nonzero((crows > 0) & (ncolU > 0))[0]
        uoff, usize = excl(crows[act]*ncolU[act])
        U = cp.zeros(max(usize, 1))
        if usize:
            rptr = np.searchsorted(cr, np.arange(br.n+1)); cptr = np.searchsorted(nb_rp, np.arange(br.n+1))
            eptr, ea, eso, esi, ew = self._w_dev(p, 'dst', mpo)
            t = _slab((uoff, np.int64), (ncolU[act], np.int64), (rptr[act], np.int64), (rptr[act+1], np.int64),
                      (cblk // 4, np.int32), (cblk % 4, np.int32), (crowin, np.int64), (cptr[act], np.int64),
                      (cptr[act+1], np.int64), (nb_b, np.int32), (nb_r, np.int32), (ucol, np.int64), (lay.left, np.int32),
                      (toff, np.int64), (acols, np.int64), (acol, np.int64))
            args = (np.int64(usize), np.int32(len(act)), *t[:12], eptr, ea, eso, esi, ew, np.int32(bl.n),
                    t[12], L.dev('bra', np.int32), L.dev('row', np.int64), *t[13:], T, U)
            _launch('grow_left_u', usize, args)
        # tmp_r' = Acol_r'^T U_r'  (d_r' x ncolU)
        tsz = br.dims[act]*ncolU[act]
        tmoff, tmsize = excl(tsz)
        tmp = cp.zeros(max(tmsize, 1))
        gemm(1, 0, br.dims[act], ncolU[act], crows[act], Acol, cbase[act], br.dims[act], U, uoff, ncolU[act], tmp, tmoff,
             ncolU[act])
        # into the ket stack: block (b, ket r) with bra r'
        pos = np.full(br.n, -1, dtype=np.int64); pos[act] = np.arange(len(act))
        ok = pos[nb_rp] >= 0
        BlockCopy(tmoff[pos[nb_rp[ok]]] + ucol[ok], ncolU[nb_rp[ok]], st['goff'][nblk[ok]], br.dims[nb_r[ok]],
                  br.dims[nb_rp[ok]], br.dims[nb_r[ok]])(tmp, out)
        if fold:
            self._fill_adjoint(N, st, out, p+1, 'L')
        return GEnv(N, st, out, 'L')

    @_timed('env')
    def ggrow_right(self, R, p, mpo=None, Td=None):
        """R at cut p+1 (device) -> R at cut p, through site p (mpo, Td: as ggrow_left)."""
        own = mpo is None or mpo is self.mpo
        mpo = self.mpo if own else mpo
        fold = self.fold and own
        bl, br = self.bonds[p], self.bonds[p+1]
        lay = self.lays[p]
        N = EnvLayout(bl, mpo.q[p]); st = bra_stack(N)
        out = cp.zeros(max(st['size'], 1))
        if Td is None:
            Td = cp.asarray(self.T[p])                                 # one upload for both layouts
        Brow, bbase, bcols, bcol_l = self._site_row(p, Td)
        Bcol, cbase, crows, crow, cblk, cr, crowin = self._site_col(p, Td)
        Rs = R.st
        # T'_r' = Rstack_r' Bcol_r'^T   ((sum d_r) x (sum d_l'))
        tpoff, tpsize = excl(Rs['srows']*crows)
        Tp = cp.zeros(max(tpsize, 1))
        gemm(0, 1, Rs['srows'], crows, br.dims, R.data, Rs['base'], br.dims, Bcol, cbase, br.dims, Tp, tpoff, crows)
        # Z_l: rows = the new blocks (a, ket l) sorted by a, columns = Brow_l
        nblk = block_order(N, 2, self._fold_table(p)[0] if fold else None)
        na_, nl_ = nblk // bl.n, nblk % bl.n
        nlp = N.bra[nblk].astype(np.int64)
        zrow, zrows = group_offsets(nl_, bl.dims[nlp], bl.n)
        act = np.nonzero((zrows > 0) & (bcols > 0))[0]
        zoff, zsize = excl(zrows[act]*bcols[act])
        Z = cp.zeros(max(zsize, 1))
        if zsize:
            rptr = np.searchsorted(nl_, np.arange(bl.n+1))
            eptr, eb, eso, esi, ew = self._w_dev(p, 'src', mpo)
            t = _slab((zoff, np.int64), (bcols[act], np.int64), (act, np.int32), (rptr[act], np.int64),
                      (rptr[act+1], np.int64), (na_, np.int32), (nlp, np.int32), (zrow, np.int64), (bcol_l, np.int64),
                      (lay.right, np.int32), (tpoff, np.int64), (crows, np.int64), (crow, np.int64))
            args = (np.int64(zsize), np.int32(len(act)), *t[:9], eptr, eb, eso, esi, ew, np.int32(br.n),
                    t[9], R.dev('bra', np.int32), R.dev('row', np.int64), *t[10:], Tp, Z, self._bad)
            _launch('grow_right_z', zsize, args)
        # Out_l = Z_l Brow_l^T  ((sum d_l') x d_l)
        ooff, osize = excl(zrows[act]*bl.dims[act])
        Out = cp.zeros(max(osize, 1))
        gemm(0, 1, zrows[act], bl.dims[act], bcols[act], Z, zoff, bcols[act], Brow, bbase[act], bcols[act], Out, ooff,
             bl.dims[act])
        pos = np.full(bl.n, -1, dtype=np.int64); pos[act] = np.arange(len(act))
        ok = pos[nl_] >= 0
        BlockCopy(ooff[pos[nl_[ok]]] + zrow[ok]*bl.dims[nl_[ok]], bl.dims[nl_[ok]], st['goff'][nblk[ok]], bl.dims[nlp[ok]],
                  bl.dims[nlp[ok]], bl.dims[nl_[ok]], trans=True)(Out, out)
        if fold:
            self._fill_adjoint(N, st, out, p, 'R')
        return GEnv(N, st, out, 'R')                                  # self._bad is checked once per sweep

    @_timed('rebuild')
    def _gbuild_right(self):
        self._rebuilding = True
        try:
            self._gbuild_right_()
        except BaseException:
            self.R = None                                             # not half built
            raise
        finally:
            self._rebuilding = False

    def _gbuild_right_(self):
        K = self.K
        self.R = [None]*(K+1); self.R[K] = self._grightK()
        for p in range(K-1, 0, -1):
            self.R[p] = self.ggrow_right(self.R[p+1], p)

    # ---------------------------------------------------------------- the two-site operator
    @_timed('layout')
    def _goperator(self, p, th, L, R, buckets=None):
        """Device matvec and diagonal at sites p, p+1 in the row layout, with the conversions from and to the CPU layout
        of theta.  Returns an object with apply(v), diag, to_row(x), to_cpu(v)."""
        return GOperator(self, p, th, L, R, self.buckets if buckets is None else buckets)

    @_timed('theta')
    def _gtheta(self, p):
        return self._theta(p)

    @_timed('split')
    def _split(self, *a, **k):
        return super()._split(*a, **k)

    @_timed('solve')
    def _solve(self, p, L, R, tol, maxit):
        if not isinstance(L, GEnv):
            return super()._solve(p, L, R, tol, maxit)
        th, x = self._gtheta(p)
        op = self._goperator(p, th, L, R)
        E, v, it, rn = davidson_dev(op.apply, op.diag, op.to_row(x), tol=tol, maxit=maxit, maxsub=self.maxsub)
        self._check_dev()
        self._res = max(self._res, rn); self._its = max(self._its, it)
        self._steps.append((int(p), float(E), int(it), float(rn), int(self.bonds[p+1].dims.sum())))
        return th, op.to_cpu(v), E, it

    # ---------------------------------------------------------------- two-site variance on the device
    def _var_right(self):
        if self.R is None or not isinstance(self.R[self.K], GEnv):
            self._gbuild_right()

    def _var_tools(self):
        def residual(p, th, x, L, R):
            op = self._goperator(p, th, L, R)
            y = op.to_cpu(op.apply(op.to_row(x)))
            self._check_dev()
            return y
        return self._gleft0(), self.ggrow_left, residual

    # ---------------------------------------------------------------- White's correction on the device
    @_timed('pert')
    def _delta_rho(self, p, th, sl, phioff, phik, phi, env, to_right):
        if not isinstance(env, GEnv):
            return super()._delta_rho(p, th, sl, phioff, phik, phi, env, to_right)
        mid, c = sl.mid, p+1
        if to_right:
            ptr, ea, eso, esi, ew = self._w_dev(p, 'dst')
            bond, bmid, boff, msz = th.bl, sl.mrow, sl.rowoff, sl.rows
            E = env
        else:
            ptr, ea, eso, esi, ew = self._w_dev(p+1, 'src')
            bond, bmid, boff, msz = th.br, sl.mcol, sl.coloff, sl.cols
            E = self._ket_copy(env)                                     # R as a ket stack of untransposed blocks
        d = bond.dims
        chw = self._channel_weights(c)
        nch = len(chw)
        shift = mid.shift(self.mpo.q[c], -1).astype(np.int64)        # (channel, label) -> label - charge
        outs = np.nonzero(msz > 0)[0]
        doff, dsize = excl(msz[outs]**2)
        D = cp.zeros(max(dsize, 1))
        # Phi side by side per label of the side: Phi_l = [Phi(l, 0) | ... | Phi(l, 3)] (d_l x sum k)
        flat = np.nonzero(bmid >= 0)[0]
        fm = bmid[flat].astype(np.int64)
        has = phioff[fm] >= 0
        flat, fm = flat[has], fm[has]
        fl = flat // 4
        kf = phik[fm]
        phicol_in, CX = group_offsets(fl, kf, bond.n)
        phicol = np.full(4*bond.n, -1, dtype=np.int64); phicol[flat] = phicol_in
        pbase, psize = excl(d*CX)
        phid = cp.asarray(phi)
        Phi = cp.zeros(max(psize, 1))
        if to_right:                                                    # Phi_m rows (l, si) at boff, ld k
            BlockCopy(phioff[fm] + boff[flat]*kf, kf, pbase[fl] + phicol_in, CX[fl], d[fl], kf)(phid, Phi)
        else:                                                           # Phi_m^T (k x columns): transpose
            BlockCopy(phioff[fm] + boff[flat], msz[fm], pbase[fl] + phicol_in, CX[fl], kf, d[fl], trans=True)(phid, Phi)
        # X_l = Estack_l Phi_l
        Es = E.st
        xoff, xsize = excl(Es['srows']*CX)
        X = cp.zeros(max(xsize, 1))
        gemm(0, 0, Es['srows'], CX, d, E.data, Es['base'], d, Phi, pbase, CX, X, xoff, CX)
        # rows of every output label: the flat keys of the side sorted by label (as the CPU kernel)
        allflat = np.nonzero(bmid >= 0)[0]
        blist = allflat[np.argsort(bmid[allflat], kind='stable')]
        bptr = np.searchsorted(bmid[blist], np.arange(mid.n+1))
        # columns: (label q, channel b) with a source label that theta reaches, in chunks of channels
        qq, bb = np.meshgrid(outs, np.arange(nch), indexing='ij')
        src = shift[bb, qq]
        ok = (chw[bb] != 0.0) & (src >= 0)
        ok[ok] = phioff[src[ok]] >= 0
        qq, bb, src = qq[ok], bb[ok], src[ok]
        width = phik[src]
        rows_q = msz[qq]
        cost = np.bincount(bb, weights=(rows_q*width).astype(np.float64), minlength=nch)*8
        chunks, start, acc = [], 0, 0.0
        for b in range(nch):
            if acc > 0 and acc + cost[b] > self.pert_gib*2**30:
                chunks.append((start, b)); start, acc = b, 0.0
            acc += cost[b]
        chunks.append((start, nch))
        zof = np.full(mid.n, -1, dtype=np.int64); zof[outs] = np.arange(len(outs))
        sw = _d(np.sqrt(chw), np.float64)
        dev = _slab((blist, np.int32), (boff[blist], np.int64), (bmid, np.int32))
        for b0, b1 in chunks:                                           # D starts at zero: every chunk adds

            sel = (bb >= b0) & (bb < b1)
            q_, b_, s_, w_ = qq[sel], bb[sel], src[sel], width[sel]
            o = lexsort((b_, zof[q_]), (nch, len(outs))); q_, b_, s_, w_ = q_[o], b_[o], s_[o], w_[o]
            pcol, pcols = group_offsets(zof[q_], w_, len(outs))
            act = np.nonzero(pcols > 0)[0]
            if not len(act):
                continue
            aq = outs[act]
            poff, psz = excl(msz[aq]*pcols[act])
            P = cp.zeros(max(psz, 1))
            cptr = np.searchsorted(zof[q_], np.arange(len(outs)+1))
            t = _slab((poff, np.int64), (pcols[act], np.int64), (bptr[aq], np.int64), (bptr[aq+1], np.int64),
                      (cptr[act], np.int64), (cptr[act+1], np.int64), (b_, np.int32), (s_, np.int32), (pcol, np.int64),
                      (xoff, np.int64), (CX, np.int64), (phicol, np.int64))
            args = (np.int64(psz), np.int32(len(act)), *t[:4], dev[0], dev[1], *t[4:9], sw, dev[2], ptr, ea, eso, esi,
                    ew, np.int32(bond.n), E.dev('inv', np.int32), E.dev('row', np.int64), *t[9:], X, P, self._bad)
            _launch('pert_p', psz, args)
            gemm(0, 1, msz[aq], msz[aq], pcols[act], P, poff, pcols[act], P, poff, pcols[act], D, doff[act], msz[aq],
                 beta=1.0)
        self._check_dev()
        Dh = cp.asnumpy(D)
        n = msz[outs]
        tr = np.zeros(len(outs))
        if len(outs):
            idx = np.repeat(doff, n) + (np.arange(int(n.sum())) - np.repeat(excl(n)[0], n))*(np.repeat(n, n)+1)
            tr = np.add.reduceat(Dh[idx], excl(n)[0])
        return outs.astype(np.int32), doff, Dh, tr

    def _ket_copy(self, R):
        """R (bra stack of transposes) as a ket stack of the untransposed blocks."""
        st = ket_stack(R.lay)
        out = cp.zeros(max(st['size'], 1))
        lay, d, n = R.lay, R.lay.bond.dims, R.lay.bond.n
        blk = R.st['blk']; ket = blk % n; bra = lay.bra[blk].astype(np.int64)
        BlockCopy(R.st['goff'][blk], d[bra], st['goff'][blk], d[ket], d[ket], d[bra], trans=True)(R.data, out)
        return GEnv(lay, st, out, 'L')

    # ---------------------------------------------------------------- sweep
    def sweep(self, M, cut=1e-14, tol=1e-10, maxit=400, noise=0.0, alpha=0.0):
        """QCDMRG.sweep on the device.  Every environment is dropped once the sweep has used it (R[p+2] after the solve
        of the left-to-right half, L[p] at the end of a step of the right-to-left half; L[K-1] is not built), so at most
        one environment per cut is alive; at the end the cached free blocks of cupy's pool go back to the device
        (release_pool).  On an exception the right environments are dropped (rebuilt by the next sweep); if a split of
        the sweep had already changed the MPS, its center is somewhere in the chain (mixed canonical), so center = None
        and the next sweep first calls canonicalize() (printed, and kept in self.notes).  _split writes bonds, lays and
        T together at its end, so an exception never leaves them half updated."""
        K = self.K
        if self.center is None:
            note = 'QCDMRGGPU.sweep: the last sweep was interrupted after a split; canonicalize() before this one'
            print(note, flush=True)
            self.notes = getattr(self, 'notes', []) + [note]
            self.canonicalize()
        assert self.center == 0
        self.dev_used_hw = self.need_hw = 0
        if self.R is None or not isinstance(self.R[K], GEnv):
            self._gbuild_right()
        self._check_right()
        self.mem_sample()
        nsplit = 0
        try:
            L = [None]*(K+1); L[0] = self._gleft0()
            Es, disc = [], 0.0
            self._res, self._its = 0.0, 0
            self._steps = []
            self._diag = []
            self._discs = []
            for p in range(K-1):
                self.where = ('right', p, 'solve')
                th, v, E, _ = self._solve(p, L[p], self.R[p+2], tol, maxit)
                self.R[p+2] = None
                self.mem_sample()
                self.where = ('right', p, 'split')
                disc = max(disc, self._split(p, th, v, M, cut, True, noise, alpha, L[p]))
                nsplit += 1
                self.mem_sample()
                if p < K-2:
                    self.where = ('right', p, 'env')
                    L[p+1] = self.ggrow_left(L[p], p)
                Es.append(E)
            self.R = [None]*(K+1); self.R[K] = self._grightK()
            for p in range(K-2, -1, -1):
                self.where = ('left', p, 'solve')
                th, v, E, _ = self._solve(p, L[p], self.R[p+2], tol, maxit)
                self.mem_sample()
                self.where = ('left', p, 'split')
                disc = max(disc, self._split(p, th, v, M, cut, False, noise, alpha, self.R[p+2]))
                nsplit += 1
                self.mem_sample()
                self.where = ('left', p, 'env')
                self.R[p+1] = self.ggrow_right(self.R[p+2], p+1)
                L[p] = None
                Es.append(E)
            self.where = ('end', K, 'check')
            self._check_dev()                                         # the environment kernels of the sweep
        except BaseException:
            self.R = None
            if nsplit:
                self.center = None                                    # mixed canonical: canonicalize() before reuse
            raise
        self.where = None
        self.mem_sample()
        del L, th, v
        self.release_pool()
        self.center = 0
        self.disc_sum = float(sum(self._discs[K-1:]))
        return Es[-1], disc, Es


class GOperator:
    """The two-site effective Hamiltonian of sites p, p+1 on the device (row layout), with G buckets of left labels."""

    def __init__(self, eng, p, th, L, R, buckets):
        self.eng, self.p, self.th = eng, p, th
        bl, br = th.bl, th.br
        self.L, self.R = L, R
        t = np.nonzero(th.off >= 0)[0]
        l, r = t // 16, th.right[t].astype(np.int64)
        cols = th.cols[t]
        colin, Cl = group_offsets(l, cols, bl.n)
        rowbase, self.n = excl(bl.dims*Cl)
        th_coloff = np.full(16*bl.n, -1, dtype=np.int64); th_coloff[t] = colin
        self.t, self.rowoff, self.Cl, self.rowbase = t, rowbase[l] + colin, Cl, rowbase
        self.cpu_off, self.cols, self.rows = th.off[t], cols, bl.dims[l]
        # Ycol: per right label, the blocks sorted by (l', pair)
        o = lexsort((r,), (br.n,))                                     # t is ascending already
        to, ro = t[o], r[o]
        crow, crows = group_offsets(ro, bl.dims[to // 16], br.n)
        colbase, ysize = excl(crows*br.dims)
        ycol = np.zeros(len(t), dtype=np.int64); ycol[o] = colbase[ro] + crow*br.dims[ro]
        self.Y = cp.zeros(max(ysize, 1))
        self.back = BlockCopy(ycol, br.dims[r], self.rowoff, Cl[l], bl.dims[l], cols)       # Ycol -> row layout
        Ls, Rs = L.st, R.st
        hf = eng._heff_dev(p); gof, nb = eng._gof_dev(p)
        # buckets of left labels: contiguous ranges with balanced rows
        if buckets is None:
            xbytes = float(np.sum(Ls['srows']*Cl))*8
            buckets = max(1, int(np.ceil(2*xbytes/(eng.ws_gib*2**30))))
        G = max(1, min(int(buckets), bl.n))
        cum = np.cumsum(bl.dims)
        bounds = np.concatenate([[0], np.searchsorted(cum, cum[-1]*np.arange(1, G)/G, side='right'), [bl.n]]) if bl.n else np.zeros(2, np.int64)
        bounds = np.maximum.accumulate(np.minimum(bounds, bl.n))
        self.G = G
        # the blocks of the L stacks (sorted by (l, l', a)) with their rows
        Lblk_l, Lblk_lp = Ls['l'], Ls['lp']
        Lrowin = Ls['row'][Ls['blk']]
        self.stages = []
        Rsrows = Rs['srows']
        dCl, dright, dcoloff = _slab((Cl, np.int64), (th.right, np.int32), (th_coloff, np.int64))     # shared by the stages
        Rcolstart, _ = excl(Rsrows)
        if 'col_cb' not in R._dev:                                      # the block of every column of the R stacks
            R._dev['col_cb'] = _d(np.repeat(np.arange(len(Rs['blk']), dtype=np.int32), br.dims[Rs['r']]))
        for g in range(G):
            lo, hi = int(bounds[g]), int(bounds[g+1])
            if hi <= lo:
                continue
            inb = (Lblk_lp >= lo) & (Lblk_lp < hi)
            r0 = np.zeros(bl.n, dtype=np.int64); r1 = np.zeros(bl.n, dtype=np.int64)
            if inb.any():
                big = np.iinfo(np.int64).max
                r0f = np.full(bl.n, big, dtype=np.int64)
                np.minimum.at(r0f, Lblk_l[inb], Lrowin[inb])
                np.maximum.at(r1, Lblk_l[inb], Lrowin[inb] + bl.dims[Lblk_lp[inb]])
                r0 = np.where(r0f == big, 0, r0f)
            xr = r1 - r0
            xoff, xsize = excl(xr*Cl)
            # Ycol rows of the bucket for every right label
            tb = (to // 16 >= lo) & (to // 16 < hi)
            tg, rg = to[tb], ro[tb]
            rcount = np.bincount(rg, weights=bl.dims[tg // 16], minlength=br.n).astype(np.int64)
            rstart = np.zeros(br.n, dtype=np.int64)
            if len(tg):
                big = np.iinfo(np.int64).max
                rs = np.full(br.n, big, dtype=np.int64); np.minimum.at(rs, rg, crow[tb]); rstart = np.where(rs == big, 0, rs)
            act = np.nonzero((rcount > 0) & (Rsrows > 0))[0]
            xuoff, xusize = excl(rcount[act]*Rsrows[act])
            rptr = np.searchsorted(rg, np.arange(br.n+1))
            stage = dict(lo=lo, hi=hi, r0=r0, xr=xr, xoff=xoff, xsize=xsize, act=act, xuoff=xuoff, xusize=xusize,
                         rcount=rcount, rstart=rstart)
            # the rows of XU of the bucket: row block (theta block tg, from row rb_row of XU_r') and row inside it
            kof = np.full(br.n, -1, dtype=np.int64); kof[act] = np.arange(len(act))
            rbk = kof[rg]; live = np.nonzero(rbk >= 0)[0]
            rbrows = bl.dims[tg[live] // 16]
            rstart_, nrows = excl(rbrows)
            row_rb = np.repeat(live, rbrows); row_i = np.arange(nrows) - np.repeat(rstart_, rbrows)
            t_ = _slab((row_rb, np.int32), (row_i, np.int32), (rbk, np.int32), (tg, np.int32),
                       (crow[tb] - rstart[rg], np.int64), (xuoff, np.int64), (Rsrows[act], np.int64),
                       (Rcolstart[act], np.int64), (r0, np.int64), (xoff, np.int64))
            stage['nrows'] = nrows
            stage['w2'] = (*t_[:8], R._dev['col_cb'], R.dev('b', np.int32), R.dev('r', np.int32), R.dev('rowin', np.int64),
                           gof, nb, hf[2], hf[3], hf[4], hf[5], np.int32(bl.n), L.dev('inv', np.int32),
                           L.dev('row', np.int64), *t_[8:], dCl, dright, dcoloff)
            self.stages.append(stage)
        self.wsize = max([s['xsize'] for s in self.stages] + [1]), max([s['xusize'] for s in self.stages] + [1])
        self.X = cp.zeros(self.wsize[0]); self.XU = cp.zeros(self.wsize[1])
        self.colbase = colbase
        # the products of every stage as fixed plans: L, R, X, XU, Y and the input buffer V never move
        self.V = cp.zeros(max(self.n, 1))
        for s in self.stages:
            act = s['act']
            ls = np.nonzero(s['xr'] > 0)[0]
            s['g1'] = GemmPlan(0, 0, s['xr'][ls], self.Cl[ls], bl.dims[ls], self.L.data, Ls['base'][ls] + s['r0'][ls]*bl.dims[ls],
                               bl.dims[ls], self.V, self.rowbase[ls], self.Cl[ls], self.X, s['xoff'][ls], self.Cl[ls])
            s['w2args'] = tuple(s['w2']) + (self.X, self.XU, eng._bad)
            s['g3'] = GemmPlan(0, 0, s['rcount'][act], br.dims[act], Rs['srows'][act], self.XU, s['xuoff'], Rs['srows'][act],
                               self.R.data, Rs['base'][act], br.dims[act], self.Y, self.colbase[act] + s['rstart'][act]*br.dims[act],
                               br.dims[act])
        # diagonal
        self.diag = cp.zeros(max(self.n, 1))
        if self.n:
            t_ = _slab((rowbase, np.int64), (bl.dims, np.int64), (br.dims, np.int64), (th.cols, np.int64))
            args = (np.int64(self.n), np.int32(bl.n), np.int32(br.n), t_[0], dCl, t_[1], t_[2], dright, dcoloff, t_[3], *hf, L.dev('inv', np.int32), L.dev('row', np.int64), L.dev('base', np.int64),
                    L.data, R.dev('inv', np.int32), R.dev('row', np.int64), R.dev('base', np.int64), R.data, self.diag)
            _launch('heff_diag', self.n, args)
        self.diag = self.diag[:self.n]
        self._bad = eng._bad

    @_timed('matvec')
    def apply(self, v):
        self.V[:self.n] = v
        self.Y.fill(0.0)
        for s in self.stages:
            s['g1']()
            if s['nrows']:
                _kernel('w2_rows')((int(s['nrows']),), (W2_THREADS,), s['w2args'])
            s['g3']()
        y = cp.zeros(max(self.n, 1))
        self.back(self.Y, y)
        return y[:self.n]

    @_timed('transfer')
    def to_row(self, x):
        out = np.zeros(max(self.n, 1))
        copy_blocks(self.eng.lib, np.ascontiguousarray(x), out, self.cpu_off, self.cols, self.rowoff, self.Cl[self.t // 16],
                    self.rows, self.cols)
        return cp.asarray(out[:self.n])

    @_timed('transfer')
    def to_cpu(self, v):
        h = np.ascontiguousarray(cp.asnumpy(v))
        out = np.zeros(self.th.size)
        copy_blocks(self.eng.lib, h, out, self.rowoff, self.Cl[self.t // 16], self.cpu_off, self.cols, self.rows, self.cols)
        return out


def davidson_dev(apply, diag, x0, tol=1e-10, maxit=400, maxsub=24, keep=4, dense_below=64):
    """edc.qcdmrg.engine.davidson with the vectors on the device (cupy); the small projected problem on the host.  The
    projected matrix V AV^T is kept on the host and extended by one row and one column per new vector (recomputed only
    after a restart), so it agrees with the full product to rounding, not bitwise."""
    n = x0.size
    if n <= dense_below:
        H = cp.empty((n, n))
        for i in range(n):
            e = cp.zeros(n); e[i] = 1.0; H[:, i] = apply(e)
        Hh = cp.asnumpy(H)
        w, v = np.linalg.eigh(0.5*(Hh+Hh.T))
        return float(w[0]), cp.asarray(v[:, 0].copy()), 0, 0.0
    V = cp.empty((maxsub, n)); AV = cp.empty((maxsub, n))
    Hp = np.zeros((maxsub, maxsub))                                  # Hp[i, j] = V[i] . AV[j]
    nx = float(cp.linalg.norm(x0))
    x = x0/nx if nx > 0 else cp.asarray(np.random.default_rng(0).standard_normal(n))
    x = x/cp.linalg.norm(x)
    V[0] = x; AV[0] = apply(x); k = 1

    def extend(j):
        c = cp.stack([V[:j+1] @ AV[j], AV[:j+1] @ V[j]]).get()
        Hp[:j+1, j] = c[0]; Hp[j, :j+1] = c[1]

    extend(0)
    theta, u = 0.0, x
    rn = np.inf
    for it in range(1, maxit+1):
        Hs = Hp[:k, :k]; Hs = 0.5*(Hs+Hs.T)
        w, y = np.linalg.eigh(Hs)
        theta = float(w[0]); y0 = cp.asarray(y[:, 0])
        u = y0 @ V[:k]; Au = y0 @ AV[:k]
        r = Au - theta*u; rnd = cp.linalg.norm(r)                     # fetched below with the correction norms
        if k == maxsub:
            m = min(keep, k); ym = cp.asarray(y[:, :m].T.copy())
            V[:m] = ym @ V[:k]; AV[:m] = ym @ AV[:k]; k = m
            Hp[:m, :m] = (V[:m] @ AV[:m].T).get()
        d = diag - theta
        small = cp.abs(d) < 1e-12
        d = cp.where(small, cp.where(d >= 0, 1e-12, -1e-12), d)
        t = r/d
        nrd = cp.linalg.norm(t)
        for _ in range(2):
            t -= V[:k].T @ (V[:k] @ t)
        nt, nrd, rn = (float(z) for z in cp.stack([cp.linalg.norm(t), nrd, rnd]).get())
        if rn < tol:
            return theta, u/cp.linalg.norm(u), it, rn
        if nt < 1e-12*max(1.0, nrd):
            t = r.copy()
            for _ in range(2):
                t -= V[:k].T @ (V[:k] @ t)
            nt = float(cp.linalg.norm(t))
            if nt < 1e-14:
                return theta, u/cp.linalg.norm(u), it, rn
        V[k] = t/nt; AV[k] = apply(V[k]); extend(k); k += 1
    return theta, u/cp.linalg.norm(u), maxit, rn
