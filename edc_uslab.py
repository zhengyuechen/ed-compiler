#!/usr/bin/env python3
"""Slab stacks in label chunks (YC8 merged layers at D = 1476 on one H100).

The slab moves of the layer engine (edc_dmrg_gpu sl_build / sr_build) write the stack of operator-moved blocks of
EVERY label at once: S^L is (W_i x C_i) per left label i, S^R is (R_j x W_j) per right label j.  For merged YC8 layers
that stack is about 9 parameter vectors (31.6 GB at D = 1238, about 48 GB at D = 1476), and the environment growth of the
merged background needed one block of 48.6 GB.  Every consumer of a slab reads it label by label (one product per
label: GL_i S^L_i, S^R_j GR_j, ...), so the stack can be built and used in label ranges [i0, i1) whose blocks fit in a
fixed buffer.  The arithmetic of every block is unchanged (same kernel body, same products), so chunked and unchunked
results agree to the last bit.

    ranges(off_h, cap)                       label ranges [(i0, i1, base, total)] with total = off_h[i1] - off_h[i0] <= cap
                                             (a single label larger than cap gets a range of its own; the caller sizes the buffer)
    sl_range(T, M, out, table, i0, i1)       S^L of labels i0 .. i1-1 into out[:total] (T: edc_dmrg_gpu2.PlanDev or a product)
    sr_range(T, U, out, table, j0, j1)       S^R of labels j0 .. j1-1
    grow_left(model, tables, r, p, Md, LH, GL, buf)   edc_dmrg_gpu2.grow_left_dev with S^L, S^R built range by range in buf
    grow_right(model, tables, r, p, Md, RH, GR, buf)  edc_dmrg_gpu2.grow_right_dev likewise"""
import numpy as np
import cupy as cp

BLOCK = 256
_SRC = r'''
typedef long long i64;
__device__ inline int upper(const i64* a, int n, i64 x) { int lo = 0, hi = n; while (hi - lo > 1) { int m = (lo + hi) >> 1; if (a[m] <= x) lo = m; else hi = m; } return lo; }
__device__ inline int upper32(const int* a, int n, int x) { int lo = 0, hi = n; while (hi - lo > 1) { int m = (lo + hi) >> 1; if (a[m] <= x) lo = m; else hi = m; } return lo; }
/* edc_dmrg_gpu sl_build for the slab numbers base .. base + total - 1 of the full stack, written to SL[0 .. total-1] */
extern "C" __global__ void sl_range(const double* M, double* SL, i64 total, i64 base, int nL, int S, int NT, const i64* SLoff, const int* C, const int* DL,
    const int* srcL, const int* wstL, const int* cst, const int* cum, const i64* Moff, const int* ptr, const int* ein, const double* ev) {
  i64 y = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (y >= total) return; i64 x = y + base;
  int i = upper(SLoff, nL, x); i64 loc = x - SLoff[i]; int Ci = C[i]; int r = (int)(loc / Ci), c = (int)(loc % Ci);
  int t = -1, a = 0, is = -1;
  for (int tt = 0; tt < NT; tt++) { int s_ = srcL[i*NT+tt]; if (s_ < 0) continue; int w0 = wstL[i*NT+tt];
    if (r >= w0 && r < w0 + DL[s_]) { t = tt; a = r - w0; is = s_; break; } }
  if (t < 0) { SL[y] = 0.0; return; }
  const int* cu = cum + (i64)i*S; int sp = upper32(cu, S, c); int b = c - cu[sp];
  const double* Ms = M + Moff[is] + (i64)a*C[is]; double acc = 0.0;
  for (int e = ptr[t*S+sp]; e < ptr[t*S+sp+1]; e++) { int cs = cst[is*S + ein[e]]; if (cs >= 0) acc += ev[e]*Ms[cs + b]; }
  SL[y] = acc;
}
/* edc_dmrg_gpu sr_build likewise */
extern "C" __global__ void sr_range(const double* U, double* SR, i64 total, i64 base, int nR, int S, int NT, const i64* SRoff, const int* WR, const int* DR,
    const int* srcR, const int* wstR, const int* rst, const int* cum, const i64* Uoff, const int* ptr, const int* ein, const double* ev) {
  i64 y = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (y >= total) return; i64 x = y + base;
  int j = upper(SRoff, nR, x); i64 loc = x - SRoff[j]; int W = WR[j]; int r = (int)(loc / W), w = (int)(loc % W);
  int t = -1, b = 0, js = -1;
  for (int tt = 0; tt < NT; tt++) { int s_ = srcR[j*NT+tt]; if (s_ < 0) continue; int w0 = wstR[j*NT+tt];
    if (w >= w0 && w < w0 + DR[s_]) { t = tt; b = w - w0; js = s_; break; } }
  if (t < 0) { SR[y] = 0.0; return; }
  const int* cu = cum + (i64)j*S; int sp = upper32(cu, S, r); int a = r - cu[sp];
  const double* Us = U + Uoff[js]; int Djs = DR[js]; double acc = 0.0;
  for (int e = ptr[t*S+sp]; e < ptr[t*S+sp+1]; e++) { int rs = rst[js*S + ein[e]]; if (rs >= 0) acc += ev[e]*Us[(i64)(rs + a)*Djs + b]; }
  SR[y] = acc;
}
'''
_mod = None


def _kernel(name):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=_SRC, options=('-std=c++14',))
    return _mod.get_function(name)


def _launch(name, total, args):
    if total > 0:
        _kernel(name)(((int(total) + BLOCK - 1)//BLOCK,), (BLOCK,), args)


def ranges(off_h, cap):
    """Consecutive label ranges whose slab blocks (offsets off_h, host) fit in cap numbers; a label larger than cap alone."""
    off_h = np.asarray(off_h, dtype=np.int64); n = len(off_h) - 1; out = []; i0 = 0
    while i0 < n:
        i1 = i0 + 1
        while i1 < n and off_h[i1+1] - off_h[i0] <= cap:
            i1 += 1
        out.append((i0, i1, int(off_h[i0]), int(off_h[i1] - off_h[i0]))); i0 = i1
    return out


def largest(off_h):
    off_h = np.asarray(off_h, dtype=np.int64); return int(np.diff(off_h).max()) if len(off_h) > 1 else 0


def sl_range(T, M, out, table, i0, i1):
    base = int(T.SLoff_h[i0]); total = int(T.SLoff_h[i1]) - base; ptr, ein, ev = table; i32, i64 = np.int32, np.int64
    _launch('sl_range', total, (M, out, i64(total), i64(base), i32(T.nL), i32(T.S), i32(T.NTL), T.SLoff, T.C, T.DL, T.srcL, T.wstL, T.cst, T.cumc, T.Moff, ptr, ein, ev))
    return out[:max(1, total)]


def sr_range(T, U, out, table, j0, j1):
    base = int(T.SRoff_h[j0]); total = int(T.SRoff_h[j1]) - base; ptr, ein, ev = table; i32, i64 = np.int32, np.int64
    _launch('sr_range', total, (U, out, i64(total), i64(base), i32(T.nR), i32(T.S), i32(T.NTR), T.SRoff, T.WRg, T.DR, T.srcR, T.wstR, T.rst, T.cumr, T.Uoff, ptr, ein, ev))
    return out[:max(1, total)]


def grow_left(model, tables, r, p, Md, LH, GL, buf):
    """edc_dmrg_gpu2.grow_left_dev with the slabs built label range by label range in buf (cupy array; its size is the cap)."""
    import edc_dmrg_gpu2 as e2
    assert p.c.NTH == 0 and np.array_equal(p.WRp, p.WR), 'couplings two layers apart: not in the GPU back end'
    T = e2.PlanDev(p); n = p.size; phi = cp.zeros(n); hasL = model.site_ls[r] >= 0 and r > 0; hasR = model.site_rs[r] >= 0 and r < model.n-1; cap = buf.size
    for i0, i1, base, tot in (ranges(T.SLoff_h, cap) if hasL else [(0, p.nL, 0, 0)]):
        if hasL:
            assert tot <= cap, 'a single label is larger than the slab buffer'
            sl_range(T, Md, buf, tables.L[model.site_ls[r]], i0, i1)
        for i in range(i0, i1):
            Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
            if not (Di and Ci):
                continue
            a, b = int(p.Moff[i]), int(p.Moff[i+1]); Mi = Md[a:b].reshape(Di, Ci); out = phi[a:b].reshape(Di, Ci)
            if r > 0:
                cp.matmul(LH[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(Di, Di), Mi, out=out)
            if W and hasL:
                s0 = int(T.SLoff_h[i]) - base; out += GL[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(Di, W) @ buf[s0:s0+W*Ci].reshape(W, Ci)
    U = T.m2u(Md); pU = T.m2u(phi); T.hr_add(U, pU, tables.H[model.site_kind[r]]); del phi
    LHn = cp.zeros(max(1, int(p.RHoff[-1]))); GLn = cp.zeros(max(1, int(p.GLoffR[-1]))); sc = e2._scaled(model)[1][model.site_rs[r]] if hasR else None
    for j0, j1, base, tot in (ranges(T.SRoff_h, cap) if hasR else [(0, p.nR, 0, 0)]):
        if hasR:
            assert tot <= cap, 'a single label is larger than the slab buffer'
            sr_range(T, U, buf, sc, j0, j1)
        for j in range(j0, j1):
            Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
            if not (Dj and Rj):
                continue
            a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); Uj = U[a:b].reshape(Rj, Dj); H = Uj.T @ pU[a:b].reshape(Rj, Dj)
            LHn[int(p.RHoff[j]):int(p.RHoff[j+1])] = (0.5*(H + H.T)).ravel()
            if W and hasR:
                s0 = int(T.SRoff_h[j]) - base; GLn[int(p.GLoffR[j]):int(p.GLoffR[j+1])] = (Uj.T @ buf[s0:s0+Rj*W].reshape(Rj, W)).ravel()
    return LHn, GLn


def grow_right(model, tables, r, p, Md, RH, GR, buf):
    """edc_dmrg_gpu2.grow_right_dev with the slabs built label range by label range in buf."""
    import edc_dmrg_gpu2 as e2
    assert p.c.NTH == 0 and np.array_equal(p.WLq, p.WL), 'couplings two layers apart: not in the GPU back end'
    T = e2.PlanDev(p); n = p.size; U = T.m2u(Md); oU = cp.zeros(n); hasL = model.site_ls[r] >= 0 and r > 0; hasR = model.site_rs[r] >= 0 and r < model.n-1; cap = buf.size
    for j0, j1, base, tot in (ranges(T.SRoff_h, cap) if hasR else [(0, p.nR, 0, 0)]):
        if hasR:
            assert tot <= cap, 'a single label is larger than the slab buffer'
            sr_range(T, U, buf, tables.R[model.site_rs[r]], j0, j1)
        for j in range(j0, j1):
            Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
            if not (Dj and Rj):
                continue
            a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); Uj = U[a:b].reshape(Rj, Dj); out = oU[a:b].reshape(Rj, Dj)
            if r < model.n-1:
                cp.matmul(Uj, RH[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(Dj, Dj), out=out)
            if W and hasR:
                s0 = int(T.SRoff_h[j]) - base; out += buf[s0:s0+Rj*W].reshape(Rj, W) @ GR[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, Dj)
    T.hr_add(U, oU, tables.H[model.site_kind[r]]); phi = cp.zeros(n); T.u2m_add(oU, phi); del oU, U
    RHn = cp.zeros(max(1, int(p.LHoff[-1]))); GRn = cp.zeros(max(1, int(p.GRoffL[-1]))); sc = e2._scaled(model)[0][model.site_ls[r]] if hasL else None
    for i0, i1, base, tot in (ranges(T.SLoff_h, cap) if hasL else [(0, p.nL, 0, 0)]):
        if hasL:
            assert tot <= cap, 'a single label is larger than the slab buffer'
            sl_range(T, Md, buf, sc, i0, i1)
        for i in range(i0, i1):
            Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
            if not (Di and Ci):
                continue
            a, b = int(p.Moff[i]), int(p.Moff[i+1]); Mi = Md[a:b].reshape(Di, Ci); H = phi[a:b].reshape(Di, Ci) @ Mi.T
            RHn[int(p.LHoff[i]):int(p.LHoff[i+1])] = (0.5*(H + H.T)).ravel()
            if W and hasL:
                s0 = int(T.SLoff_h[i]) - base; GRn[int(p.GRoffL[i]):int(p.GRoffL[i+1])] = (buf[s0:s0+W*Ci].reshape(W, Ci) @ Mi.T).ravel()
    return RHn, GRn
