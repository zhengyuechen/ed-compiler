#!/usr/bin/env python3
"""Opt-in single-slab lookup experiment; no engine defaults or move kernels change.

Tables are rebuilt from the host plan per Product, never from a vector;
there is no caching across solves. Host build time is reported separately
under eng.prof['lut_build']; device transfers remain under 'upload'.
The LUTDev opt-in builds the same tables on device; its small metadata uploads
and synchronised table kernels are all charged to 'lut_build'.
Layout:
  SL: per slab row int32 (t, is), int64 source-row base Moff[is]+a*C[is];
      per column int32 (sp, b).
  SR: per slab row int32 (sp, a); per column int32 (t, js, b, DR[js]),
      int64 source-label base Uoff[js].
  Both: per 256-column tile int64 (output base, global row, global column,
      valid width). One CUDA block writes one tile of one label's slab row.
The tile table removes label searches AND variable 64-bit division, rather
than retaining those operations to address otherwise compact row/column LUTs.
Adjacent threads still write adjacent outputs. This is a measurement candidate,
not a claim that extra table traffic is faster. Partial tiles have idle lanes.

Extra device bytes = 32*T_L + 16*sum(WL) + 8*sum(C)
                   + 32*T_R + 8*sum(R) + 24*sum(WR),
where T_L=sum_i WL[i]*ceil(C[i]/256), T_R=sum_j R[j]*ceil(WR[j]/256).
Only present sides are allocated. An empty present slab gets a single dummy
row/column/tile to write its inherited one-element allocation as zero. No
per-output table or reordered CSR list is stored. Offsets, table indices and
source bases are int64; local dimensions, states and CSR indices retain the
original int32 representation. lut_bytes reports actual allocation bytes.
These cp allocations are automatically included in the inherited memory-pool
peak accounting; lut_table_peak_bytes additionally reports the largest Product
table allocation (not added again to the pool peak).

The accumulation statements, e order, cst/rst tests and compiler options match
the original kernels. Every valid output is written, including unmatched rows.
apply delegates the entire nine-stage operation to the original ProductG (or
its original ungrouped fallback), with a scoped launch substitution restored
in finally. Like the existing solve class swaps, this is not thread-safe.
Moves occur outside that scope and continue to launch the original kernels.
"""
import time

import numpy as np
import cupy as cp
import edc_dmrg_gpu as eg
import edc_dmrg_gpu3g as e3g
from edc_dmrg_gpu3gr import DMRGGPU3gr
from edc_dmrg_gpu3g1slab import ProductG1slab, DMRGGPU3g1slab


_SRC = r'''
typedef long long i64;
// upper_bound(prefix, q) - 1, including repeated offsets for empty labels.
__device__ int lut_label(const i64* prefix, int n, i64 q) {
  int lo = 0, hi = n;
  while (lo < hi) { int mid = lo + (hi-lo)/2;
    if (prefix[mid] <= q) lo = mid+1; else hi = mid;
  }
  return lo-1;
}
extern "C" __global__ void lut_tiles(i64 total, int n, const i64* tp,
    const i64* rp, const i64* cp, const i64* op, const i64* widths, i64* tiles) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int i = lut_label(tp, n, x); i64 w = widths[i], nt = (w+255)/256;
  i64 row = (x-tp[i])/nt, col = ((x-tp[i])%nt)*256;
  tiles[4*x] = op[i] + row*w + col; tiles[4*x+1] = rp[i]+row;
  tiles[4*x+2] = cp[i]+col; tiles[4*x+3] = w-col < 256 ? w-col : 256;
}
// Used once for rows and once for columns. Terms are scanned in original order;
// segment prefixes use upper_bound, not lower_bound (zero widths matter).
extern "C" __global__ void lut_records(i64 total, int n, const i64* prefix,
    int terms, int stride, int left, int nt, const int* src, const int* wst,
    const int* dims, const int* C, const i64* source_off,
    const i64* seg_off, const i64* seg_cum, int* records, i64* bases) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  int i = lut_label(prefix, n, x); i64 q = x-prefix[i];
  if (terms) {
    for (int k = 0; k < stride; k++) records[stride*x+k] = -1;
    bases[x] = 0;
    for (int t = 0; t < nt; t++) {
      int s = src[(i64)i*nt+t]; if (s < 0) continue;
      i64 lo = wst[(i64)i*nt+t]; int dim = dims[s];
      if (q >= lo && q < lo+dim) {
        records[stride*x] = t; records[stride*x+1] = s;
        if (!left) { records[stride*x+2] = (int)(q-lo); records[stride*x+3] = dim; }
        bases[x] = source_off[s] + (left ? (q-lo)*(i64)C[s] : 0);
        break;
      }
    }
  } else {
    i64 begin = seg_off[i], lo = begin, hi = seg_off[i+1];
    while (lo < hi) { i64 mid = lo+(hi-lo)/2;
      if (seg_cum[mid] <= q) lo = mid+1; else hi = mid;
    }
    i64 sp = lo-1;
    records[2*x] = (int)(sp-begin); records[2*x+1] = (int)(q-seg_cum[sp]);
  }
}
extern "C" __global__ void sl_build_lut(const double* M, double* SL, i64 total, int S,
    const i64* tiles, const int* rows, const i64* bases, const int* cols,
    const int* cst, const int* ptr, const int* ein, const double* ev) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  const i64* tile = tiles + (x >> 8)*4; int lane = (int)(x & 255);
  if (lane >= tile[3]) return;
  i64 r = tile[1], c = tile[2] + lane, out = tile[0] + lane;
  int t = rows[2*r], is = rows[2*r+1];
  if (t < 0) { SL[out] = 0.0; return; }
  int sp = cols[2*c], b = cols[2*c+1];
  const double* Ms = M + bases[r]; double acc = 0.0;
  for (int e = ptr[t*S+sp]; e < ptr[t*S+sp+1]; e++) { int cs = cst[is*S + ein[e]]; if (cs >= 0) acc += ev[e]*Ms[cs + b]; }
  SL[out] = acc;
}
extern "C" __global__ void sr_build_lut(const double* U, double* SR, i64 total, int S,
    const i64* tiles, const int* rows, const int* cols, const i64* bases,
    const int* rst, const int* ptr, const int* ein, const double* ev) {
  i64 x = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (x >= total) return;
  const i64* tile = tiles + (x >> 8)*4; int lane = (int)(x & 255);
  if (lane >= tile[3]) return;
  i64 r = tile[1], c = tile[2] + lane, out = tile[0] + lane;
  int t = cols[4*c], js = cols[4*c+1], b = cols[4*c+2], Djs = cols[4*c+3];
  if (t < 0) { SR[out] = 0.0; return; }
  int sp = rows[2*r], a = rows[2*r+1];
  const double* Us = U + bases[c]; double acc = 0.0;
  for (int e = ptr[t*S+sp]; e < ptr[t*S+sp+1]; e++) { int rs = rst[js*S + ein[e]]; if (rs >= 0) acc += ev[e]*Us[(i64)(rs + a)*Djs + b]; }
  SR[out] = acc;
}
'''
_mod = None
BLOCK = 256  # Must match the tile width and shifts in the kernels.


def _launch(name, total, args):
    global _mod
    if total > 0:
        if _mod is None:
            _mod = cp.RawModule(code=_SRC, options=('-std=c++14',))
        _mod.get_function(name)(((int(total) + BLOCK - 1)//BLOCK,), (BLOCK,), args)


def _segments(widths):
    """Original upper32 semantics, including repeated cumulative offsets."""
    cum = np.cumsum(widths, dtype=np.int64) - widths
    pos = np.arange(int(np.sum(widths)), dtype=np.int64)
    sp = np.searchsorted(cum, pos, side='right') - 1
    return np.column_stack((sp, pos - cum[sp])).astype(np.int32)


def _terms(count, src, wst, dims):
    """First matching term wins, exactly as the original NT loop."""
    info = np.full((count, 4), -1, dtype=np.int32)
    pos = np.arange(count, dtype=np.int64)
    for t, source in enumerate(src):
        source = int(source)
        if source < 0:
            continue
        lo = int(wst[t]); dim = int(dims[source])
        unset = (info[:, 0] < 0) & (pos >= lo) & (pos < lo + dim)
        info[unset, 0] = t
        info[unset, 1] = source
        info[unset, 2] = pos[unset] - lo
        info[unset, 3] = dim
    return info


def _tables(p, left):
    """Vectorised host planning, in kernel argument order; no device upload."""
    heights, widths = (p.WL, p.C) if left else (p.R, p.WR)
    dims = p.DL if left else p.DR
    src, wst = (p.srcL, p.wstL) if left else (p.srcR, p.wstR)
    src = np.asarray(src).reshape(len(heights), -1)
    wst = np.asarray(wst).reshape(src.shape)
    row_parts, col_parts, base_parts, tiles = [], [], [], []
    ro = co = out = 0
    for i, (height, width) in enumerate(zip(heights, widths)):
        height, width = int(height), int(width)
        term = _terms(height if left else width, src[i], wst[i], dims)
        bases = np.zeros(len(term), dtype=np.int64)
        good = term[:, 0] >= 0
        sources = term[good, 1]
        if left:
            bases[good] = p.Moff[sources] + term[good, 2].astype(np.int64)*p.C[sources]
            row_parts.append(term[:, :2].copy())
            col_parts.append(_segments(p.cw[i]))
        else:
            bases[good] = p.Uoff[sources]
            row_parts.append(_segments(p.rh[i]))
            col_parts.append(term)
        base_parts.append(bases)
        row = np.repeat(np.arange(height, dtype=np.int64), (width + BLOCK - 1)//BLOCK)
        col = np.tile(np.arange(0, width, BLOCK, dtype=np.int64), height)
        tile = np.empty((row.size, 4), dtype=np.int64)
        tile[:, 0] = out + row*width + col
        tile[:, 1] = ro + row
        tile[:, 2] = co + col
        tile[:, 3] = np.minimum(BLOCK, width - col)
        tiles.append(tile)
        ro += height; co += width; out += height*width
    rows = np.concatenate(row_parts) if row_parts else np.empty((0, 2), np.int32)
    cols = np.concatenate(col_parts) if col_parts else np.empty((0, 2 if left else 4), np.int32)
    bases = np.concatenate(base_parts) if base_parts else np.empty(0, np.int64)
    tiles = np.concatenate(tiles) if tiles else np.empty((0, 4), np.int64)
    if not len(tiles):
        tiles = np.asarray([(0, 0, 0, 1)], np.int64)
        rows = np.full((1, 2), -1, np.int32)
        cols = np.full((1, 2 if left else 4), -1, np.int32)
        bases = np.zeros(1, np.int64)
    arrays = (np.asarray(tiles, np.int64), rows, bases, cols) if left else (np.asarray(tiles, np.int64), rows, cols, bases)
    return tuple(np.ascontiguousarray(a) for a in arrays)


def _tables_reference(p, left):
    """Original Python-loop host builder, used only by check_lut.py."""
    def terms(count, src, wst, dims):
        info = np.full((count, 4), -1, dtype=np.int32)
        for t, source in enumerate(src):
            source = int(source)
            if source < 0:
                continue
            lo = int(wst[t]); hi = min(count, lo + int(dims[source]))
            for q in range(max(0, lo), hi):
                if info[q, 0] < 0:
                    info[q] = (t, source, q - lo, int(dims[source]))
        return info

    heights, widths = (p.WL, p.C) if left else (p.R, p.WR)
    dims = p.DL if left else p.DR
    src, wst = (p.srcL, p.wstL) if left else (p.srcR, p.wstR)
    src = np.asarray(src).reshape(len(heights), -1)
    wst = np.asarray(wst).reshape(src.shape)
    row_parts, col_parts, base_parts, tiles = [], [], [], []
    ro = co = out = 0
    for i, (height, width) in enumerate(zip(heights, widths)):
        height, width = int(height), int(width)
        term = terms(height if left else width, src[i], wst[i], dims)
        bases = np.zeros(len(term), dtype=np.int64)
        good = term[:, 0] >= 0
        sources = term[good, 1]
        if left:
            bases[good] = p.Moff[sources] + term[good, 2].astype(np.int64)*p.C[sources]
            row_parts.append(term[:, :2].copy())
            col_parts.append(_segments(p.cw[i]))
        else:
            bases[good] = p.Uoff[sources]
            row_parts.append(_segments(p.rh[i]))
            col_parts.append(term)
        base_parts.append(bases)
        for row in range(height):
            for col in range(0, width, BLOCK):
                tiles.append((out + row*width + col, ro + row, co + col, min(BLOCK, width - col)))
        ro += height; co += width; out += height*width
    rows = np.concatenate(row_parts) if row_parts else np.empty((0, 2), np.int32)
    cols = np.concatenate(col_parts) if col_parts else np.empty((0, 2 if left else 4), np.int32)
    bases = np.concatenate(base_parts) if base_parts else np.empty(0, np.int64)
    if not tiles:
        tiles = [(0, 0, 0, 1)]
        rows = np.full((1, 2), -1, np.int32)
        cols = np.full((1, 2 if left else 4), -1, np.int32)
        bases = np.zeros(1, np.int64)
    arrays = (np.asarray(tiles, np.int64), rows, bases, cols) if left else (np.asarray(tiles, np.int64), rows, cols, bases)
    return tuple(np.ascontiguousarray(a) for a in arrays)


def _tables_device(p, left, dev=None):
    """Same tables as _tables; host work/storage is O(labels + segments).

    dev is the owning Product, when present, for existing device plan arrays.
    Standalone checks upload those small arrays instead. No host row, column
    or tile records are constructed, including for an empty slab.
    """
    heights, widths = (p.WL, p.C) if left else (p.R, p.WR)
    heights = np.asarray(heights, np.int64); widths = np.asarray(widths, np.int64)
    n = len(heights)

    def prefix(a):
        return np.concatenate((np.zeros(1, np.int64), np.cumsum(a, dtype=np.int64)))

    rp, cpref = prefix(heights), prefix(widths)
    op = prefix(heights*widths)
    tp = prefix(heights*((widths + BLOCK - 1)//BLOCK))
    total = int(tp[-1])
    rows = cp.empty((int(rp[-1]) if total else 1, 2), np.int32)
    cols = cp.empty((int(cpref[-1]) if total else 1, 2 if left else 4), np.int32)
    bases = cp.empty((rows.shape[0] if left else cols.shape[0],), np.int64)
    tiles = cp.empty((total if total else 1, 4), np.int64)
    if not total:
        tiles.fill(0); tiles[:, 3].fill(1)
        rows.fill(-1); cols.fill(-1); bases.fill(0)
    else:
        segments = p.cw if left else p.rh
        seg_off = prefix(np.asarray([len(a) for a in segments], np.int64))
        seg_cum = np.concatenate([np.cumsum(a, dtype=np.int64) - np.asarray(a, np.int64)
                                  for a in segments])
        # One small metadata transfer per side, not seven separate transfers.
        metadata = (rp, cpref, op, tp, widths, seg_off, seg_cum)
        cuts = prefix(np.asarray([a.size for a in metadata], np.int64))
        packed = cp.asarray(np.concatenate(metadata))
        drp, dcp, dop, dtp, dw, dseg_off, dseg_cum = (
            packed[int(lo):int(hi)] for lo, hi in zip(cuts[:-1], cuts[1:]))

        def plan(name, dtype):
            return getattr(dev, name) if dev is not None else cp.asarray(
                np.ascontiguousarray(getattr(p, name), dtype=dtype))

        src = plan('srcL' if left else 'srcR', np.int32)
        wst = plan('wstL' if left else 'wstR', np.int32)
        dims = plan('DL' if left else 'DR', np.int32)
        C = plan('C', np.int32)
        source_off = plan('Moff' if left else 'Uoff', np.int64)
        nt = np.asarray(p.srcL if left else p.srcR).size//n
        _launch('lut_tiles', total, (np.int64(total), np.int32(n), dtp,
                                    drp, dcp, dop, dw, tiles))
        for records, offsets, terms in ((rows, drp, left), (cols, dcp, not left)):
            _launch('lut_records', records.shape[0],
                    (np.int64(records.shape[0]), np.int32(n), offsets, np.int32(terms),
                     np.int32(records.shape[1]), np.int32(left), np.int32(nt), src, wst,
                     dims, C, source_off, dseg_off, dseg_cum, records, bases))
    return (tiles, rows, bases, cols) if left else (tiles, rows, cols, bases)


class ProductG1slabLUT(ProductG1slab):
    def __init__(self, eng, r, prof):
        super().__init__(eng, r, prof)
        self._build_tables(eng)

    def _build_tables(self, eng):
        start = time.perf_counter()
        hostL = _tables(self.p, True) if self.hasL else ()
        hostR = _tables(self.p, False) if self.hasR else ()
        eng.prof['lut_build'] = eng.prof.get('lut_build', 0.0) + time.perf_counter() - start
        eng.lut_products = getattr(eng, 'lut_products', 0) + 1
        self.lut_utilisation = {}
        for side, host, slab in (('slab_sl', hostL, self.SL), ('slab_sr', hostR, self.SR)):
            tiles = int(host[0].shape[0]) if host else 0
            outputs = int(slab.size) if host else 0
            self.lut_utilisation[side] = dict(outputs=outputs, tiles=tiles,
                                            utilisation=outputs/(tiles*BLOCK) if tiles else None)
        start = time.perf_counter()
        self.lutL = tuple(cp.asarray(a) for a in hostL)
        self.lutR = tuple(cp.asarray(a) for a in hostR)
        self.lut_bytes = sum(a.nbytes for a in self.lutL + self.lutR)
        eng.lut_table_peak_bytes = max(getattr(eng, 'lut_table_peak_bytes', 0), self.lut_bytes)
        self._t('upload', start)

    def build_sl(self):
        if self.hasL:
            _launch('sl_build_lut', self.lutL[0].shape[0]*BLOCK,
                    (self.Mb, self.SL, np.int64(self.lutL[0].shape[0]*BLOCK), np.int32(self.S),
                     *self.lutL, self.cst, *self.tL))

    def build_sr(self):
        if self.hasR:
            _launch('sr_build_lut', self.lutR[0].shape[0]*BLOCK,
                    (self.U, self.SR, np.int64(self.lutR[0].shape[0]*BLOCK), np.int32(self.S),
                     *self.lutR, self.rst, *self.tR))

    def apply(self, v):
        saved = eg._launch

        def launch(name, total, args):
            if name == 'sl_build':
                return self.build_sl()
            if name == 'sr_build':
                return self.build_sr()
            return saved(name, total, args)

        eg._launch = launch
        try:
            return super().apply(v)
        finally:
            eg._launch = saved


class DMRGGPU3g1slabLUT(DMRGGPU3g1slab):
    version = 'gpu-v3gr2-1slab-lut'
    product_cls = ProductG1slabLUT


class ProductG1slabLUTDev(ProductG1slabLUT):
    def _build_tables(self, eng):
        start = time.perf_counter()
        self.lutL = _tables_device(self.p, True, self) if self.hasL else ()
        self.lutR = _tables_device(self.p, False, self) if self.hasR else ()
        cp.cuda.Device().synchronize()
        eng.prof['lut_build'] = eng.prof.get('lut_build', 0.0) + time.perf_counter() - start
        eng.lut_products = getattr(eng, 'lut_products', 0) + 1
        self.lut_utilisation = {}
        for side, tables, slab in (('slab_sl', self.lutL, self.SL), ('slab_sr', self.lutR, self.SR)):
            tiles = int(tables[0].shape[0]) if tables else 0
            outputs = int(slab.size) if tables else 0
            self.lut_utilisation[side] = dict(outputs=outputs, tiles=tiles,
                                            utilisation=outputs/(tiles*BLOCK) if tiles else None)
        self.lut_bytes = sum(a.nbytes for a in self.lutL + self.lutR)
        eng.lut_table_peak_bytes = max(getattr(eng, 'lut_table_peak_bytes', 0), self.lut_bytes)


class DMRGGPU3g1slabLUTDev(DMRGGPU3g1slabLUT):
    version = 'gpu-v3gr2-1slab-lutdev'
    product_cls = ProductG1slabLUTDev
