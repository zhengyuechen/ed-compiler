#!/usr/bin/env python3
"""Small local test (assistant, 2026-11-21): the generated kernels WITH translation symmetry.

Spin-1/2 Heisenberg ring, Sz = 0, momentum k = 0.  Basis = one representative (smallest integer) per
translation orbit; N_r = orbit size.  In this basis
    (H x)_i = d_i x_i + (J/2) sqrt(N_i) * sum over antiparallel bonds b of  x_j(b) / sqrt(N_j(b)),
where j(b) is the orbit reached by flipping bond b of representative i.  The orbit of a flipped state
is found by ONE table lookup: a 4-byte table over the full Sz = 0 basis (index via Lin tables).
Two generated kernels: matrix-free (table lookups every time) and stored (column indices only).

Usage: opc_sym.py <L>      (L <= 32)
"""
import sys, os, time, json, ctypes, subprocess, tempfile, math, resource
import numpy as np
from concurrent.futures import ThreadPoolExecutor

L = int(sys.argv[1]); N = L//2; LA = L//2; LH = L-LA
LOW = (1 << LA)-1; FULL = (1 << L)-1
THREADS = (1, 2, 4, 6, 8)

SRC = f'''#include <stdint.h>
typedef const uint32_t* restrict cu32; typedef const double* restrict cd;
static inline uint32_t rotl(uint32_t s, int j){{ return ((s<<j)|(s>>({L}-j)))&{FULL}u; }}
static inline int period_if_rep(uint32_t s){{           /* 0 if s is not the smallest of its orbit */
  for(int j=1;j<{L};j++){{ uint32_t r=rotl(s,j); if(r<s) return 0; if(r==s) return j; }} return {L}; }}
int64_t count_reps(cu32 lows, const int64_t* restrict off, int64_t h0, int64_t h1){{
  int64_t c=0;
  for(int64_t h=h0;h<h1;h++){{ int p={N}-__builtin_popcount((uint32_t)h); if(p<0||p>{LA}) continue;
    for(int64_t q=off[p];q<off[p+1];q++) c+= period_if_rep(((uint32_t)h<<{LA})|lows[q])!=0; }}
  return c; }}
void fill_reps(cu32 lows, const int64_t* restrict off, uint32_t* restrict reps, uint8_t* restrict per, int64_t o, int64_t h0, int64_t h1){{
  for(int64_t h=h0;h<h1;h++){{ int p={N}-__builtin_popcount((uint32_t)h); if(p<0||p>{LA}) continue;
    for(int64_t q=off[p];q<off[p+1];q++){{ uint32_t s=((uint32_t)h<<{LA})|lows[q]; int n=period_if_rep(s);
      if(n){{ reps[o]=s; per[o]=(uint8_t)n; o++; }} }} }} }}
void fill_table(cu32 reps, const uint8_t* restrict per, cu32 ja, cu32 jb, uint32_t* restrict tab, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=reps[i]; tab[ja[s>>{LA}]+jb[s&{LOW}u]]=(uint32_t)i;
    for(int j=1;j<per[i];j++){{ uint32_t t=rotl(s,j); tab[ja[t>>{LA}]+jb[t&{LOW}u]]=(uint32_t)i; }} }} }}
void scale(cd x, cd w, double* restrict xs, int64_t i0, int64_t i1){{ for(int64_t i=i0;i<i1;i++) xs[i]=x[i]*w[i]; }}
/* matrix-free, symmetric */
void mv_sym(cu32 reps, cu32 ja, cu32 jb, cu32 tab, cd sq, cd xs, cd x, double* restrict y, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=reps[i]; double acc=0.0;
    uint32_t r=((s>>1)|(s<<{L-1}))&{FULL}u; uint32_t u=s^r; int na=__builtin_popcount(u);
    while(u){{ int a=__builtin_ctz(u); u&=u-1u; uint32_t t=s^((1u<<a)|(1u<<((a+1)%{L})));
      acc+=xs[tab[ja[t>>{LA}]+jb[t&{LOW}u]]]; }}
    y[i]=(0.25*({L}-2*na))*x[i]+0.5*sq[i]*acc; }} }}
/* stored column indices, symmetric */
void cnt_sym(cu32 reps, int64_t* restrict cnt, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=reps[i]; uint32_t r=((s>>1)|(s<<{L-1}))&{FULL}u; cnt[i]=__builtin_popcount(s^r); }} }}
void fill_idx(cu32 reps, cu32 ja, cu32 jb, cu32 tab, const int64_t* restrict ptr, uint32_t* restrict idx, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=reps[i]; uint32_t r=((s>>1)|(s<<{L-1}))&{FULL}u; uint32_t u=s^r; int64_t p=ptr[i];
    while(u){{ int a=__builtin_ctz(u); u&=u-1u; uint32_t t=s^((1u<<a)|(1u<<((a+1)%{L}))); idx[p++]=tab[ja[t>>{LA}]+jb[t&{LOW}u]]; }} }} }}
void mv_idx(const int64_t* restrict ptr, cu32 idx, cd sq, cd xs, cd x, double* restrict y, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ int64_t a=ptr[i], b=ptr[i+1]; double acc=0.0;
    for(int64_t p=a;p<b;p++) acc+=xs[idx[p]];
    y[i]=(0.25*({L}-2*(int)(b-a)))*x[i]+0.5*sq[i]*acc; }} }}
'''
d = tempfile.mkdtemp(prefix='opcs_'); open(d+'/k.c', 'w').write(SRC)
subprocess.check_call(['clang', '-O3', '-mcpu=native', '-shared', '-fPIC', '-o', d+'/k.so', d+'/k.c'])
lib = ctypes.CDLL(d+'/k.so')
u32, u8, f64, i64 = ctypes.c_uint32, ctypes.c_uint8, ctypes.c_double, ctypes.c_int64
PT = ctypes.POINTER
P = lambda a, t: a.ctypes.data_as(PT(t))
lib.count_reps.restype = i64
lib.count_reps.argtypes = [PT(u32), PT(i64), i64, i64]
lib.fill_reps.argtypes = [PT(u32), PT(i64), PT(u32), PT(u8), i64, i64, i64]
lib.fill_table.argtypes = [PT(u32), PT(u8), PT(u32), PT(u32), PT(u32), i64, i64]
lib.scale.argtypes = [PT(f64), PT(f64), PT(f64), i64, i64]
lib.mv_sym.argtypes = [PT(u32)]*4+[PT(f64)]*4+[i64, i64]
lib.cnt_sym.argtypes = [PT(u32), PT(i64), i64, i64]
lib.fill_idx.argtypes = [PT(u32)]*4+[PT(i64), PT(u32), i64, i64]
lib.mv_idx.argtypes = [PT(i64), PT(u32)]+[PT(f64)]*4+[i64, i64]


def par(fn, n, nt, pieces=8):
    if nt == 1:
        return [fn(0, n)]
    b = np.linspace(0, n, nt*pieces+1).astype(np.int64)
    with ThreadPoolExecutor(nt) as ex:
        return list(ex.map(lambda j: fn(int(b[j]), int(b[j+1])), range(len(b)-1)))


def best(f, reps=5):
    m = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); f(); m = min(m, time.perf_counter()-t0)
    return m


out = dict(L=L, model='spin-1/2 Heisenberg ring, Sz=0, k=0')
t0 = time.perf_counter()
# Lin tables for the full Sz = 0 basis, built without listing that basis
def popcounts(bits):
    v = np.arange(1 << bits, dtype=np.uint32); p = np.zeros(1 << bits, np.int64)
    for b in range(bits):
        p += (v >> b) & 1
    return p
ph, pl = popcounts(LH), popcounts(LA)
need = N-ph
cnt_h = np.array([math.comb(LA, int(q)) if 0 <= q <= LA else 0 for q in range(-LH, LA+LH+1)], np.int64)[need+LH]
ja = np.concatenate([[0], np.cumsum(cnt_h)[:-1]]).astype(np.uint32)
full_dim = int(cnt_h.sum())
jb = np.zeros(1 << LA, np.uint32); lows = []; off = [0]
for p in range(LA+1):
    lp = np.flatnonzero(pl == p).astype(np.uint32)
    jb[lp] = np.arange(len(lp), dtype=np.uint32); lows.append(lp); off.append(off[-1]+len(lp))
lows = np.concatenate(lows); off = np.array(off, np.int64)
# representatives (ascending) and their orbit sizes
hb = np.linspace(0, 1 << LH, 8*8+1).astype(np.int64)
with ThreadPoolExecutor(8) as ex:
    counts = list(ex.map(lambda j: lib.count_reps(P(lows, u32), P(off, i64), int(hb[j]), int(hb[j+1])), range(len(hb)-1)))
starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
dim = int(starts[-1])
reps = np.empty(dim, np.uint32); per = np.empty(dim, np.uint8)
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda j: lib.fill_reps(P(lows, u32), P(off, i64), P(reps, u32), P(per, u8), int(starts[j]), int(hb[j]), int(hb[j+1])),
                range(len(hb)-1)))
tab = np.empty(full_dim, np.uint32)
par(lambda a, b: lib.fill_table(P(reps, u32), P(per, u8), P(ja, u32), P(jb, u32), P(tab, u32), a, b), dim, 8)
sq = np.sqrt(per.astype(np.float64)); w = 1.0/sq
out.update(dim=dim, full_dim=full_dim, setup_seconds=time.perf_counter()-t0,
           table_gib=tab.nbytes/2**30, orbits_shorter_than_L=int((per < L).sum()))
x = np.random.default_rng(0).standard_normal(dim); x /= np.linalg.norm(x)
xs = np.empty(dim); y = np.zeros(dim); y2 = np.zeros(dim)


def mv_free(vec, res, nt=1):
    par(lambda a, b: lib.scale(P(vec, f64), P(w, f64), P(xs, f64), a, b), dim, nt, 2)
    par(lambda a, b: lib.mv_sym(P(reps, u32), P(ja, u32), P(jb, u32), P(tab, u32), P(sq, f64), P(xs, f64), P(vec, f64), P(res, f64), a, b), dim, nt)


t0 = time.perf_counter()
cnt = np.zeros(dim, np.int64); par(lambda a, b: lib.cnt_sym(P(reps, u32), P(cnt, i64), a, b), dim, 8)
ptr = np.zeros(dim+1, np.int64); np.cumsum(cnt, out=ptr[1:]); del cnt
idx = np.empty(int(ptr[-1]), np.uint32)
par(lambda a, b: lib.fill_idx(P(reps, u32), P(ja, u32), P(jb, u32), P(tab, u32), P(ptr, i64), P(idx, u32), a, b), dim, 8)
out['stored_build_seconds'] = time.perf_counter()-t0
out['stored_gib'] = (idx.nbytes+ptr.nbytes)/2**30


def mv_stored(vec, res, nt=1):
    par(lambda a, b: lib.scale(P(vec, f64), P(w, f64), P(xs, f64), a, b), dim, nt, 2)
    par(lambda a, b: lib.mv_idx(P(ptr, i64), P(idx, u32), P(sq, f64), P(xs, f64), P(vec, f64), P(res, f64), a, b), dim, nt)


mv_free(x, y); mv_stored(x, y2)
out['free_vs_stored_max_diff'] = float(abs(y-y2).max())
# symmetry check: <a|H b> = <H a|b>
a = np.random.default_rng(1).standard_normal(dim); ha = np.zeros(dim); mv_free(a, ha)
out['hermiticity_defect'] = float(abs(a @ y - ha @ x))
if dim <= 400000:
    from scipy.sparse.linalg import LinearOperator, eigsh
    def op(v):
        v = np.ascontiguousarray(v, dtype=np.float64).ravel(); r = np.zeros(dim); mv_stored(v, r); return r
    out['E0_per_site'] = float(eigsh(LinearOperator((dim, dim), matvec=op, dtype=np.float64), k=1, which='SA')[0][0]/L)
out['matrix_free'] = {str(nt): best(lambda: mv_free(x, y, nt)) for nt in THREADS}
out['stored'] = {str(nt): best(lambda: mv_stored(x, y, nt)) for nt in THREADS}
out['peak_rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30
print(json.dumps(out))
