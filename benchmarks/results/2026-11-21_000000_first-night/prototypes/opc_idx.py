#!/usr/bin/env python3
"""Follow-up small test (assistant, 2026-11-21): the generator also emits a STORED kernel that keeps only
what cannot be recomputed cheaply.  For the Heisenberg ring every off-diagonal value is the same constant
and the diagonal follows from the row length, so only the 4-byte column indices are stored
(scipy's general sparse format stores 12 bytes per nonzero).  Usage: opc_idx.py <L>"""
import sys, os, time, json, ctypes, subprocess, tempfile
import numpy as np
from concurrent.futures import ThreadPoolExecutor
L = int(sys.argv[1]); LA = L//2; LOW = (1 << LA)-1; FULL = (1 << L)-1
def basis_sz0():
    def by_pop(bits):
        v = np.arange(1 << bits, dtype=np.uint32); p = np.zeros(1 << bits, np.int8)
        for b in range(bits): p += ((v >> b) & 1).astype(np.int8)
        return [v[p == k] for k in range(bits+1)]
    hi, lo = by_pop(L-LA), by_pop(LA); parts = []
    for ph in range(L-LA+1):
        pl = L//2-ph
        if 0 <= pl <= LA: parts.append(((hi[ph][:, None] << np.uint32(LA)) | lo[pl][None, :]).ravel())
    st = np.concatenate(parts); st.sort(); return st
def lin_tables(st):
    hi, lo = st >> np.uint32(LA), st & np.uint32(LOW)
    ja = np.zeros(1 << (L-LA), np.uint32); jb = np.zeros(1 << LA, np.uint32)
    uh, first = np.unique(hi, return_index=True); ja[uh] = first.astype(np.uint32)
    jb[lo] = (np.arange(len(st), dtype=np.int64)-ja[hi]).astype(np.uint32); return ja, jb
SRC = f'''#include <stdint.h>
typedef const uint32_t* restrict cu32; typedef const double* restrict cd;
void idx_count(cu32 st, int64_t* restrict cnt, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=st[i]; uint32_t r=((s>>1)|(s<<{L-1}))&{FULL}u; cnt[i]=__builtin_popcount(s^r); }} }}
void idx_fill(cu32 st, cu32 ja, cu32 jb, const int64_t* restrict ptr, uint32_t* restrict idx, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=st[i]; uint32_t r=((s>>1)|(s<<{L-1}))&{FULL}u; uint32_t u=s^r; int64_t p=ptr[i];
    while(u){{ int a=__builtin_ctz(u); u&=u-1u; uint32_t t=s^((1u<<a)|(1u<<((a+1)%{L}))); idx[p++]=ja[t>>{LA}]+jb[t&{LOW}u]; }} }} }}
void mv_idx(const int64_t* restrict ptr, cu32 idx, cd x, double* restrict y, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ int64_t a=ptr[i], b=ptr[i+1]; double acc=0.0;
    for(int64_t p=a;p<b;p++) acc+=x[idx[p]];
    y[i]=(0.25*({L}-2*(int)(b-a)))*x[i]+0.5*acc; }} }}
void mv_chain(cu32 st, cu32 ja, cu32 jb, cd x, double* restrict y, int64_t i0, int64_t i1){{
  for(int64_t i=i0;i<i1;i++){{ uint32_t s=st[i]; double acc=0.0; uint32_t r=((s>>1)|(s<<{L-1}))&{FULL}u; uint32_t u=s^r; int na=__builtin_popcount(u);
    while(u){{ int a=__builtin_ctz(u); u&=u-1u; uint32_t t=s^((1u<<a)|(1u<<((a+1)%{L}))); acc+=x[ja[t>>{LA}]+jb[t&{LOW}u]]; }}
    y[i]=(0.25*({L}-2*na))*x[i]+0.5*acc; }} }}
'''
d = tempfile.mkdtemp(prefix='opci_'); open(d+'/k.c', 'w').write(SRC)
subprocess.check_call(['clang', '-O3', '-mcpu=native', '-shared', '-fPIC', '-o', d+'/k.so', d+'/k.c']); lib = ctypes.CDLL(d+'/k.so')
u32, f64, i64 = ctypes.c_uint32, ctypes.c_double, ctypes.c_int64
P = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
st = basis_sz0(); ja, jb = lin_tables(st); dim = len(st)
def par(fn, nt):
    b = np.linspace(0, dim, nt*8+1).astype(np.int64)
    with ThreadPoolExecutor(nt) as ex: list(ex.map(lambda j: fn(int(b[j]), int(b[j+1])), range(len(b)-1)))
def best(f, reps=5):
    m = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); f(); m = min(m, time.perf_counter()-t0)
    return m
for name, at in (('idx_count', [ctypes.POINTER(u32), ctypes.POINTER(i64), i64, i64]),
                 ('idx_fill', [ctypes.POINTER(u32)]*3+[ctypes.POINTER(i64), ctypes.POINTER(u32), i64, i64]),
                 ('mv_idx', [ctypes.POINTER(i64), ctypes.POINTER(u32), ctypes.POINTER(f64), ctypes.POINTER(f64), i64, i64]),
                 ('mv_chain', [ctypes.POINTER(u32)]*3+[ctypes.POINTER(f64), ctypes.POINTER(f64), i64, i64])):
    getattr(lib, name).argtypes = at
t0 = time.perf_counter()
cnt = np.zeros(dim, np.int64); par(lambda a, b: lib.idx_count(P(st, u32), P(cnt, i64), a, b), 8)
ptr = np.zeros(dim+1, np.int64); np.cumsum(cnt, out=ptr[1:]); del cnt
idx = np.empty(int(ptr[-1]), np.uint32)
par(lambda a, b: lib.idx_fill(P(st, u32), P(ja, u32), P(jb, u32), P(ptr, i64), P(idx, u32), a, b), 8)
build = time.perf_counter()-t0
x = np.random.default_rng(0).standard_normal(dim); x /= np.linalg.norm(x)
ref = np.zeros(dim); lib.mv_chain(P(st, u32), P(ja, u32), P(jb, u32), P(x, f64), P(ref, f64), 0, dim)
y = np.zeros(dim); lib.mv_idx(P(ptr, i64), P(idx, u32), P(x, f64), P(y, f64), 0, dim)
out = dict(L=L, dim=dim, nnz_offdiag=int(ptr[-1]), build_seconds_8threads=build, stored_gib=(idx.nbytes+ptr.nbytes)/2**30,
           max_diff=float(abs(y-ref).max()), threads={})
for nt in (1, 2, 4, 6, 8):
    f = (lambda: lib.mv_idx(P(ptr, i64), P(idx, u32), P(x, f64), P(y, f64), 0, dim)) if nt == 1 else \
        (lambda: par(lambda a, b: lib.mv_idx(P(ptr, i64), P(idx, u32), P(x, f64), P(y, f64), a, b), nt))
    out['threads'][str(nt)] = best(f)
print(json.dumps(out))
