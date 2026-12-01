#!/usr/bin/env python3
"""Small local test (assistant, 2026-11-21): a first, tiny "operator compiler" for exact diagonalisation.

Model: spin-1/2 Heisenberg chain, periodic, Sz = 0 sector (no translation symmetry yet).
The Hamiltonian is given as a list of bonds; the script GENERATES C source for y = H x, compiles it
with clang and compares, on the same machine and the same vectors:
  (0) pure Python loop                      (only at the smallest size)
  (1) scipy stored sparse matrix            (the default Python way: build, store, multiply)
  (2) generic C kernel reading a bond table (what a normal library does)
  (3) generated C, bonds unrolled as constants
  (4) generated C using chain structure     (antiparallel bonds found with bit tricks)
Kernels (2)-(4) are matrix-free and are also run on several threads (row ranges, GIL released).

Usage: opc_test.py <L> [--no-csr] [--threads 1,2,4,6,8]
"""
import sys, os, time, json, ctypes, subprocess, tempfile, hashlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor

L = int(sys.argv[1])
NO_CSR = '--no-csr' in sys.argv
THREADS = [1, 2, 4, 6, 8]
if '--threads' in sys.argv:
    THREADS = [int(t) for t in sys.argv[sys.argv.index('--threads')+1].split(',')]
LA = L//2
LOW = (1 << LA)-1
BONDS = [(i, (i+1) % L) for i in range(L)]
JZ4, JXY2 = 0.25, 0.5


def basis_sz0(L):
    """All L-bit integers with L/2 set bits, ascending."""
    n = L//2
    lh = L-LA
    def by_pop(bits):
        v = np.arange(1 << bits, dtype=np.uint32)
        p = np.zeros(1 << bits, np.int8)
        for b in range(bits):
            p += ((v >> b) & 1).astype(np.int8)
        return [v[p == k] for k in range(bits+1)]
    hi, lo = by_pop(lh), by_pop(LA)
    parts = []
    for ph in range(lh+1):
        pl = n-ph
        if 0 <= pl <= LA:
            parts.append(((hi[ph][:, None] << np.uint32(LA)) | lo[pl][None, :]).ravel())
    st = np.concatenate(parts)
    st.sort()
    return st


def lin_tables(st):
    """Two small tables so that index(state) = Ja[high half] + Jb[low half] (Lin 1990)."""
    hi, lo = st >> np.uint32(LA), st & np.uint32(LOW)
    ja = np.zeros(1 << (L-LA), np.uint32)
    jb = np.zeros(1 << LA, np.uint32)
    uh, first = np.unique(hi, return_index=True)
    ja[uh] = first.astype(np.uint32)
    jb[lo] = (np.arange(len(st), dtype=np.int64)-ja[hi]).astype(np.uint32)
    return ja, jb


# ---------------------------------------------------------------- code generation
def generate_c():
    full = (1 << L)-1
    src = ['#include <stdint.h>',
           'typedef const uint32_t* restrict cu32; typedef const double* restrict cd;',
           # (2) generic: bond table and couplings are runtime data
           'void mv_generic(cu32 st, cu32 ja, cu32 jb, int la, int nb, const int* ba, const int* bb,',
           '                double jz4, double jxy2, cd x, double* restrict y, int64_t i0, int64_t i1){',
           '  uint32_t low=(1u<<la)-1u;',
           '  for(int64_t i=i0;i<i1;i++){ uint32_t s=st[i]; double d=0.0, acc=0.0;',
           '    for(int k=0;k<nb;k++){ uint32_t a=ba[k], b=bb[k];',
           '      if(((s>>a)^(s>>b))&1u){ d-=jz4; uint32_t t=s^((1u<<a)|(1u<<b)); acc+=x[ja[t>>la]+jb[t&low]]; }',
           '      else d+=jz4; }',
           '    y[i]=d*x[i]+jxy2*acc; } }',
           # (3) generated: one block per bond, every constant baked in
           'void mv_unrolled(cu32 st, cu32 ja, cu32 jb, cd x, double* restrict y, int64_t i0, int64_t i1){',
           '  for(int64_t i=i0;i<i1;i++){ uint32_t s=st[i]; double acc=0.0; int na=0; uint32_t t;']
    for a, b in BONDS:
        m = (1 << a) | (1 << b)
        src.append(f'    if(((s>>{a})^(s>>{b}))&1u){{ na++; t=s^{m}u; acc+=x[ja[t>>{LA}]+jb[t&{LOW}u]]; }}')
    src += [f'    y[i]=({JZ4}*({len(BONDS)}-2*na))*x[i]+{JXY2}*acc; }} }}',
            # (4) generated with knowledge that the lattice is a ring: u marks the antiparallel bonds
            'void mv_chain(cu32 st, cu32 ja, cu32 jb, cd x, double* restrict y, int64_t i0, int64_t i1){',
            '  for(int64_t i=i0;i<i1;i++){ uint32_t s=st[i]; double acc=0.0;',
            f'    uint32_t r=((s>>1)|(s<<{L-1}))&{full}u; uint32_t u=s^r; int na=__builtin_popcount(u);',
            '    while(u){ int a=__builtin_ctz(u); u&=u-1u;',
            f'      uint32_t t=s^((1u<<a)|(1u<<((a+1)%{L})));',
            f'      acc+=x[ja[t>>{LA}]+jb[t&{LOW}u]]; }}',
            f'    y[i]=({JZ4}*({L}-2*na))*x[i]+{JXY2}*acc; }} }}']
    return '\n'.join(src)+'\n'


def compile_c(source):
    d = tempfile.mkdtemp(prefix='opc_')
    c, so = os.path.join(d, 'k.c'), os.path.join(d, 'k.so')
    open(c, 'w').write(source)
    t0 = time.perf_counter()
    subprocess.check_call(['clang', '-O3', '-mcpu=native', '-shared', '-fPIC', '-o', so, c])
    return ctypes.CDLL(so), time.perf_counter()-t0, len(source.splitlines())


def ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def best(f, reps=5):
    b = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); f(); b = min(b, time.perf_counter()-t0)
    return b


def main():
    out = dict(L=L, model='spin-1/2 Heisenberg ring, Sz=0')
    t0 = time.perf_counter(); st = basis_sz0(L); ja, jb = lin_tables(st)
    out['basis_seconds'] = time.perf_counter()-t0
    dim = len(st); out['dim'] = dim
    rng = np.random.default_rng(0)
    x = rng.standard_normal(dim); x /= np.linalg.norm(x)
    y = np.zeros(dim)
    lib, out['compile_seconds'], out['generated_c_lines'] = compile_c(generate_c())
    u32, f64, i64 = ctypes.c_uint32, ctypes.c_double, ctypes.c_int64
    ba = np.array([b[0] for b in BONDS], np.int32); bb = np.array([b[1] for b in BONDS], np.int32)
    common = (ptr(st, u32), ptr(ja, u32), ptr(jb, u32))
    lib.mv_generic.argtypes = [ctypes.POINTER(u32)]*3+[ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]*1 + \
        [ctypes.POINTER(ctypes.c_int), f64, f64, ctypes.POINTER(f64), ctypes.POINTER(f64), i64, i64]
    for name in ('mv_unrolled', 'mv_chain'):
        getattr(lib, name).argtypes = [ctypes.POINTER(u32)]*3+[ctypes.POINTER(f64), ctypes.POINTER(f64), i64, i64]
    kern = {
        'generic_c': lambda yy, a, b: lib.mv_generic(*common, LA, len(BONDS), ptr(ba, ctypes.c_int), ptr(bb, ctypes.c_int),
                                                      JZ4, JXY2, ptr(x, f64), ptr(yy, f64), a, b),
        'generated_unrolled': lambda yy, a, b: lib.mv_unrolled(*common, ptr(x, f64), ptr(yy, f64), a, b),
        'generated_chain': lambda yy, a, b: lib.mv_chain(*common, ptr(x, f64), ptr(yy, f64), a, b),
    }
    ref = np.zeros(dim); kern['generic_c'](ref, 0, dim)
    nnz_off = None
    res = {}
    # (0) pure Python loop, smallest size only
    if dim <= 20000:
        stl, jal, jbl, xl = st.tolist(), ja.tolist(), jb.tolist(), x.tolist()
        def pure():
            yy = [0.0]*dim
            for i in range(dim):
                s = stl[i]; d = 0.0; acc = 0.0
                for a, b in BONDS:
                    if ((s >> a) ^ (s >> b)) & 1:
                        d -= JZ4; t = s ^ ((1 << a) | (1 << b)); acc += xl[jal[t >> LA]+jbl[t & LOW]]
                    else:
                        d += JZ4
                yy[i] = d*xl[i]+JXY2*acc
            return yy
        t0 = time.perf_counter(); yp = np.array(pure()); res['pure_python_loop'] = dict(seconds=time.perf_counter()-t0,
                                                                                   max_diff=float(abs(yp-ref).max()))
    # (1) scipy stored matrix
    if not NO_CSR:
        from scipy.sparse import csr_matrix
        import resource
        t0 = time.perf_counter()
        rows, cols = [], []
        diag = np.zeros(dim)
        for a, b in BONDS:
            anti = ((st >> np.uint32(a)) ^ (st >> np.uint32(b))) & np.uint32(1)
            diag += JZ4*(1.0-2.0*anti)
            idx = np.flatnonzero(anti)
            t = st[idx] ^ np.uint32((1 << a) | (1 << b))
            cols.append((ja[t >> np.uint32(LA)].astype(np.int64)+jb[t & np.uint32(LOW)]).astype(np.int32))
            rows.append(idx.astype(np.int32))
        noff = sum(len(r) for r in rows)
        ar = np.arange(dim, dtype=np.int32)
        h = csr_matrix((np.concatenate([np.full(noff, JXY2), diag]),
                        (np.concatenate(rows+[ar]), np.concatenate(cols+[ar]))), shape=(dim, dim))
        del rows, cols
        build = time.perf_counter()-t0
        nnz_off = noff
        yc = h @ x
        res['scipy_stored_matrix'] = dict(build_seconds=build, seconds=best(lambda: h @ x),
                                          matrix_gib=(h.data.nbytes+h.indices.nbytes+h.indptr.nbytes)/2**30,
                                          nnz=int(h.nnz), max_diff=float(abs(yc-ref).max()),
                                          peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30)
        if dim <= 200000:
            from scipy.sparse.linalg import eigsh
            out['E0_per_site'] = float(eigsh(h, k=1, which='SA')[0][0]/L)
        del h
    # (2)-(4) matrix-free kernels, single thread and threaded over row ranges
    for name, k in kern.items():
        yy = np.zeros(dim); k(yy, 0, dim)
        entry = dict(max_diff=float(abs(yy-ref).max()), threads={})
        for nt in THREADS:
            bounds = np.linspace(0, dim, nt*8+1).astype(np.int64) if nt > 1 else np.array([0, dim], np.int64)
            if nt == 1:
                f = lambda: k(yy, 0, dim)
            else:
                ex = ThreadPoolExecutor(nt)
                f = lambda: list(ex.map(lambda j: k(yy, int(bounds[j]), int(bounds[j+1])), range(len(bounds)-1)))
            entry['threads'][str(nt)] = best(f)
            if nt > 1:
                ex.shutdown()
        res[name] = entry
    out['results'] = res
    out['offdiag_nnz'] = nnz_off
    out['memory_matrix_free_gib'] = (st.nbytes+ja.nbytes+jb.nbytes)/2**30
    print(json.dumps(out))


if __name__ == '__main__':
    main()
