#!/usr/bin/env python3
"""cublasGemmGroupedBatchedEx through ctypes: many GEMMs of different shapes in one call (column-major convention).
groups: list of dicts with m, n, k, lda, ldb, ldc, alpha, beta, transa, transb and device pointer arrays A, B, C."""
import ctypes, os, glob
import numpy as np
try:
    import cupy as cp
except ImportError:                     # CPU-only installs (su2ed_cpu does not use this module)
    cp = None

CUDA_C_64F, CUDA_R_64F, CUDA_C_32F, CUDA_R_32F = 5, 1, 4, 0
CUBLAS_COMPUTE_64F, CUBLAS_COMPUTE_32F = 70, 68
_lib = None


def lib():
    global _lib
    if _lib is None:
        cp.cuda.device.get_cublas_handle()           # makes cupy load libcublas
        with open('/proc/self/maps') as f:
            cands = sorted({l.split()[-1] for l in f if 'libcublas.so' in l and 'Lt' not in l})
        _lib = ctypes.CDLL(cands[0])
        _lib.cublasGemmGroupedBatchedEx.restype = ctypes.c_int
    return _lib


def prepare(groups, dtype=CUDA_C_64F, compute=CUBLAS_COMPUTE_64F):
    """Host metadata and concatenated device pointer arrays for repeated calls."""
    G = len(groups)
    I = lambda key: (ctypes.c_int * G)(*[int(g[key]) for g in groups])
    npdt = {CUDA_C_64F: np.complex128, CUDA_R_64F: np.float64, CUDA_C_32F: np.complex64, CUDA_R_32F: np.float32}[dtype]
    al = np.array([g['alpha'] for g in groups], npdt); be = np.array([g['beta'] for g in groups], npdt)
    def cat(key):                       # host arrays: concatenated on the host, one upload per call
        vs = [g[key] for g in groups]
        if all(isinstance(v, cp.ndarray) for v in vs):
            return cp.concatenate(vs)
        return cp.asarray(np.concatenate([cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v, np.int64) for v in vs]))
    PA, PB, PC = cat('A'), cat('B'), cat('C')
    return dict(G=G, ta=I('ta'), tb=I('tb'), m=I('m'), n=I('n'), k=I('k'), lda=I('lda'), ldb=I('ldb'), ldc=I('ldc'),
                size=(ctypes.c_int * G)(*[len(g['A']) for g in groups]), al=al, be=be, PA=PA, PB=PB, PC=PC, dtype=dtype, compute=compute,
                count=int(sum(len(g['A']) for g in groups)))


def prepare_arrays(ta, tb, m, n, k, lda, ldb, ldc, alpha, beta, sizes, A, B, C, dtype=CUDA_C_64F, compute=CUBLAS_COMPUTE_64F):
    """prepare() from per-group arrays (scalars broadcast) and pointer arrays already ordered group by group: the same
    call record without one Python dict per group."""
    sizes = np.asarray(sizes, np.int64); G = len(sizes)
    I = lambda v: (ctypes.c_int * G)(*np.broadcast_to(np.asarray(v, np.int64), (G,)).tolist())
    npdt = {CUDA_C_64F: np.complex128, CUDA_R_64F: np.float64, CUDA_C_32F: np.complex64, CUDA_R_32F: np.float32}[dtype]
    al = np.ascontiguousarray(np.broadcast_to(np.asarray(alpha), (G,)).astype(npdt))
    be = np.ascontiguousarray(np.broadcast_to(np.asarray(beta), (G,)).astype(npdt))
    up = lambda v: cp.asarray(np.ascontiguousarray(np.asarray(v, np.int64)))
    return dict(G=G, ta=I(ta), tb=I(tb), m=I(m), n=I(n), k=I(k), lda=I(lda), ldb=I(ldb), ldc=I(ldc), size=I(sizes), al=al, be=be,
                PA=up(A), PB=up(B), PC=up(C), dtype=dtype, compute=compute, count=int(sizes.sum()))


def run(c):
    h = cp.cuda.device.get_cublas_handle()
    st = lib().cublasGemmGroupedBatchedEx(ctypes.c_void_p(h), c['ta'], c['tb'], c['m'], c['n'], c['k'],
                                          c['al'].ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(c['PA'].data.ptr), ctypes.c_int(c['dtype']), c['lda'],
                                          ctypes.c_void_p(c['PB'].data.ptr), ctypes.c_int(c['dtype']), c['ldb'],
                                          c['be'].ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(c['PC'].data.ptr), ctypes.c_int(c['dtype']), c['ldc'],
                                          ctypes.c_int(c['G']), c['size'], ctypes.c_int(c['compute']))
    if st != 0:
        raise RuntimeError(f'cublasGemmGroupedBatchedEx status {st}')


def grouped_gemm(groups, dtype=CUDA_C_64F, compute=CUBLAS_COMPUTE_64F):
    """One cuBLAS call.  Every group: dict(m, n, k, lda, ldb, ldc, alpha, beta, ta, tb, A, B, C) with A, B, C cupy int64 arrays
    of device addresses (one entry per GEMM of the group).  Returns the cuBLAS status."""
    G = len(groups)
    I = lambda key: (ctypes.c_int * G)(*[int(g[key]) for g in groups])
    ta, tb = I('ta'), I('tb')
    m, n, k, lda, ldb, ldc = I('m'), I('n'), I('k'), I('lda'), I('ldb'), I('ldc')
    size = (ctypes.c_int * G)(*[len(g['A']) for g in groups])
    if dtype in (CUDA_C_64F,):
        al = np.array([complex(g['alpha']) for g in groups], np.complex128); be = np.array([complex(g['beta']) for g in groups], np.complex128)
    elif dtype == CUDA_R_64F:
        al = np.array([float(g['alpha']) for g in groups]); be = np.array([float(g['beta']) for g in groups])
    elif dtype == CUDA_C_32F:
        al = np.array([complex(g['alpha']) for g in groups], np.complex64); be = np.array([complex(g['beta']) for g in groups], np.complex64)
    else:
        al = np.array([float(g['alpha']) for g in groups], np.float32); be = np.array([float(g['beta']) for g in groups], np.float32)
    PA = cp.concatenate([g['A'] for g in groups]); PB = cp.concatenate([g['B'] for g in groups]); PC = cp.concatenate([g['C'] for g in groups])
    h = cp.cuda.device.get_cublas_handle()
    st = lib().cublasGemmGroupedBatchedEx(ctypes.c_void_p(h), ta, tb, m, n, k,
                                          al.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(PA.data.ptr), ctypes.c_int(dtype), lda,
                                          ctypes.c_void_p(PB.data.ptr), ctypes.c_int(dtype), ldb,
                                          be.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(PC.data.ptr), ctypes.c_int(dtype), ldc,
                                          ctypes.c_int(G), size, ctypes.c_int(compute))
    return st


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    for name, dt, ct, npdt in (('C64', CUDA_C_64F, CUBLAS_COMPUTE_64F, np.complex128), ('R64', CUDA_R_64F, CUBLAS_COMPUTE_64F, np.float64)):
        groups, checks = [], []
        for (M, N, K, cnt) in ((5, 7, 3, 4), (64, 40, 33, 3), (130, 200, 90, 2)):
            As, Bs, Cs = [], [], []
            for _ in range(cnt):
                A = cp.asarray(rng.standard_normal((M, K)) + (1j * rng.standard_normal((M, K)) if npdt == np.complex128 else 0)).astype(npdt)
                B = cp.asarray(rng.standard_normal((K, N)) + (1j * rng.standard_normal((K, N)) if npdt == np.complex128 else 0)).astype(npdt)
                C = cp.zeros((M, N), npdt)
                Af, Bf, Cf = cp.asfortranarray(A), cp.asfortranarray(B), cp.asfortranarray(C)
                As.append(Af); Bs.append(Bf); Cs.append(Cf); checks.append((A, B, Cf))
            ptr = lambda L: cp.array([x.data.ptr for x in L], dtype=cp.int64)
            groups.append(dict(m=M, n=N, k=K, lda=M, ldb=K, ldc=M, alpha=1.0, beta=0.0, ta=0, tb=0, A=ptr(As), B=ptr(Bs), C=ptr(Cs), keep=(As, Bs, Cs)))
        st = grouped_gemm(groups, dt, ct)
        cp.cuda.runtime.deviceSynchronize()
        err = max(float(cp.abs(Cf - A @ B).max()) for A, B, Cf in checks) if st == 0 else float('nan')
        print(f'{name}: cublasGemmGroupedBatchedEx status {st}, max error {err:.1e}')
