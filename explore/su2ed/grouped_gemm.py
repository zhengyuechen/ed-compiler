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


def _build_opt_plan_host(ta_np, tb_np, m_np, n_np, k_np, lda_np, ldb_np, ldc_np, al_np, be_np, sizes_np, PA_np, PB_np, PC_np, dtype, compute):
    """Vectorized host-side hybrid dispatch plan: offload small GEMMs to a single batched CUDA kernel."""
    use_small = os.environ.get('SU2ED_SMALL_GEMM', '1') != '0'
    if not use_small or dtype not in (CUDA_R_64F, CUDA_R_32F):
        return None
    import su2ed_kernels as SK
    fp32 = (dtype == CUDA_R_32F)
    small_mk = min(int(os.environ.get('SU2ED_SMALL_MK', '16')), 32)
    small_vol = int(os.environ.get('SU2ED_SMALL_VOL', '32768'))

    G = len(sizes_np)
    is_small = (tb_np == 0) & (m_np <= small_mk) & (k_np <= small_mk) & ((m_np.astype(np.int64) * n_np * k_np) <= small_vol)
    if not is_small.any():
        return None

    g_small_mask = np.repeat(is_small, sizes_np)
    small_plan = SK.build_small_gemm_plan(
        PA_np[g_small_mask], PB_np[g_small_mask], PC_np[g_small_mask],
        np.repeat(m_np, sizes_np)[g_small_mask],
        np.repeat(n_np, sizes_np)[g_small_mask],
        np.repeat(k_np, sizes_np)[g_small_mask],
        np.repeat(lda_np, sizes_np)[g_small_mask],
        np.repeat(ldb_np, sizes_np)[g_small_mask],
        np.repeat(ldc_np, sizes_np)[g_small_mask],
        np.repeat(ta_np, sizes_np)[g_small_mask],
        np.repeat(al_np.astype(np.float64), sizes_np)[g_small_mask],
        np.repeat(be_np.astype(np.float64), sizes_np)[g_small_mask],
        fp32=fp32,
    )

    is_rem = ~is_small
    rem_call = None
    if is_rem.any():
        if is_rem.all():
            rem_call = 'self'
        else:
            r_idx = np.flatnonzero(is_rem)
            g_rem_mask = ~g_small_mask
            r_PA = cp.asarray(np.ascontiguousarray(PA_np[g_rem_mask], np.int64))
            r_PB = cp.asarray(np.ascontiguousarray(PB_np[g_rem_mask], np.int64))
            r_PC = cp.asarray(np.ascontiguousarray(PC_np[g_rem_mask], np.int64))
            Gr = len(r_idx)
            Ir = lambda arr: (ctypes.c_int * Gr)(*arr[r_idx].tolist())
            rem_call = dict(
                G=Gr, ta=Ir(ta_np), tb=Ir(tb_np), m=Ir(m_np), n=Ir(n_np), k=Ir(k_np),
                lda=Ir(lda_np), ldb=Ir(ldb_np), ldc=Ir(ldc_np), size=Ir(sizes_np),
                al=np.ascontiguousarray(al_np[r_idx]), be=np.ascontiguousarray(be_np[r_idx]),
                PA=r_PA, PB=r_PB, PC=r_PC, dtype=dtype, compute=compute, count=int(sizes_np[r_idx].sum()),
            )

    return dict(fp32=fp32, small=small_plan, rem=rem_call)


def prepare(groups, dtype=CUDA_C_64F, compute=CUBLAS_COMPUTE_64F):
    """Host metadata and concatenated device pointer arrays for repeated calls."""
    G = len(groups)
    I_np = lambda key: np.array([int(g[key]) for g in groups], np.int64)
    npdt = {CUDA_C_64F: np.complex128, CUDA_R_64F: np.float64, CUDA_C_32F: np.complex64, CUDA_R_32F: np.float32}[dtype]
    al = np.array([g['alpha'] for g in groups], npdt); be = np.array([g['beta'] for g in groups], npdt)
    def cat_np(key):
        vs = [g[key] for g in groups]
        return np.concatenate([cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v, np.int64) for v in vs])
    PA_np, PB_np, PC_np = cat_np('A'), cat_np('B'), cat_np('C')
    ta_np, tb_np = I_np('ta'), I_np('tb')
    m_np, n_np, k_np = I_np('m'), I_np('n'), I_np('k')
    lda_np, ldb_np, ldc_np = I_np('lda'), I_np('ldb'), I_np('ldc')
    sz_np = np.array([len(g['A']) for g in groups], np.int64)

    opt = _build_opt_plan_host(ta_np, tb_np, m_np, n_np, k_np, lda_np, ldb_np, ldc_np, al, be, sz_np, PA_np, PB_np, PC_np, dtype, compute)
    Ic = lambda arr: (ctypes.c_int * G)(*arr.tolist())
    if opt is not None and opt['rem'] is None:
        PA = PB = PC = cp.empty(0, dtype=cp.int64)
    else:
        PA, PB, PC = cp.asarray(np.ascontiguousarray(PA_np, np.int64)), cp.asarray(np.ascontiguousarray(PB_np, np.int64)), cp.asarray(np.ascontiguousarray(PC_np, np.int64))
    c = dict(G=G, ta=Ic(ta_np), tb=Ic(tb_np), m=Ic(m_np), n=Ic(n_np), k=Ic(k_np), lda=Ic(lda_np), ldb=Ic(ldb_np), ldc=Ic(ldc_np),
             size=Ic(sz_np), al=al, be=be, PA=PA, PB=PB, PC=PC, dtype=dtype, compute=compute, count=int(sz_np.sum()))
    if opt is not None:
        c['_opt'] = opt
    return c


def prepare_arrays(ta, tb, m, n, k, lda, ldb, ldc, alpha, beta, sizes, A, B, C, dtype=CUDA_C_64F, compute=CUBLAS_COMPUTE_64F):
    """prepare() from per-group arrays (scalars broadcast) and pointer arrays already ordered group by group: the same
    call record without one Python dict per group."""
    sz_np = np.asarray(sizes, np.int64); G = len(sz_np)
    B_np = lambda v: np.broadcast_to(np.asarray(v, np.int64), (G,)).copy()
    npdt = {CUDA_C_64F: np.complex128, CUDA_R_64F: np.float64, CUDA_C_32F: np.complex64, CUDA_R_32F: np.float32}[dtype]
    al = np.ascontiguousarray(np.broadcast_to(np.asarray(alpha), (G,)).astype(npdt))
    be = np.ascontiguousarray(np.broadcast_to(np.asarray(beta), (G,)).astype(npdt))
    PA_np = np.ascontiguousarray(np.asarray(A, np.int64))
    PB_np = np.ascontiguousarray(np.asarray(B, np.int64))
    PC_np = np.ascontiguousarray(np.asarray(C, np.int64))
    ta_np, tb_np = B_np(ta), B_np(tb)
    m_np, n_np, k_np = B_np(m), B_np(n), B_np(k)
    lda_np, ldb_np, ldc_np = B_np(lda), B_np(ldb), B_np(ldc)

    opt = _build_opt_plan_host(ta_np, tb_np, m_np, n_np, k_np, lda_np, ldb_np, ldc_np, al, be, sz_np, PA_np, PB_np, PC_np, dtype, compute)
    Ic = lambda arr: (ctypes.c_int * G)(*arr.tolist())
    if opt is not None and opt['rem'] is None:
        PA = PB = PC = cp.empty(0, dtype=cp.int64)
    else:
        PA, PB, PC = cp.asarray(PA_np), cp.asarray(PB_np), cp.asarray(PC_np)
    c = dict(G=G, ta=Ic(ta_np), tb=Ic(tb_np), m=Ic(m_np), n=Ic(n_np), k=Ic(k_np), lda=Ic(lda_np), ldb=Ic(ldb_np), ldc=Ic(ldc_np),
             size=Ic(sz_np), al=al, be=be, PA=PA, PB=PB, PC=PC, dtype=dtype, compute=compute, count=int(sz_np.sum()))
    if opt is not None:
        c['_opt'] = opt
    return c


def _run_grouped(c, h):
    st = lib().cublasGemmGroupedBatchedEx(ctypes.c_void_p(h), c['ta'], c['tb'], c['m'], c['n'], c['k'],
                                          c['al'].ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(c['PA'].data.ptr), ctypes.c_int(c['dtype']), c['lda'],
                                          ctypes.c_void_p(c['PB'].data.ptr), ctypes.c_int(c['dtype']), c['ldb'],
                                          c['be'].ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(c['PC'].data.ptr), ctypes.c_int(c['dtype']), c['ldc'],
                                          ctypes.c_int(c['G']), c['size'], ctypes.c_int(c['compute']))
    if st != 0:
        raise RuntimeError(f'cublasGemmGroupedBatchedEx status {st}')


def run(c):
    km = c.get('_kmerge')
    if km is not None:
        import su2ed_kernels as SK
        SK.run_kmerge(km)
        return
    s1m = c.get('_s1mma')
    if s1m is not None:
        import su2ed_kernels as SK
        SK.run_stage1_mma(s1m)
        return
    opt = c.get('_opt')
    h = cp.cuda.device.get_cublas_handle()
    if opt is None:
        _run_grouped(c, h)
        return
    if opt['small'] is not None:
        import su2ed_kernels as SK
        SK.run_small_gemms(opt['small'])
    rem = opt['rem']
    if rem is not None:
        _run_grouped(c if rem == 'self' else rem, h)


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
