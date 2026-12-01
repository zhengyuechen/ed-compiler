#!/usr/bin/env python3
"""QuSpin reference timing: spin-1/2 Heisenberg ring, Sz=0, no translation symmetry.
Usage: qs_bench.py <L> [--matrix-free]   (threads via OMP_NUM_THREADS, set before start)"""
import sys, os, time, json, resource
import numpy as np
import quspin
from threadpoolctl import threadpool_limits
from quspin.basis import spin_basis_1d, spin_basis_general
from quspin.operators import hamiltonian, quantum_LinearOperator
from quspin.tools.misc import get_matvec_function
L = int(sys.argv[1]); MF = '--matrix-free' in sys.argv
zz = [[1.0, i, (i+1) % L] for i in range(L)]; xy = [[0.5, i, (i+1) % L] for i in range(L)]
static = [["zz", zz], ["+-", xy], ["-+", xy]]
nochk = dict(check_symm=False, check_herm=False, check_pcon=False)
def best(f, reps=5):
    m = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); f(); m = min(m, time.perf_counter()-t0)
    return m
out = dict(L=L, quspin=quspin.__version__, omp_threads=os.environ.get('OMP_NUM_THREADS'), mode='matrix-free' if MF else 'stored')
t0 = time.perf_counter()
if MF:
    basis = spin_basis_general(L, Nup=L//2, pauli=False)
    out['basis_seconds'] = time.perf_counter()-t0; out['dim'] = int(basis.Ns)
    H = quantum_LinearOperator(static, basis=basis, dtype=np.float64, **nochk)
    v = np.random.default_rng(0).standard_normal(basis.Ns); v /= np.linalg.norm(v)
    H.dot(v)
    out['matvec_seconds'] = {}
    for nt in (1, 2, 4, 8):
        with threadpool_limits(limits=nt, user_api='openmp'):
            out['matvec_seconds'][str(nt)] = best(lambda: H.dot(v), reps=3)
else:
    basis = spin_basis_1d(L, Nup=L//2, pauli=False)
    out['basis_seconds'] = time.perf_counter()-t0; out['dim'] = int(basis.Ns)
    t0 = time.perf_counter()
    H = hamiltonian(static, [], basis=basis, dtype=np.float64, **nochk)
    out['build_seconds'] = time.perf_counter()-t0
    m = H.static
    out['matrix_format'] = m.format; out['nnz'] = int(m.nnz)
    out['matrix_gib'] = (m.data.nbytes+m.indices.nbytes+m.indptr.nbytes)/2**30
    out['index_dtype'] = str(m.indices.dtype)
    v = np.random.default_rng(0).standard_normal(basis.Ns); v /= np.linalg.norm(v)
    mv = get_matvec_function(m); y = np.zeros_like(v)
    mv(m, v, out=y, a=1.0, overwrite_out=True)
    out['matvec_seconds'] = {}
    for nt in (1, 2, 4, 8):
        with threadpool_limits(limits=nt, user_api='openmp'):
            out['matvec_seconds'][str(nt)] = best(lambda: mv(m, v, out=y, a=1.0, overwrite_out=True))
    if basis.Ns <= 200000:
        out['E0_per_site'] = float(H.eigsh(k=1, which='SA', return_eigenvectors=False)[0]/L)
out['peak_rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30
print(json.dumps(out))
