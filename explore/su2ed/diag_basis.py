#!/usr/bin/env python3
"""Basis independence of the BLAS state: engine A built while OpenBLAS runs many threads, engine B with one thread;
products of one vector compared (with the canonical multiplet basis they agree to rounding).

    python explore/su2ed/diag_basis.py A1x A1y A2x A2y S [threads_A]"""
import sys, ctypes, json
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
nA = int(a[5]) if len(a) > 5 else 64
C._lib()
Lb = C._blas()[1]
setn = getattr(Lb, 'scipy_openblas_set_num_threads64_')
setn(ctypes.c_int(nA)); EA = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None)
setn(ctypes.c_int(1));  EB = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None)
x = EB.random(1); ya = EA.matvec(x); yb = EB.matvec(x)
dA = max(float(np.abs(EA.Adev[0][k] - EB.Adev[0][k]).max()) for k in EA.Adev[0])
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(EA.dim), blas_threads_A=nA, reduced_matrix_max_diff=dA,
                      product_rel_diff=float(np.abs(ya - yb).max() / np.abs(yb).max()))), flush=True)
