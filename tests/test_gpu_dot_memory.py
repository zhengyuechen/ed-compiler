#!/usr/bin/env python3
"""The Lanczos dot products (edc.ed.gpu._ddot, _dotc) do not allocate a temporary of vector size, and agree with numpy.
Skipped without a GPU."""
import sys
try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
except Exception:
    print('test_gpu_dot_memory: skipped (no GPU)'); sys.exit(0)
import numpy as np
import edc.ed.gpu as edc_gpu
n = 1 << 24
rng = np.random.default_rng(3)
a, b = rng.standard_normal(n), rng.standard_normal(n)
x, y = cp.asarray(a), cp.asarray(b)
mp = cp.get_default_memory_pool()
for name, f, ref in (('ddot', lambda: edc_gpu._ddot(x, y), float(np.dot(a, b))),
                     ('ddot same', lambda: edc_gpu._ddot(x, x), float(np.dot(a, a)))):
    mp.free_all_blocks(); t0 = mp.total_bytes(); r = f(); cp.cuda.Device().synchronize()
    grew = mp.total_bytes() - t0
    assert grew < x.nbytes // 4, (name, grew)
    assert abs(r - ref) <= 1e-10 * max(1.0, abs(ref)), (name, r, ref)
z = x.astype(cp.complex128) + 1j * y; w = y.astype(cp.complex128) - 0.5j * x
mp.free_all_blocks(); t0 = mp.total_bytes(); r = edc_gpu._dotc(z, w); cp.cuda.Device().synchronize()
assert mp.total_bytes() - t0 < z.nbytes // 4
ref = np.vdot(cp.asnumpy(z), cp.asnumpy(w)); assert abs(r - ref) <= 1e-10 * abs(ref), (r, ref)
print('test_gpu_dot_memory: all checks passed')
