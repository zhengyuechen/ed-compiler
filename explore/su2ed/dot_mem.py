#!/usr/bin/env python3
"""Does a dot product of two FP64 vectors allocate a temporary of vector size?  Pool high-water (in vector sizes) after
each variant, starting from an empty cache each time.  n = 2e8 (1.6 GB)."""
import json
import numpy as np, cupy as cp
import cupy.cublas as cb
n = 200_000_000
mp = cp.get_default_memory_pool()
x = cp.random.default_rng(1).standard_normal(n); y = cp.random.default_rng(2).standard_normal(n)
vec = x.nbytes; out = {}
def run(name, f):
    mp.free_all_blocks(); t0 = mp.total_bytes()
    r = float(f()); cp.cuda.Device().synchronize()
    out[name] = dict(extra_vectors=round((mp.total_bytes() - t0) / vec, 3), value=r)
run('cp.dot(x, y)', lambda: cp.dot(x, y))
run('cp.dot(x, x)', lambda: cp.dot(x, x))
run('cp.dot slices', lambda: cp.dot(x[:n - 5], y[:n - 5]))
run('cp.vdot(x, y)', lambda: cp.vdot(x, y))
run('x @ y', lambda: x @ y)
run('cupy.cublas.dot(x, y)', lambda: cb.dot(x, y))
run('cupy.cublas.dot(x, x)', lambda: cb.dot(x, x))
red = cp.ReductionKernel('float64 u, float64 w', 'float64 z', 'u * w', 'a + b', 'z = a', '0', 'rdot')
run('ReductionKernel', lambda: red(x, y))
print(json.dumps(dict(cupy=cp.__version__, n=n, results=out)))
