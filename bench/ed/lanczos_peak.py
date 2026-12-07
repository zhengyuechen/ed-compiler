#!/usr/bin/env python3
"""Memory high-water of a one-card S_z-engine Lanczos ground state, in vector sizes, with the cuBLAS dot product and with
cp.dot (the version before the fix).

    python bench/ed/lanczos_peak.py CASE [stored|fly]        CASE as in bench/ed/mgpu_stored.py"""
import sys, json
import cupy as cp
import edc.ed.gpu as edc_gpu, edc.ed.sub as es
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import mgpu_stored as ms
name = sys.argv[1]; stored = (sys.argv[2] if len(sys.argv) > 2 else 'stored') == 'stored'
cl, m, nup, k, ir, fl = ms.CASES[name]()
model = ms.model_of(cl, m)
if ir is None:
    ir = next(iter(cl.irrep_table(k)))
e = es.SubEngine(model, nup, cl, k, ir, fl, device='gpu', stored=stored)
mp = cp.get_default_memory_pool(); vec = e.dim * 8 * (1 if e.real else 2)
fixed = edc_gpu._ddot
old = lambda x, y: float(cp.dot(x, y)) if x.size <= edc_gpu._CHUNK else sum(
    float(cp.dot(x[i:i+edc_gpu._CHUNK], y[i:i+edc_gpu._CHUNK])) for i in range(0, x.size, edc_gpu._CHUNK))
out = dict(case=name, dim=int(e.dim), stored=stored, vector_GB=vec / 1e9)
for label, f in (('cp.dot (before)', old), ('cuBLAS ddot', fixed)):
    edc_gpu._ddot = f
    mp.free_all_blocks(); base = mp.total_bytes()
    r = e.ground_energy(tol=1e-12, maxit=600)
    E = r[0] if isinstance(r, tuple) else r
    E = float(E[0]) if hasattr(E, '__len__') else float(E)
    out[label] = dict(energy=E, extra_vectors=round((mp.total_bytes() - base) / vec, 3))
edc_gpu._ddot = fixed
print(json.dumps(out))
