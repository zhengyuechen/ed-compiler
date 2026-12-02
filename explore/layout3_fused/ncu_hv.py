#!/usr/bin/env python3
"""Run two products of one engine on kagome 3 x 4 (189,090,447 states) for Nsight Compute.
    python explore/layout3_fused/ncu_hv.py stored|layout|fly"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cupy as cp
import edc_lattices as L, edc_sub as es, edc_layout3 as l3
mode = sys.argv[1]
if mode in ('stored', 'fly'):
    cl = L.LatticeCluster('kagome', (3, 0), (0, 4))
    e = es.SubEngine(cl.heisenberg(1.0), 18, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored='auto' if mode == 'stored' else False)
    n = e.dim; mv = e.matvec
    print('stored bytes', getattr(e, 'stored_bytes', 0), 'nnz', getattr(e, 'stored_nnz', 0), 'format', getattr(e, 'stored_format', None), flush=True)
else:
    lay = l3.Layout3Fly((3, 0), (0, 4)); lay.to_gpu(); n = lay.dim; mv = lay.matvec_gpu
x = cp.asarray(np.random.default_rng(0).standard_normal(n)); y = cp.empty_like(x)
for _ in range(2):
    mv(x, y)
cp.cuda.Stream.null.synchronize(); print('dim', n, 'done', flush=True)
