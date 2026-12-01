#!/usr/bin/env python3
"""ExcitationGPU with the background slab stacks stored (lean=False) against built before use (lean=True), same state and
momentum: levels, time per momentum, device memory of the setup.

    cmp_lean.py ENGINE_DIR state.pkl [merged=0|1] [cases=Sz:K:p,...]"""
import sys, os, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import edc_ublock as ub
import umps, big_layers

kw = dict(a.split('=', 1) for a in sys.argv[3:]); merged = kw.get('merged', '0') == '1'; cases = [tuple(float(x) for x in s.split(':')) for s in kw.get('cases', '1:0:0,0:2:1').split(',')]
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7])
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
if merged:
    big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3])
    uB = ub.block_uniform(u, cellB); g = ug.UniformGPU(ug.Geometry(mB, 2, r0=2), uB.dims, batched=False).from_host(uB); del uB
else:
    g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims']).from_host(u)
g.environments(tol=1e-12); del u; pool = cp.get_default_memory_pool()
for dS, K, pn in cases:
    res = {}
    for lean in (False, True):
        pool.free_all_blocks(); b0 = pool.used_bytes(); ex = xg.ExcitationGPU(g, (int(dS), int(K)), lean=lean); setup = (pool.used_bytes()-b0)/2**30
        w, _, info = ex.lowest(pn*np.pi, k=2, tol=1e-7, maxit=900); res[lean] = np.sort(w)
        print(f'{"merged" if merged else "one layer"} D = {max(int(b.dims.sum()) for b in g.bond[:g.L])}, S_z = {int(dS)}, K = {int(K)}, p = {pn:.0f} pi, lean = {lean}: '
              + ', '.join(f'{x:.8f}' for x in np.sort(w)) + f'   ({ex.n} numbers, setup {setup:.2f} GB, {info["applications"]} products, {info["seconds"]:.0f} s, peak {info["peak_gb"]:.1f} GB)', flush=True)
        del ex
    print(f'   difference {float(np.abs(res[False]-res[True]).max()):.1e}', flush=True)
