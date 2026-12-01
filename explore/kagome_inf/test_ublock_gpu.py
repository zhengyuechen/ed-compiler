#!/usr/bin/env python3
"""Test of edc_ublock.block_uniform on the device (overlaps_gpu, _merge_gpu) against the host path.

    test_ublock_gpu.py ENGINE_DIR state.pkl OUT.json [cpu=1] [sparse=N]

cpu=1: both paths, largest difference of every merged tensor (A_L, A_R, A_C) and the times; cpu=0: the device path only.
Both: the merged state's energy per spin on the device against the one-layer state's (the same state)."""
import sys, os, json, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_ublock as ub
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[4:]); st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; outp = sys.argv[3]; do_cpu = kw.get('cpu', '1') == '1'
big_layers.enable(ed, 12)
if kw.get('sparse'):
    import edc_sparse_layers as esl; esl.enable(ed, int(kw['sparse']), 20)
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims'], batched=False).from_host(u); g.environments(tol=1e-12); e1 = g.e/(6*c); g.release(); del g
mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3])
res = dict(state=sys.argv[2], c=c, e_one_layer=e1)
t0 = time.perf_counter(); uG = ub.block_uniform(u, cellB, gpu=True); res['seconds_gpu'] = time.perf_counter()-t0
print(f'YC{2*c}: block_uniform on the device {res["seconds_gpu"]:.1f} s', flush=True)
if do_cpu:
    t0 = time.perf_counter(); uC = ub.block_uniform(u, cellB, gpu=False); res['seconds_cpu'] = time.perf_counter()-t0; d = 0.0
    for name in ('AL', 'AR', 'AC'):
        for j in range(cellB.L):
            A, B = getattr(uG, name)[j], getattr(uC, name)[j]; assert set(A) == set(B), f'{name}[{j}]: different blocks'
            d = max(d, max(float(np.abs(A[k] - B[k]).max()) for k in A))
    res['largest_difference'] = d; print(f'   host {res["seconds_cpu"]:.1f} s; largest difference of the merged tensors {d:.1e}', flush=True)
gB = ug.UniformGPU(ug.Geometry(mB, 2, r0=2), uG.dims, batched=False).from_host(uG); gB.environments(tol=1e-12); eB = gB.e/(6*c)
res['e_merged'] = eB; res['energy_difference'] = abs(eB - e1); print(f'   merged energy per spin {eB:.12f}, one layer {e1:.12f}, difference {abs(eB-e1):.1e}', flush=True)
ok = res['energy_difference'] < 1e-10 and res.get('largest_difference', 0.0) < 1e-10
res['passed'] = ok; json.dump(res, open(outp, 'w'), indent=1); print('test_ublock_gpu: ' + ('passed' if ok else 'FAILED'), flush=True)
