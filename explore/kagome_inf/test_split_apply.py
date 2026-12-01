#!/usr/bin/env python3
"""Test of ExcitationGPU._apply_split: the effective Hamiltonian at complex momenta or on complex vectors
through the real grouped steps, unchunked and with slabs in label ranges, against the complex label loops of apply().

    test_split_apply.py ENGINE_DIR state.pkl OUT.json [ps=0.1,0,1] [space=both] [slab=1e-4]

For each space (one layer, merged pairs) and momentum p/pi: a random complex x; y_ref = apply(x) on an unchunked engine
(complex: label loops), y_split = _apply_split(x) on the same engine, y_chunk = apply(x) on an engine with slab_gb = slab
(chunked: routed to _apply_split); relative differences below 1e-12 pass (source, first coefficient 1e-12; ten coefficients 1e-6).  Then 10 probe-started Lanczos coefficients
(cell total spin) on both engines."""
import sys, os, json, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import edc_ublock as ub
import edc_uprobe as pr
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[4:]); st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; outp = sys.argv[3]
ps = [float(x) for x in kw.get('ps', '0.1,0,1').split(',')]; spaces = {'one': ['one'], 'two': ['two'], 'both': ['one', 'two']}[kw.get('space', 'both')]; slab = float(kw.get('slab', 1e-4))
big_layers.enable(ed, 12)
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
sp_ = dict(one=(cell, u, ug.Geometry(m5, 4, r0=4)))
if 'two' in spaces:
    mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB); sp_['two'] = (cellB, uB, ug.Geometry(mB, 2, r0=2))
res = dict(state=sys.argv[2], c=c, slab=slab, cases=[]); fails = []
rel = lambda a, b: float(cp.linalg.norm(a - b)/cp.linalg.norm(b))
for name in spaces:
    cl, uu, gg = sp_[name]; ex = xg.ExcitationGPU(pr.HostBackground(gg, uu), (1, 0)); exc = xg.ExcitationGPU(pr.HostBackground(gg, uu), (1, 0), slab_gb=slab)
    print(f'{name}: {ex.n} parameters; chunked engine: chunked {exc.chunked}, lean {exc.lean}', flush=True)
    rs = cp.random.RandomState(7); x = rs.standard_normal(ex.n) + 1j*rs.standard_normal(ex.n); x = ex.project(x)
    for pn in ps:
        p = pn*np.pi; t0 = time.perf_counter(); yr = ex.apply(x, p); t1 = time.perf_counter(); ys = ex._apply_split(x, p); t2 = time.perf_counter(); yc = exc.apply(x, p); t3 = time.perf_counter()
        row = dict(space=name, p_over_pi=pn, split_vs_loops=rel(ys, yr), chunked_vs_loops=rel(yc, yr), seconds_loops=t1-t0, seconds_split=t2-t1, seconds_chunked=t3-t2)
        if abs(np.sin(p)) < 1e-14:                                     # real momentum: the real grouped path of both engines on Re x
            xr = cp.ascontiguousarray(x.real); row['real_chunked_vs_real'] = rel(exc.apply(xr, p), ex.apply(xr, p))
        print('   ' + ', '.join(f'{k} {v:.2e}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()), flush=True)
        if max(v for k, v in row.items() if k.endswith('_vs_loops') or k.startswith('real_')) > 1e-12:
            fails.append(row)
        res['cases'].append(row)
    ops = pr.linear_ops(cl, [np.ones(cl.kind[a].n) for a in range(cl.L)], '+')
    for pn in ps:
        if abs(np.sin(pn*np.pi/2)) < 1e-12:
            continue
        y, _ = pr.source(ex, uu, ops, pn*np.pi); yc_, _ = pr.source(exc, uu, ops, pn*np.pi)
        a = pr.lanczos(ex, y, pn*np.pi, m=10)['alpha']; b = pr.lanczos(exc, yc_, pn*np.pi, m=10)['alpha']; d = float(np.max(np.abs(np.array(a) - np.array(b))))
        row = dict(space=name, p_over_pi=pn, probe='total', source_difference=rel(yc_, y), first_moment_difference=abs(a[0]-b[0]), lanczos_alpha_difference=d); print('   ' + str(row), flush=True); res['cases'].append(row)
        if row['source_difference'] > 1e-12 or row['first_moment_difference'] > 1e-12 or d > 1e-6:      # later coefficients: rounding grows along a Lanczos run
            fails.append(row)
    del ex, exc; cp.get_default_memory_pool().free_all_blocks(); json.dump(res, open(outp, 'w'), indent=1)
res['failed'] = fails; json.dump(res, open(outp, 'w'), indent=1)
print('test_split_apply: ' + ('all passed' if not fails else f'FAILED {fails}'), flush=True)
