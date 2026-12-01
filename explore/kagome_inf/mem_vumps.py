#!/usr/bin/env python3
"""Where the device memory of one VUMPS iteration goes: a saved infinite YC state, three settings
(default; batched=False; batched=False with slab-range environment growth), in-use peaks (allocator hook) per phase:
construction + environments, the layer product H_AC of every layer (one application and a short Lanczos), H_C.

    mem_vumps.py ENGINE_DIR state.pkl OUT.json [slab=4]"""
import sys, os, json, time, pickle, gc
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import umps

st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; outp = sys.argv[3]; kw = dict(a.split('=', 1) for a in sys.argv[4:]); slab = float(kw.get('slab', 4))
m5 = ed.Model(ed.kagome_cylinder(5, c)); geo = ug.Geometry(m5, 4, r0=4); cell = umps.Cell(ed, m5, [4, 5, 6, 7])
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
pool = cp.get_default_memory_pool()


class Peak(cp.cuda.MemoryHook):
    name = 'peak'

    def __init__(self):
        self.peak = 0

    def malloc_postprocess(self, **kw):
        self.peak = max(self.peak, pool.used_bytes())

    def reset(self):
        self.peak = pool.used_bytes()


hook = Peak(); hook.__enter__(); res = dict(state=sys.argv[2], bond_dimensions=[int(sum(d.values())) for d in st['dims']], settings=[])
for name, batched, cap in (('default', True, None), ('lean', False, None), ('lean+slab', False, slab)):
    gc.collect(); pool.free_all_blocks(); row = dict(setting=name, phases={}); t0 = time.perf_counter()
    hook.reset(); g = ug.UniformGPU(geo, u.dims, batched=batched).from_host(u)
    if cap:
        g.slab_cap = int(cap*2**30/8)
    row['phases']['construction_GB'] = hook.peak/2**30; hook.reset(); g.environments(tol=1e-12); row['phases']['environments_GB'] = hook.peak/2**30
    row['phases']['held_after_environments_GB'] = pool.used_bytes()/2**30
    for l in range(4):
        hook.reset(); H = g.product(l); y = H.apply(g.AC[l]); row['phases'][f'product_layer{l}_GB'] = hook.peak/2**30
        hook.reset(); _, ac, cnt = ug.lanczos(H.apply, g.AC[l], 1e-6, maxit=8, restarts=1); row['phases'][f'lanczos_layer{l}_GB'] = hook.peak/2**30
        hook.reset(); z = g._hc_grouped((l+1) % 4)(g.C[(l+1) % 4]); row['phases'][f'hc_grouped_bond{(l+1) % 4}_GB'] = hook.peak/2**30
        del H, y, ac, z
    row['seconds'] = time.perf_counter()-t0; row['energy_per_spin'] = g.e/(6*c); res['settings'].append(row)
    print(name, json.dumps({k: round(v, 2) for k, v in row['phases'].items()}), f'e {row["energy_per_spin"]:.10f}, {row["seconds"]:.0f} s', flush=True)
    g.release(); del g; json.dump(res, open(outp, 'w'), indent=1)
print('mem_vumps: done', flush=True)
