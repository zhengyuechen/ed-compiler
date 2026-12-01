#!/usr/bin/env python3
"""Device-memory census of a merged-pair ExcitationGPU: which allocations belong to one layer and which are shared, for
planning the by-layer two-card split.

    mem_census.py ENGINE_DIR state.pkl OUT.json [slab=4] [sigma=1:0]

Walks every cupy array reachable from the excitation object (attributes, lists, tuples, dicts, nested objects such as
the layer products, step and transfer objects, the background copy).  An array reached through index l of a list of
length L (or through an object reached that way) is charged to layer l, everything else to 'shared'.  Allocations are
counted once (by their memory block), at the first path that reaches them.  Also the in-use bytes of the pool after
construction and the largest named entries."""
import sys, os, json, pickle, time
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import edc_ublock as ub
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[4:]); slab = float(kw.get('slab', 4)); sigma = tuple(int(x) for x in kw.get('sigma', '1:0').split(':'))
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; out = sys.argv[3]


class HostBackground:                                          # as region_test.py (hostbg=1)
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X


m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB)
geoB = ug.Geometry(mB, 2, r0=2); t0 = time.perf_counter()
ex = xg.ExcitationGPU(HostBackground(geoB, uB), sigma, slab_gb=slab); cp.cuda.Device().synchronize()
L = ex.L; pool = cp.get_default_memory_pool()
seen_mem = set(); seen_obj = set(); owner = {}; entries = []


def walk(x, path, layer, depth=0):
    if depth > 8:
        return
    if isinstance(x, cp.ndarray):
        m = x.data.mem; key = id(m)
        if key in seen_mem:
            return
        seen_mem.add(key); entries.append(dict(path=path, layer=layer, bytes=int(m.size))); return
    if isinstance(x, (str, bytes, int, float, complex, bool, type(None), np.ndarray, np.generic)) or callable(x) and not hasattr(x, '__dict__'):
        return
    if id(x) in seen_obj:
        return
    seen_obj.add(id(x))
    if isinstance(x, (list, tuple)):
        per = len(x) == L and layer == 'shared'
        for i, y in enumerate(x):
            walk(y, f'{path}[{i}]', (f'layer{i}' if per else layer), depth+1)
    elif isinstance(x, dict):
        for k, y in list(x.items()):
            walk(y, f'{path}[{k!r}]', layer, depth+1)
    elif hasattr(x, '__dict__') and type(x).__module__ not in ('builtins',) and not isinstance(x, type):
        for k, y in list(vars(x).items()):
            walk(y, f'{path}.{k}', layer, depth+1)


walk(ex, 'ex', 'shared')
tot = {}
for e in entries:
    tot[e['layer']] = tot.get(e['layer'], 0) + e['bytes']
top = {}
for e in entries:                                               # group by attribute name (index stripped)
    import re
    name = re.sub(r'\[\d+\]', '[l]', e['path'])
    top.setdefault((name, e['layer'] if e['layer'] == 'shared' else 'layer'), 0)
    top[(name, e['layer'] if e['layer'] == 'shared' else 'layer')] += e['bytes']
res = dict(state=sys.argv[2], slab_gb=slab, sigma=sigma, bond_dimensions=[int(b.dims.sum()) for b in ex.bN[:L]], numbers=int(ex.n),
           pool_used_GiB=pool.used_bytes()/2**30, pool_total_GiB=pool.total_bytes()/2**30, census_GiB={k: v/2**30 for k, v in tot.items()},
           census_total_GiB=sum(tot.values())/2**30, largest=[dict(name=k[0], kind=k[1], GiB=v/2**30) for k, v in sorted(top.items(), key=lambda t: -t[1])[:40]])
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'largest'}), flush=True)
for r in res['largest']:
    print(f"  {r['GiB']:8.3f} GiB  {r['kind']:6s}  {r['name']}", flush=True)
print('done', flush=True)
