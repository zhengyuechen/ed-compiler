#!/usr/bin/env python3
"""Device memory held by an ExcitationGPU, attribute by attribute (merged-pair B ran out of memory on YC8 at D = 480).

    mem_uexc.py ENGINE_DIR state.pkl [merged=1] [Sz=1 K=0] [hostbg=1]

Prints the bytes of every cupy array reachable from the excitation object (lists, dicts and helper objects down to
four levels), largest first, against the number of parameters n.  Each device allocation is counted once, under the
first attribute that reaches it (views of the shared work blocks are not counted again).  hostbg=1: the background is
served from the host copy (region_test.py hostbg=1), so the setup is measured without a second copy on the card."""
import sys, os, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import edc_ublock as ub
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[3:]); merged = kw.get('merged', '1') == '1'; sig = (int(kw.get('Sz', 1)), int(kw.get('K', 0))); hostbg = kw.get('hostbg', '0') == '1'


class HostBackground:                                                  # as in region_test.py
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X

st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7])
u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
if merged:
    big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3])
    uB = ub.block_uniform(u, cellB); geo = ug.Geometry(mB, 2, r0=2); uh = uB
else:
    geo = ug.Geometry(m5, 4, r0=4); uh = u
if hostbg:
    g = HostBackground(geo, uh)
else:
    g = ug.UniformGPU(geo, uh.dims, batched=not merged).from_host(uh); g.environments(tol=1e-12)
pool = cp.get_default_memory_pool(); pool.free_all_blocks(); base = pool.used_bytes()
ex = xg.ExcitationGPU(g, sig); pool.free_all_blocks(); used = pool.used_bytes() - base
seen = set()


def nb(x, depth=0):
    if isinstance(x, cp.ndarray):
        m = x.data.mem
        if m is None or id(m) in seen:
            return 0
        seen.add(id(m)); return m.size
    if depth > 4:
        return 0
    if isinstance(x, (list, tuple)):
        return sum(nb(y, depth+1) for y in x)
    if isinstance(x, dict):
        return sum(nb(y, depth+1) for y in x.values())
    if hasattr(x, '__dict__') and not isinstance(x, type):
        return sum(nb(y, depth+1) for y in vars(x).values())
    return 0


rows = sorted(((nb(v), k) for k, v in vars(ex).items()), reverse=True); gb = lambda b: b/2**30; counted = sum(b for b, _ in rows)
print(f'{"merged pairs" if merged else "one layer"}, D = {max(int(b.dims.sum()) for b in g.bond[:g.L])}, sigma = {sig}: n = {ex.n} parameters ({gb(8*ex.n):.2f} GB per real vector); '
      f'device memory used by the setup {gb(used):.2f} GB (counted below {gb(counted):.2f} GB); background object {gb(base):.2f} GB', flush=True)
for b, k in rows[:20]:
    if b:
        print(f'   {k:10s} {gb(b):7.2f} GB  ({b/(8*ex.n):.1f} n)', flush=True)
for name in ('BL', 'BR'):
    for l, T in enumerate(getattr(ex, name, None) or []):
        parts = sorted(((v.nbytes, k) for k, v in vars(T).items() if isinstance(v, cp.ndarray)), reverse=True)
        print(f'   {name}[{l}]: ' + ', '.join(f'{k} {gb(b):.2f}' for b, k in parts[:6]), flush=True)
