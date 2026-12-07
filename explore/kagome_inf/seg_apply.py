#!/usr/bin/env python3
"""Segment timing of one excitation product (ExcitationGPU.apply) of the merged pair on one card, for choosing how to
split the product over two cards ( /).

    seg_apply.py ENGINE_DIR state.pkl OUT.json [products=5] [slab=4] [sigma=1:0] [p=0]

Builds the merged-pair excitation as region_test.py does with hostbg=1 slab=GB, then times one warm-up and `products`
applications.  Every timed call is wrapped and the device synchronised before and after it, so the segments are wall
times of finished device work; nested calls are subtracted from their parents (exclusive times), so the segments add up
to the product.  Segments: project; m2u / u2m layout changes; load_vector; open_left; B-steps of the left and right
environments per layer; each GMRES (lhs applications, the per-layer transfer steps inside it, the rest = Gram-Schmidt
and the small host problem); local terms per layer (HX[l].apply = B on its own layer, steps.local = the environment
terms of that layer); the rest of apply.  Also the sizes of the vectors and environment blocks and the in-use peak."""
import sys, os, time, json, pickle, gc
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.excitations as xg
import edc.umps.block as ub
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[4:]); nprod = int(kw.get('products', 5)); slab = float(kw.get('slab', 4))
sigma = tuple(int(x) for x in kw.get('sigma', '1:0').split(':')); p = float(kw.get('p', 0))*np.pi
st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; out = sys.argv[3]
sync = lambda: cp.cuda.Device().synchronize()


class Timer:
    """Inclusive and exclusive wall seconds per name; children are subtracted from their parent."""
    def __init__(self):
        self.stack = []; self.incl = {}; self.excl = {}; self.calls = {}; self.on = False

    def wrap(self, name, f):
        def g(*a, **k):
            if not self.on:
                return f(*a, **k)
            nm = name(*a, **k) if callable(name) else name
            sync(); t0 = time.perf_counter(); self.stack.append([nm, 0.0])
            try:
                return f(*a, **k)
            finally:
                sync(); dt = time.perf_counter()-t0; _, child = self.stack.pop()
                self.incl[nm] = self.incl.get(nm, 0.0)+dt; self.excl[nm] = self.excl.get(nm, 0.0)+dt-child; self.calls[nm] = self.calls.get(nm, 0)+1
                if self.stack:
                    self.stack[-1][1] += dt
        return g

    def reset(self):
        self.incl.clear(); self.excl.clear(); self.calls.clear()


class HostBackground:                                          # as region_test.py (hostbg=1)
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X


class Peak(cp.cuda.MemoryHook):
    name = 'seg_peak'

    def __init__(self):
        self.pool = cp.get_default_memory_pool(); self.peak = self.pool.used_bytes()

    def malloc_postprocess(self, **k):
        self.peak = max(self.peak, self.pool.used_bytes())


rec = dict(state=sys.argv[2], c=c, slab_gb=slab, sigma=sigma, p_over_pi=p/np.pi, products=nprod, device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
t0 = time.perf_counter(); big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB)
geoB = ug.Geometry(mB, 2, r0=2); rec['seconds_merge'] = time.perf_counter()-t0
hk = Peak(); hk.__enter__(); t0 = time.perf_counter()
ex = xg.ExcitationGPU(HostBackground(geoB, uB), sigma, slab_gb=slab); sync(); rec['seconds_construction'] = time.perf_counter()-t0
ex.residuals = []                                                 # lowest() sets this list of GMRES residuals; apply is called directly here
hk.__exit__(None, None, None); rec['construction_in_use_peak_GiB'] = hk.peak/2**30
L = ex.L; it8 = 8 if abs(np.sin(p)) < 1e-14 else 16
rec['bond_dimensions'] = [int(b.dims.sum()) for b in ex.bN[:L]]
rec['numbers'] = int(ex.n); rec['vector_bytes'] = int(ex.n)*it8; rec['layer_numbers'] = [int(ex.xoff[l+1]-ex.xoff[l]) for l in range(L)]
sz = lambda o: [int(o[l][-1]) for l in range(L)]
rec['environment_numbers'] = dict(LB=sz(ex.oLB), LX=sz(ex.oLX), R1=sz(ex.oR1), RY=sz(ex.oRY))
rec['slab_block_bytes'] = int(ex._slab.nbytes); rec['work_block_bytes'] = int(sum(w.nbytes for w in ex._work)); rec['chunked'] = bool(ex.chunked); rec['batched'] = bool(ex.batched)
rec['in_use_after_construction_GiB'] = cp.get_default_memory_pool().used_bytes()/2**30
print(json.dumps({k: v for k, v in rec.items()}), flush=True)

T = Timer(); gm = []                                              # one record per GMRES call
ex.project = T.wrap('project', ex.project)
xg.m2u = T.wrap('m2u', xg.m2u); xg.u2m = T.wrap('u2m', xg.u2m)
st_ = ex.steps
st_.load_vector = T.wrap('load_vector', st_.load_vector)
st_.open_left = T.wrap(lambda l, *a, **k: f'open_left[{l}]', st_.open_left)
st_.left = T.wrap(lambda l, *a, **k: f'left_step_B[{l}]' if (a[2] if len(a) > 2 else k.get('B')) is not None else f'left_step[{l}]', st_.left)
st_.right = T.wrap(lambda l, *a, **k: f'right_step_B[{l}]' if (a[3] if len(a) > 3 else k.get('B')) is not None else f'right_step[{l}]', st_.right)
st_.local = T.wrap(lambda l, *a, **k: f'local[{l}]', st_.local)
for l in range(L):
    ex.HX[l].apply = T.wrap(f'HX[{l}].apply', ex.HX[l].apply)
    if ex.batched:
        ex.BL[l].apply = T.wrap(f'gmres_transfer_left[{l}]', ex.BL[l].apply); ex.BR[l].apply = T.wrap(f'gmres_transfer_right[{l}]', ex.BR[l].apply)
side = {'name': None, 'k': 0}
ex._left_envs = T.wrap('left_envs', ex._left_envs); ex._right_envs = T.wrap('right_envs', ex._right_envs)
_gm = ug.gmres


def gmres(apply, b, x0=None, tol=1e-12, restart=60, maxiter=40):
    parent = T.stack[-1][0] if T.stack else '?'; tag = 'gmres_left' if parent == 'left_envs' else ('gmres_right_R1' if not any(g['tag'] == 'gmres_right_R1' and g['product'] == side['k'] for g in gm) else 'gmres_right_H')
    n = [0]
    def ap(v):
        n[0] += 1; return apply(v)
    f = T.wrap(tag, _gm); x, r = f(ap, b, x0, tol, restart, maxiter)
    if T.on:
        gm.append(dict(product=side['k'], tag=tag, lhs_applications=n[0], rhs_numbers=int(b.size), rhs_bytes=int(b.nbytes), relative_residual=float(r)))
    return x, r


ug.gmres = gmres
ex.apply = T.wrap('apply', ex.apply)

rng = cp.random.default_rng(7); x = rng.standard_normal(ex.n) if it8 == 8 else rng.standard_normal(ex.n)+1j*rng.standard_normal(ex.n)
x = ex.project(x); x /= cp.linalg.norm(x)
rows = []
for k in range(nprod+1):                                          # product 0: warm-up (kernel compilation, first allocations)
    side['k'] = k; T.reset(); T.on = True; gc.collect(); hk = Peak(); used0 = cp.get_default_memory_pool().used_bytes(); hk.__enter__()
    y = ex.apply(x, p, 1e-12)
    hk.__exit__(None, None, None); T.on = False
    row = dict(product=k, seconds=T.incl['apply'], exclusive={n: v for n, v in sorted(T.excl.items())}, calls=dict(T.calls), in_use_peak_GiB=hk.peak/2**30,
               in_use_before_GiB=used0/2**30, pool_total_GiB=cp.get_default_memory_pool().total_bytes()/2**30, gmres=[g for g in gm if g['product'] == k])
    rows.append(row); y /= cp.linalg.norm(y); x = y; del y          # in place: no third vector next to the construction
    print(f'product {k}: {row["seconds"]:.3f} s, in-use peak {row["in_use_peak_GiB"]:.2f} GiB; ' + ', '.join(f'{n} {v:.3f}' for n, v in sorted(T.excl.items(), key=lambda t: -t[1])[:12])
          + '; gmres ' + ', '.join(f'{g["tag"]} {g["lhs_applications"]}x{g["rhs_bytes"]/2**20:.2f} MiB' for g in row['gmres']), flush=True)
    json.dump(dict(setup=rec, products=rows), open(out, 'w'), indent=1)


def group(name):                                                  # the table the split choice reads
    if name.startswith('HX['):
        return 'local: HX[l].apply (B on its own layer)'
    if name.startswith('local['):
        return 'local: steps.local (environment terms of the layer)'
    if name.startswith('gmres_transfer'):
        return 'GMRES: transfer steps (lhs)'
    if name.startswith('gmres'):
        return 'GMRES: Gram-Schmidt + host least squares'
    if name.startswith(('left_step_B', 'right_step_B', 'open_left')):
        return 'environments: B-steps outside GMRES'
    if name.startswith(('left_step[', 'right_step[')):
        return 'environments: other steps'
    if name in ('project',):
        return 'project'
    if name in ('m2u', 'u2m', 'load_vector'):
        return 'layout changes + load_vector'
    return 'rest of apply / env functions'


meas = rows[1:]; summ = {}
for r in meas:
    for n, v in r['exclusive'].items():
        summ.setdefault(n, []).append(v)
seg = {n: float(np.mean(v)) for n, v in summ.items()}; grp = {}
for n, v in seg.items():
    grp[group(n)] = grp.get(group(n), 0.0)+v
tot = float(np.mean([r['seconds'] for r in meas]))
res = dict(setup=rec, products=rows, mean_seconds=tot, mean_exclusive=seg, groups=grp, per_layer={l: {n: v for n, v in seg.items() if f'[{l}]' in n} for l in range(L)},
           gmres_mean={t: dict(lhs_applications=float(np.mean([g['lhs_applications'] for r in meas for g in r['gmres'] if g['tag'] == t])),
                               rhs_bytes=next((g['rhs_bytes'] for g in meas[0]['gmres'] if g['tag'] == t), None)) for t in ('gmres_left', 'gmres_right_R1', 'gmres_right_H')},
           in_use_peak_GiB=max(r['in_use_peak_GiB'] for r in meas), pool_total_GiB=max(r['pool_total_GiB'] for r in meas))
json.dump(res, open(out, 'w'), indent=1)
print(f'mean over {len(meas)} products: {tot:.3f} s per product; in-use peak {res["in_use_peak_GiB"]:.2f} GiB, pool {res["pool_total_GiB"]:.2f} GiB', flush=True)
for n, v in sorted(grp.items(), key=lambda t: -t[1]):
    print(f'  {n:55s} {v:8.3f} s  {100*v/tot:5.1f}%', flush=True)
for n, v in sorted(seg.items(), key=lambda t: -t[1]):
    print(f'    {n:40s} {v:8.3f} s  calls {meas[-1]["calls"].get(n)}', flush=True)
print('gmres: ' + json.dumps(res['gmres_mean']), flush=True)
print('done', flush=True)
