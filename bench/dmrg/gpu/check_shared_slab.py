#!/usr/bin/env python3
"""Shared S^L / S^R block (edc_dmrg_gpu3g1slab) against v3gr2 (edc_dmrg_gpu3gr) on identical input.  Runs on the kernel
emulation without a GPU (the label loops of eg.Product then stand in for the grouped cuBLAS calls; everything must be
identical) or on a GPU (grouped cuBLAS calls; differences are recorded, the sweep energies must agree to 1e-8):

    PYTHONPATH=bench/dmrg/gpu/fakecupy python bench/dmrg/gpu/check_shared_slab.py [Lx c D sz K [out.json]]

1. Per layer of a prepared state: one product with the effective Hamiltonian on random vectors, shared against separate
   blocks, with the shared block filled with NaN before every product (a read of stale slab data would show), and
   against the compiled host product where the model is small enough for the host engine.
2. The full schedule of eg.run (expansion on, so the moves build their slabs) with both classes from the same seed:
   energy of every sweep, every tensor, the bond dimensions, the solve records (vectors used, residuals)."""
import sys, os, json
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_gpu as eg, edc_dmrg_gpu3g as e3g, edc_dmrg_gpu3gr as e3gr, edc_dmrg_gpu3g1slab as e31s

EMU = not hasattr(cp.cuda, 'device')
if EMU:                                                                 # kernel emulation: no cuBLAS, eg.Product's label loops are used
    e3g._LIB = False
    if not hasattr(cp.cuda, 'memory'):
        cp.cuda.memory = type('memory', (), dict(OutOfMemoryError=MemoryError))
a = sys.argv[1:]; Lx, c, D, sz, K = (int(x) for x in (a[:5] + ['3', '4', '48', '1', '1'][len(a[:5]):])); out = a[5] if len(a) > 5 else None
lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; nup = N//2 + sz; res = dict(lattice=lat.name, N=N, D=D, Sz=sz, K=K)
_p = lambda x: x.ctypes.data; rng = np.random.default_rng(7)

# 1. products, layer by layer, on a host-prepared state
eng = eg.DMRGGPU(model, nup, K); eng.host = True; eng.sweep(D, 1e-2, 1e-6); eng.sweep(D, 1e-2, 1e-6); rows = []
for r in range(eng.n):
    p = eng.plan[r]; n = p.size; Ha = e3g.ProductG(eng, r, {}); Hb = e31s.ProductG1slab(eng, r, {}); dmax = 0.0; hmax = 0.0
    assert Hb.SL.base is Hb.SR.base or Hb.SL.base is Hb.SR or Hb.SR.base is Hb.SL, 'slabs do not share a block'
    for t in range(3):
        v = rng.standard_normal(n); ref = np.zeros(n); U = np.empty(n); oU = np.empty(n)
        eng.lib.heff(p.ref, _p(eng.LH[r]), _p(eng.GL[r]), _p(eng.RH[r+1]), _p(eng.GR[r+1]), _p(eng.Q[r]), _p(eng.P[r+1]), _p(v), _p(ref), _p(U), _p(oU))
        (Hb.SL if Hb.SL.size >= Hb.SR.size else Hb.SR).fill(np.nan)
        ya = cp.asnumpy(Ha.apply(cp.asarray(v))); yb = cp.asnumpy(Hb.apply(cp.asarray(v)))
        assert np.isfinite(yb).all() and np.linalg.norm(ref) > 0.1*np.linalg.norm(v); dmax = max(dmax, float(np.abs(ya-yb).max())); hmax = max(hmax, float(np.abs(yb-ref).max()))
    rows.append(dict(layer=r, n=int(n), SL=int(Ha.SL.size), SR=int(Ha.SR.size), shared=int(max(Hb.SL.size, Hb.SR.size)), shared_minus_separate=dmax, shared_minus_host=hmax, norm_Hv=float(np.linalg.norm(ref))))
    print(f'layer {r}: n {n}, S^L {Ha.SL.size}, S^R {Ha.SR.size}: shared - separate {dmax:.1e}, shared - host {hmax:.1e} (|Hv| {np.linalg.norm(ref):.2f})', flush=True)
    if r < eng.n-1:
        eng.move_right(r, D, 0.0)
res['products'] = rows; res['emulation'] = EMU; res['grouped'] = bool(getattr(Ha, 'grouped', False))
assert max(q['shared_minus_separate']/q['norm_Hv'] for q in rows) <= (0.0 if EMU else 1e-13) and max(q['shared_minus_host']/q['norm_Hv'] for q in rows) < 1e-12

# 2. the full schedule with both classes
runs = {}
for name, cls in (('v3gr2', e3gr.DMRGGPU3gr), ('1slab', e31s.DMRGGPU3g1slab)):
    cp.random.seed(0); E, e, sweeps = eg.run(model, D, nup=nup, K=K, cls=cls, seed=0, log=None)
    runs[name] = dict(E=[s['E'] for s in sweeps], M=[cp.asnumpy(m) for m in e.M], dims=[b.dims.copy() for b in e.bond], reslog=e.reslog, products=e.stats['products'])
    print(name, 'sweeps', len(sweeps), 'E', repr(E), 'products', e.stats['products'], 'solves', len(e.reslog), flush=True)
x, y = runs['v3gr2'], runs['1slab']
res['sweeps'] = len(x['E']); res['E'] = x['E'][-1]; res['products_total'] = int(x['products']); res['solves'] = len(x['reslog'])
res['max_dE'] = max(abs(u-v) for u, v in zip(x['E'], y['E'])); res['dims_equal'] = all(np.array_equal(u, v) for u, v in zip(x['dims'], y['dims']))
res['max_dM'] = max(float(np.abs(u-v).max()) for u, v in zip(x['M'], y['M'])) if res['dims_equal'] else None
res['reslog_equal'] = x['reslog'] == y['reslog']; res['products_equal'] = x['products'] == y['products']
print({k: v for k, v in res.items() if k != 'products'})
if out:
    json.dump(res, open(out, 'w'), indent=1)
if EMU:
    assert res['max_dE'] == 0.0 and res['dims_equal'] and res['max_dM'] == 0.0 and res['reslog_equal'] and res['products_equal']
else:                                                                  # on a device: bitwise equality is reported, not required
    assert res['max_dE'] < 1e-8
print('ok')
