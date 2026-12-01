#!/usr/bin/env python3
"""Why did a host SVD fail when a saved 132-spin state was continued at D = 2400?  One sweep with expansion,
the host SVD wrapped: on failure print the block's shape, finiteness, norm and its singular values from LAPACK gesvd."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, scipy.linalg as sl, cupy as cp, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_gpu3r as e3r
f = sys.argv[1]; Lx, c, D = (int(v) for v in sys.argv[2:5]); model = ed.Model(ed.kagome_cylinder(Lx, c))
eng = st.load_state(f, model, cls=e3r.DMRGGPU3r)
bad = [int(r) for r in range(eng.n) if not bool(cp.isfinite(eng.M[r]).all())]; print('layers with non-finite tensor entries after loading:', bad, flush=True)
for r in range(eng.n):
    for a in (eng.LH[r], eng.GL[r], eng.RH[r], eng.GR[r]):
        if a is not None and not bool(cp.isfinite(a).all()):
            print('non-finite environment at layer', r, flush=True)
orig = e3r.DMRGGPU3r._host_svds
def wrapped(self, blocks):
    try:
        return orig(self, blocks)
    except np.linalg.LinAlgError:
        for q, A in blocks.items():
            a = cp.asnumpy(A); fin = bool(np.isfinite(a).all())
            try:
                np.linalg.svd(a, full_matrices=False); ok = 'gesdd ok'
            except np.linalg.LinAlgError:
                ok = 'gesdd FAILS'
            sv = sl.svd(a, compute_uv=False, lapack_driver='gesvd') if fin else None
            print(f'block {q}: shape {a.shape}, finite {fin}, norm {np.linalg.norm(a) if fin else float("nan"):.3e}, {ok}' + (f', gesvd singular values {sv[:3]} ... {sv[-3:]}' if sv is not None else ''), flush=True)
        raise
e3r.DMRGGPU3r._host_svds = wrapped
for sw, (al, tol) in enumerate(((1e-2, 3e-5), (1e-2, 3e-5))):
    t = time.perf_counter(); E = eng.sweep(D, al, tol); print(f'sweep {sw+1}: E = {E:.8f}, {time.perf_counter()-t:.1f} s, largest bond {max(eng.bond_sizes())}', flush=True)
