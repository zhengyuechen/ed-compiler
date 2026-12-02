#!/usr/bin/env python3
"""Spectrum cost of real, phase-real and complex sources in a real translation sector (kagome Heisenberg, S_z = 0,
Gamma): the split complex path (fast=False: two scalar products per step) against the dispatch (phase-real sources as
real Krylov chains, complex sources as one batched two-column pass).

    python bench/dsf_complex_bench.py A1x A1y A2x A2y device [steps]

One JSON line per source kind: dim, seconds per H phi (best of 5) and per spectrum (best of 3, excludes the engine and
the first batched compile), the path taken and the largest relative difference of the first six moments."""
import sys, json, time
import numpy as np
import edc_lattices as lattices
import edc_dsf as dsf

a = sys.argv[1:]
A1, A2, dev = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), a[4]
steps = int(a[5]) if len(a) > 5 else 30
cl = lattices.LatticeCluster('kagome', A1, A2)
t0 = time.time(); e = dsf.TranslationSector(cl.heisenberg(1), cl.N // 2, cl, (0.0, 0.0), device=dev); setup = time.time() - t0
assert e.real
xp = e.xp
sync = (lambda: xp.cuda.get_current_stream().synchronize()) if dev == 'gpu' else (lambda: None)
rng = np.random.default_rng(0)
u = rng.standard_normal(e.dim); z = u + 1j*rng.standard_normal(e.dim)
sources = dict(real=xp.asarray(u.astype(complex)), phase_real=xp.asarray(u*np.exp(0.7j)), complex=xp.asarray(z))
del u, z


def best(f, n):
    b = np.inf
    for _ in range(n):
        sync(); t = time.perf_counter(); r = f(); sync(); b = min(b, time.perf_counter() - t)
    return b, r


fast_w, slow_w = dsf._ComplexEngine(e), dsf._ComplexEngine(e, batched=False)
for name, phi in sources.items():
    y = xp.empty_like(phi)
    fast_w.matvec(phi, y)                                   # compile / warm
    t_slow, _ = best(lambda: slow_w.matvec(phi, y), 5)
    t_fast, _ = best(lambda: fast_w.matvec(phi, y), 5)
    v, rec = dsf.phase_real(phi)
    t_real = None
    if v is not None:
        yr = xp.empty_like(v); e.matvec(v, yr)
        t_real, _ = best(lambda: e.matvec(v, yr), 5); del yr
    dsf.spectrum(e, phi, 0.0, steps=3)                      # warm both paths
    dsf.spectrum(e, phi, 0.0, steps=3, fast=False)
    s_slow, rs = best(lambda: dsf.spectrum(e, phi, 0.0, steps=steps, fast=False), 3)
    s_fast, rf = best(lambda: dsf.spectrum(e, phi, 0.0, steps=steps), 3)
    mom = lambda r: np.array([np.sum(r['weights']*r['poles']**j) for j in range(6)])
    md = float(np.max(np.abs(mom(rf) - mom(rs))/np.maximum(1.0, np.abs(mom(rs)))))
    print(json.dumps(dict(cluster=[A1, A2], N=cl.N, device=dev, dim=int(e.dim), setup_s=round(setup, 2), source=name,
                          path=rf['source']['path'], hphi_split_s=t_slow, hphi_two_column_s=t_fast, hphi_real_s=t_real,
                          spectrum_steps=steps, spectrum_split_s=s_slow, spectrum_dispatch_s=s_fast,
                          ratio=s_slow/s_fast, moment_rel_diff=md)), flush=True)
