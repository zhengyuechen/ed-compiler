#!/usr/bin/env python3
"""The layout engine on the periodic Heisenberg chain at momentum zero with reflection (the twofold rotation of this one-row cluster; and optionally spin flip): the
sectors of the published single-node benchmarks of XDiag (arXiv:2505.02901 Table 1) and lattice-symmetries
(arXiv:2308.16712 Figs. 7, 9), as bench/chain_bench.py does for the sub engine.  Times the set-up and one product.
Usage: bench_chain.py N irrep(A1|A2) flip(0|1|-1) device(cpu|gpu) [check] [sub] [fp32] [host]
  fp32: single-precision vectors; with check also the energy of the Ritz vector summed in double (host: the vector is
  summed in host memory during the replay, so the device holds two vectors throughout)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc, edc_lattice as el, edc_sub, edc_glayout, edc_hubbard_sym as hs
N, ir, flip, device = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
cl = el.Cluster((N, 0), (0, 1)); m = edc.ring(N); out = dict(N=N, irrep=ir, flip=flip, device=device)
if 'nolayout' in sys.argv:
    import cupy as cp
    t0 = time.perf_counter(); e = edc_sub.SubEngine(m, N//2, cl, (0.0, 0.0), ir, flip, device=device, point_ops=['E', 'C2'], stored=0)
    out.update(sub_dim=e.dim, sub_setup=time.perf_counter()-t0, sub_fly_product=e.time_matvec(1), sub_pool_gib=cp.get_default_memory_pool().total_bytes()/2**30)
    E, it, t = e.ground_energy(tol=1e-11); out.update(sub_E=E, sub_steps=it, sub_lanczos_seconds=t)
    print(json.dumps(out), flush=True); sys.exit(0)
t0 = time.perf_counter()
prec = 'fp32' if 'fp32' in sys.argv else 'fp64'; out['precision'] = prec
g = edc_glayout.LayoutEngine(m, N//2, cl, (0.0, 0.0), ir, flip, device=device, point_ops=['E', 'C2'], log=lambda *s: print('   ', *s, file=sys.stderr, flush=True),
                             precision=prec)
out.update(dim=g.dim, parts=g.p, group_order=g.group_order, mode=g.expand+'/'+g.fold, setup_seconds=time.perf_counter()-t0, table_gib=g.stored_bytes/2**30,
           layouts={str(q): l.nexp for q, l in g._lays.items()}, layout_product=g.time_matvec(3))
out['seconds_per_state'] = out['layout_product']/max(g.dim, 1)
if device == 'gpu':
    import cupy as cp
    out['pool_gib'] = cp.get_default_memory_pool().total_bytes()/2**30
if 'check' in sys.argv:
    E, it, t = g.ground_energy(tol=1e-11); out.update(E=E, steps=it, lanczos_seconds=t)
    if device == 'gpu':
        out['pool_gib_after_lanczos'] = cp.get_default_memory_pool().total_bytes()/2**30
    if prec == 'fp32':
        t0 = time.perf_counter(); psi, Er, res = hs.ground_state_vector(g, host='host' in sys.argv); del psi
        out.update(E_double_sum=Er, residual=res, replay_seconds=time.perf_counter()-t0)
        if device == 'gpu':
            out['pool_gib_after_replay'] = cp.get_default_memory_pool().total_bytes()/2**30
del g
if 'sub' in sys.argv:
    if device == 'gpu':
        cp.get_default_memory_pool().free_all_blocks()
    t0 = time.perf_counter(); e = edc_sub.SubEngine(m, N//2, cl, (0.0, 0.0), ir, flip, device=device, point_ops=['E', 'C2'], stored=0)
    out.update(sub_dim=e.dim, sub_setup=time.perf_counter()-t0, sub_fly_product=e.time_matvec(2))
    if 'check' in sys.argv:
        E, it, t = e.ground_energy(tol=1e-11); out.update(sub_E=E, sub_steps=it, sub_lanczos_seconds=t)
print(json.dumps(out), flush=True)
