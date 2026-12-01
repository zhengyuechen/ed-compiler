#!/usr/bin/env python3
"""The layout engine on a CPU node, in the sectors of the earlier same-node runs of XDiag (trivial irrep of the full
little group at k = 0, no spin flip): set-up, one product, ground state.  Also the sub engine (default storage policy).
Usage: bench_cpu.py kind A1x,A1y,A2x,A2y J1[,J2] [sub]"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_lattices as L, edc_sub, edc_glayout
kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; J = [float(v) for v in sys.argv[3].split(',')]
cl = L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3])); m = cl.heisenberg(*J); N = cl.N; nup = N//2
out = dict(kind=kind, N=N, J=J, threads=os.environ.get('OMP_NUM_THREADS'))
t0 = time.perf_counter(); g = edc_glayout.LayoutEngine(m, nup, cl, (0.0, 0.0), 'X0', 0, device='cpu')
out.update(dim=g.dim, group_order=g.group_order, parts=g.p, layout_setup=time.perf_counter()-t0, layout_product=g.time_matvec(3), table_gib=g.stored_bytes/2**30)
E, it, t = g.ground_energy(tol=1e-12); out.update(layout_E=E, layout_steps=it, layout_lanczos_seconds=t, layout_seconds_per_step=t/it); del g
if 'sub' in sys.argv:
    t0 = time.perf_counter(); e = edc_sub.SubEngine(m, nup, cl, (0.0, 0.0), 'X0', 0, device='cpu')
    out.update(sub_dim=e.dim, sub_setup=time.perf_counter()-t0, sub_stored=getattr(e, '_st', None) is not None, sub_product=e.time_matvec(2))
    E, it, t = e.ground_energy(tol=1e-12); out.update(sub_E=E, sub_steps=it, sub_lanczos_seconds=t, sub_seconds_per_step=t/it)
print(json.dumps(out), flush=True)
