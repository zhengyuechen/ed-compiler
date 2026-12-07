#!/usr/bin/env python3
"""S_z engine (edc.ed.sub.SubEngine) on CPU for the same block as the XDiag runs: kagome 36d (2,2),(-2,4), S_z = 0, Gamma,
trivial representation of the full space group, no spin flip.  Set-up, product time, ground state, peak memory; stored
connectivity table or on the fly.

    python bench/ed/sz_same_block_cpu.py stored|fly"""
import sys, time, json, resource
import edc.lattice.clusters as L, edc.ed.sub as es
mode = sys.argv[1]
cl = L.LatticeCluster('kagome', (2, 2), (-2, 4))
t0 = time.perf_counter()
e = es.SubEngine(cl.heisenberg(1.0), 18, cl, (0.0, 0.0), 'X0', 0, device='cpu', stored=(mode == 'stored'))
setup = time.perf_counter() - t0
prod = e.time_matvec(3)
r = e.ground_energy(tol=1e-12)
E, it, t = r[:3]
print(json.dumps(dict(code='edc_sub', mode=mode, dim=int(e.dim), setup_seconds=setup, product_seconds=prod, iterations=int(it),
                      lanczos_seconds=t, seconds_per_iteration=t / it, E0=float(E), stored_bytes=getattr(e, 'stored_bytes', None),
                      peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)), flush=True)
