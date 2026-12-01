#!/usr/bin/env python3
"""The layout engine (edc_glayout.LayoutEngine) on the sectors of probe_run.py: lowest level, time and memory per
product, and the two-spin part of the vector-chirality probe.

    probe_layout_check.py --cluster 2,2,-2,4 --nup 18 --momentum M [--device gpu] [--sub] [--steps 0]

Sector as in probe_run.py (S_z fixed, the translations with trivial phase at the momentum, no spin flip).  --sub also
builds edc_sub.SubEngine and compares the lowest level and |H_c psi0| (H_c: the bond model of the chirality probe of
kind <momentum>:B2 or :A2); without it only the layout engine runs.  --steps n: time n Lanczos steps instead of the
ground-state run.  The site-spin probes need a field, which the layout engine does not have."""
import sys, os, math, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import edc, edc_lattices as L, edc_sub, edc_glayout, edc_hubbard_sym as hs
import corr_tools as ct, probe_run as pr

ap = argparse.ArgumentParser()
ap.add_argument('--cluster', default='2,2,-2,4'); ap.add_argument('--nup', type=int, required=True); ap.add_argument('--momentum', default='G')
ap.add_argument('--device', default='cpu'); ap.add_argument('--sub', action='store_true'); ap.add_argument('--steps', type=int, default=0)
ap.add_argument('--kind', default=''); ap.add_argument('--reserve', type=float, default=4)
a = ap.parse_args()
A = [int(x) for x in a.cluster.split(',')]
cl = L.LatticeCluster('kagome', (A[0], A[1]), (A[2], A[3])); N = cl.N
geo = ct.geometry(cl); G = ct.space_group(cl); q = pr.momentum(cl, a.momentum)
sub = pr.Subgroup(cl, pr.sector_perms(cl, q, G)); H = cl.heisenberg(1.0)
kind = a.kind or f"{a.momentum}:{'B2' if a.momentum == 'M' else 'A2'}"
c, _ = pr.pattern(ct.OpSpace(cl, 'x', geo, G), kind, q)
dsub = np.array([(1.0, 0.0, -1.0)[cl.where(i)[0]] for i in range(N)])
Hc = edc.SpinHalfModel(N)
for (i, j), v in pr.chirality_bonds(cl, geo, c, dsub).items():
    Hc.heisenberg(i, j, float(v))


def measure(name, make):
    t0 = time.perf_counter(); e = make(); xp = e.xp
    sync = (lambda: xp.cuda.Stream.null.synchronize()) if a.device == 'gpu' else (lambda: None)
    sync(); setup = time.perf_counter()-t0
    used = (xp.get_default_memory_pool().used_bytes()/2**30) if a.device == 'gpu' else 0.0
    tm = e.time_matvec(3)
    mode = f", mode {e.expand}/{e.fold}" if hasattr(e, 'expand') else f", stored rows {getattr(e, '_st', {}).get('rows', 0) if getattr(e, '_st', None) else 0}"
    print(f'{name}: {e.dim} states, set-up {setup:.1f} s, {tm:.4f} s per product, {used:.1f} GiB on the device before vectors{mode}', flush=True)
    if a.steps:
        t0 = time.perf_counter(); hs.lanczos(e, tol=0.0, maxit=a.steps, small=0); sync()
        print(f'   {a.steps} Lanczos steps: {time.perf_counter()-t0:.1f} s', flush=True)
        return None
    t0 = time.perf_counter()
    E, it, _ = e.ground_energy(tol=1e-12, maxit=4000, rtol=1e-9)
    psi, E0, r0 = hs.ground_state_vector(e)
    _, dot = hs._vec_ops(xp, True)
    y = xp.zeros_like(psi); e.operator(Hc)(psi, y); nrm = math.sqrt(float(dot(y, y).real)); sync()
    peak = (xp.get_default_memory_pool().total_bytes()/2**30) if a.device == 'gpu' else 0.0
    print(f'   E0 = {E0:.12f} after {it} steps, residual {r0:.1e}, |H_c psi0| = {nrm:.10f}, {time.perf_counter()-t0:.1f} s, pool {peak:.1f} GiB', flush=True)
    return E0, nrm


print(f'{N} sites, N_up = {a.nup}, momentum {a.momentum}, {len(sub._perms)} translations kept, chirality kind {kind}', flush=True)
lay = measure('layout engine', lambda: edc_glayout.LayoutEngine(H, a.nup, sub, (0.0, 0.0), 'X0', 0, device=a.device, reserve_vectors=a.reserve))
if a.sub:
    ref = measure('sub engine', lambda: edc_sub.SubEngine(H, a.nup, sub, (0.0, 0.0), 'X0', 0, device=a.device, stored='partial', reserve_vectors=a.reserve))
    if lay and ref:
        print(f'   difference of E0 {abs(lay[0]-ref[0]):.1e}, of |H_c psi0| {abs(lay[1]-ref[1]):.1e}')
        assert abs(lay[0]-ref[0]) < 1e-9 and abs(lay[1]-ref[1]) < 1e-6
