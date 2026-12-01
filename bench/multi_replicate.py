#!/usr/bin/env python3
"""Multi-GPU SubEngine: remote reads (rows split, x split) against replicate=True (every card holds the whole x, refreshed by
bulk peer copies before each product; reads local).  Correctness on every sector of honeycomb 24, then timings.  4 GPUs."""
import time
import cupy as cp
import edc_lattice as el, edc_lattices as L, edc_sub as es
NG = cp.cuda.runtime.getDeviceCount()
SETS = [d for d in ([0, 1], [0, 1, 2, 3]) if len(d) <= NG]
print(f'{NG} visible GPUs; device sets {SETS}', flush=True)

cl = L.LatticeCluster('honeycomb', (2, 2), (-2, 4)); m = cl.heisenberg(1.0); nup = 12; worst = 0.0; n = 0
for k in cl.momenta():
    for ir in cl.irrep_table(k):
        for fl in (1, -1):
            one = es.SubEngine(m, nup, cl, k, ir, fl, device='gpu')
            if one.dim <= 400:
                continue
            E1 = one.ground_energy(tol=1e-13)[0]
            for devs in SETS:
                mul = es.SubEngine(m, nup, cl, k, ir, fl, device='gpu', devices=devs, replicate=True)
                worst = max(worst, abs(mul.ground_energy(tol=1e-13)[0]-E1)); n += 1
print(f'honeycomb 24, replicate=True: {n} (sector, device set) pairs, max |E_multi - E_one| {worst:.1e}', flush=True)
assert worst < 1e-10

for name, cl, mk, nup, k, ir, fl in (('kagome 36d', L.LatticeCluster('kagome', (2, 2), (-2, 4)), 'h', 18, (0.0, 0.0), 'X0', 1),
                                     ('triangular 36', L.LatticeCluster('triangular', (6, 0), (0, 6)), 'h', 18, (0.0, 0.0), 'X0', 1),
                                     ('square 40', el.tilted(6, 2), 'j', 20, (0.0, 0.0), 'A1', 1)):
    model = cl.heisenberg(1.0) if mk == 'h' else cl.j1j2(1.0, 0.5)
    for devs, rep, st in [(None, False, None), (None, False, 0)] + [(d, r, None) for d in SETS for r in (False, True)]:
        try:
            t0 = time.perf_counter(); e = es.SubEngine(model, nup, cl, k, ir, fl, device='gpu', devices=devs, replicate=rep, stored=st)
            setup = time.perf_counter()-t0
            mv = e.time_matvec(); E, it, t = e.ground_energy(tol=1e-12)
            tag = 'one card' + (', on the fly' if st == 0 else ', default') if devs is None else f'{len(devs)} cards, ' + ('replicated x' if rep else 'remote reads')
            print(f'{name:14s} dim {e.dim:>11,} {tag:26s}: setup {setup:6.1f} s, product {mv:.4f} s, {it} steps, Lanczos {t:7.1f} s, E {E:.12f}', flush=True)
        except Exception as ex:
            print(f'{name:14s} devices {devs} replicate {rep}: {type(ex).__name__}: {ex}', flush=True)
        del e
