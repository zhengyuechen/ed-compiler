#!/usr/bin/env python3
"""Stored connectivity split by rows over several cards (edc_sub.build_stored_multi) against one card and against the
multi-card product on the fly: product time, all-gather time, stored bytes per card, Lanczos energy.

    python bench/mgpu_stored.py CASE [CARDS ...]      CASE: kagome36d | square40 | triangular36
Prints one JSON line per (case, cards, mode)."""
import sys, time, json
import numpy as np
import cupy as cp
import edc_lattice as el, edc_lattices as L, edc_sub as es

CASES = {
    'kagome36d':   lambda: (L.LatticeCluster('kagome', (2, 2), (-2, 4)), 'h', 18, (0.0, 0.0), 'X0', 1),
    'square40':    lambda: (el.tilted(6, 2), 'j', 20, (0.0, 0.0), 'A1', 1),
    'triangular36': lambda: (L.LatticeCluster('triangular', (6, 0), (0, 6)), 'h', 18, (0.0, 0.0), None, 1),
}


def model_of(cl, m):
    return cl.heisenberg(1.0) if m == 'h' else cl.j1j2(1.0, 0.5)


def run(name, devs, stored):
    cl, m, nup, k, ir, fl = CASES[name]()
    model = model_of(cl, m)
    if ir is None:
        ir = cl.irrep_table(k)[0]
    t0 = time.perf_counter()
    e = es.SubEngine(model, nup, cl, k, ir, fl, device='gpu', devices=devs, stored=stored)
    setup = time.perf_counter()-t0
    multi = devs is not None and len(devs) > 1
    rec = dict(case=name, cards=len(devs) if devs else 1, stored=bool(getattr(e, '_stm', None) or getattr(e, '_st', None)),
               dim=int(e.dim), setup_seconds=setup, stored_bytes=getattr(e, 'stored_bytes', None),
               stored_nnz=getattr(e, 'stored_nnz', None), stored_bytes_per_card=getattr(e, 'stored_bytes_per_card', None))
    rec['product_seconds'] = e.time_matvec(3)
    if multi and getattr(e, '_stm', None):
        dt = cp.float64 if e.real else cp.complex128
        xs = []
        for di, a in enumerate(devs):
            with cp.cuda.Device(a):
                xs.append(cp.ones(e.rows[di][1], dt))
        e._gather_full(xs); best = np.inf
        for _ in range(3):
            t = time.perf_counter(); e._gather_full(xs); best = min(best, time.perf_counter()-t)
        rec['gather_seconds'] = best; del xs
    E, it, t = e.ground_energy(tol=1e-12)[:3]
    rec.update(energy=float(np.real(E)), steps=int(it), lanczos_seconds=float(t))
    print(json.dumps(rec), flush=True)
    del e
    for a in (devs or [0]):
        with cp.cuda.Device(a):
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    name = sys.argv[1]
    cards = [int(c) for c in sys.argv[2:]] or [1, 2]
    n = cp.cuda.runtime.getDeviceCount()
    for c in cards:
        if c > n:
            continue
        devs = None if c == 1 else list(range(c))
        run(name, devs, None)                    # stored when it fits (auto)
        if c > 1:
            run(name, devs, False)               # on the fly, same cards
