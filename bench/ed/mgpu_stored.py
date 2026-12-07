#!/usr/bin/env python3
"""Stored connectivity split by rows and column blocks over several cards (edc.ed.sub.build_stored_multi, input pieces passed
round the cards) against one card and against the multi-card product on the fly: product time, memory per card, Lanczos
energy.

    python bench/ed/mgpu_stored.py CASE [CARDS ...]      CASE: kagome36d | square40 | triangular36
Prints one JSON line per (case, cards, mode)."""
import sys, time, json
import numpy as np
import cupy as cp
import edc.lattice.square as el, edc.lattice.clusters as L, edc.ed.sub as es

CASES = {
    'kagome36d':   lambda: (L.LatticeCluster('kagome', (2, 2), (-2, 4)), 'h', 18, (0.0, 0.0), 'X0', 1),
    'square40':    lambda: (el.tilted(6, 2), 'j', 20, (0.0, 0.0), 'A1', 1),
    'triangular36': lambda: (L.LatticeCluster('triangular', (6, 0), (0, 6)), 'h', 18, (0.0, 0.0), None, 1),
}


def model_of(cl, m):
    return cl.heisenberg(1.0) if m == 'h' else cl.j1j2(1.0, 0.5)


def card_times(e, devs):
    """Time of each card's own rows alone on the fly (the pieces in place)."""
    dt = cp.float64 if e.real else cp.complex128
    xs, ys = [], []
    for di, a in enumerate(devs):
        with cp.cuda.Device(a):
            xs.append(cp.ones(e.rows[di][1], dt)); ys.append(cp.empty(e.rows[di][1], dt))
    e.mv_multi(xs, ys)
    out = []
    P = len(devs); xp4 = list(xs)+[xs[-1]]*(4-P)
    for di, a in enumerate(devs):
        r0, nl = e.rows[di]
        with cp.cuda.Device(a):
            best = np.inf
            for _ in range(3):
                cp.cuda.Device(a).synchronize(); t = time.perf_counter()
                e.kerns[di](((max(nl, 1)+e.block-1)//e.block,), (e.block,),
                            (xp4[0], xp4[1], xp4[2], xp4[3], ys[di], np.int64(r0), np.int64(nl), np.int32(0)))
                cp.cuda.Device(a).synchronize(); best = min(best, time.perf_counter()-t)
            out.append(best)
    del xs, ys
    return out


def run(name, devs, stored, half=False):
    cl, m, nup, k, ir, fl = CASES[name]()
    model = model_of(cl, m)
    if ir is None:
        ir = next(iter(cl.irrep_table(k)))
    t0 = time.perf_counter()
    e = es.SubEngine(model, nup, cl, k, ir, fl, device='gpu', devices=devs, stored=stored)
    setup = time.perf_counter()-t0
    if half:                         # partial storage test: half of the largest per-card need as the budget
        need = max(nd for nd, _ in e.stored_multi_need)
        e._stm = None
        for a in devs:
            with cp.cuda.Device(a):
                cp.get_default_memory_pool().free_all_blocks()
        if not e.build_stored_multi(budget_bytes=0.5*need):
            return
    multi = devs is not None and len(devs) > 1
    rec = dict(case=name + (' half' if half else ''), cards=len(devs) if devs else 1, stored=bool(getattr(e, '_stm', None) or getattr(e, '_st', None)),
               dim=int(e.dim), setup_seconds=setup, stored_bytes=getattr(e, 'stored_bytes', None),
               stored_nnz=getattr(e, 'stored_nnz', None), stored_bytes_per_card=getattr(e, 'stored_bytes_per_card', None),
               need_budget_per_card=getattr(e, 'stored_multi_need', None))
    rec['product_seconds'] = e.time_matvec(3)
    if multi:
        rec['memory_per_card'] = getattr(e, 'multi_memory', None)
        rec['stored_rows'] = getattr(e, 'stored_rows', None)
        used = []
        for a in devs:
            with cp.cuda.Device(a):
                f, tot = cp.cuda.runtime.memGetInfo(); used.append(tot-f)
        rec['device_used_bytes'] = used
    if multi and not getattr(e, '_stm', None):
        rec['card_seconds'] = card_times(e, devs)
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
            if name != 'square40':
                run(name, devs, None, half=True)     # partly stored: half of the entries fit
