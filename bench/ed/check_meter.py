"""K24 monitoring controls. Each invocation needs a fresh worker with one or two visible GPUs."""
import json
import os
import resource
import sys
import time

import cupy as cp
import numpy as np
from cupy.cuda.memory_hook import MemoryHook

from bench_metrics import Metrics, memory_record
from verified import CASES
from edc.ed.sub import SubEngine
from edc.hubbard.sym import ground_state_vector
from edc.lattice.clusters import LatticeCluster


def engine(two=False):
    c = CASES['K24']
    cl = LatticeCluster('kagome', *c['periods'])
    return SubEngine(cl.heisenberg(*c['J']), 12, cl, (0., 0.), 'X0', 1, device='gpu',
                     devices=[0, 1] if two else None, stored=True)


def overhead():
    e = engine()
    assert e.dim == 43276 and e.stored_rows == e.dim
    def trial(enabled):
        row = dict(time_s={}, memory=memory_record())
        cp.cuda.Device(0).synchronize()
        start = time.perf_counter()
        m = Metrics(row)
        if enabled:
            m.gpu(cp, None)
        try:
            with m.phase('solve'):
                E, count, _ = e.ground_energy(seed=42, rtol=1e-12)
            with m.phase('reconstruction'):
                x, _, _ = ground_state_vector(e, refine=0)
            with m.phase('verification'):
                y = cp.empty_like(x)
                e.matvec(x, y)
                err = float(cp.linalg.norm(y-E*x)/cp.linalg.norm(x))
            cp.cuda.Device(0).synchronize()
        finally:
            m.close()
        elapsed = time.perf_counter()-start
        assert err < 1e-8 and abs(E-CASES['K24']['reference']) < 1e-9
        if enabled:
            assert row['memory']['allocation_events'] and not row['memory'].get('sample_error')
        return dict(meter=enabled, elapsed=elapsed, energy=float(E), steps=int(count), residual=err,
                    allocations=row['memory']['allocation_events'], samples=len(row['memory']['samples']))
    trial(False)
    trial(True)
    # The outer timer includes hook installation and teardown. Keep phase barriers on both arms.
    rows = [trial(on) for i in range(12) for on in ((False, True) if i % 2 == 0 else (True, False))]
    assert len({r['steps'] for r in rows}) == 1
    raw, met = (np.array([r['elapsed'] for r in rows if r['meter'] == on]) for on in (False, True))
    return dict(scope='warm verified solve, same engine', rows=rows, base_median=float(np.median(raw)),
                metered_median=float(np.median(met)), paired_ratio=float(np.median(met/raw)),
                paired_ratio_quartiles=np.quantile(met/raw, [.25, .75]).tolist())


def two_devices():
    # Record every pool allocation in the submitting thread, plus device-wide samples at boundaries.
    assert cp.cuda.runtime.getDeviceCount() == 2
    pool = cp.get_default_memory_pool()
    cards = {}
    for i in (0, 1):
        with cp.cuda.Device(i):
            cards[i] = dict(pci=cp.cuda.Device(i).pci_bus_id, allocated=0, reserved=0, samples=[], events=0)
    def sample(label):
        for i in cards:
            with cp.cuda.Device(i):
                cp.cuda.Device(i).synchronize()
                free, total = cp.cuda.runtime.memGetInfo()
                cards[i]['samples'].append([label, total-free])
    class Water(MemoryHook):
        name = 'TwoDevicePeak'

        def malloc_postprocess(self, **event):
            c = cards[cp.cuda.runtime.getDevice()]
            c['events'] += 1
            c['allocated'] = max(c['allocated'], pool.used_bytes())
            c['reserved'] = max(c['reserved'], pool.total_bytes())
    ref = engine()
    x = np.random.default_rng(42).normal(size=ref.dim)
    x /= np.linalg.norm(x)
    y = cp.empty(ref.dim)
    ref.matvec(cp.asarray(x), y)
    target = y.get()
    del y, ref
    import gc
    gc.collect()
    pool.free_all_blocks()
    sample('before')
    with Water():
        t = time.perf_counter()
        e = engine(True)
        assert e.devices == [0, 1] and e._stm
        xs, ys = [], []
        for i, (offset, count) in enumerate(e.rows):
            with cp.cuda.Device(i):
                xs.append(cp.asarray(x[offset:offset+count]))
                ys.append(cp.empty(count))
        sample('ready')
        setup = time.perf_counter()-t
        e.mv_multi(xs, ys)
        sample('warm')
        t = time.perf_counter()
        e.mv_multi(xs, ys)
        for i in cards:
            cp.cuda.Device(i).synchronize()
        product = time.perf_counter()-t
        sample('product')
        t = time.perf_counter()
        actual = np.concatenate([a.get() for a in ys])
        error = float(np.linalg.norm(actual-target)/np.linalg.norm(target))
        verify = time.perf_counter()-t
        sample('verified')
    assert error < 1e-11 and cards[0]['pci'] != cards[1]['pci']
    assert all(0 < c['allocated'] <= c['reserved'] and c['events'] for c in cards.values())
    return dict(scope='stored distributed matvec including exchange', cards=cards, rows=e.rows,
                setup=setup, matvec=product, verification=verify, relative_error=error)


if __name__ == '__main__':
    report = {'overhead': overhead, 'two': two_devices}[sys.argv[1]]()
    report.update(job=os.environ.get('SLURM_JOB_ID'), host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  cupy=cp.__version__, case='K24')
    print(json.dumps(report, allow_nan=False))

