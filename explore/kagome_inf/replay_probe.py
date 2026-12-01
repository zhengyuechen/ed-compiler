#!/usr/bin/env python3
"""Where do the 471.5 s go that the main thread waited on the host sums of the joint replay in a test run (YC8 D = 1560
merged pair, 1.5 s per step although copy + accumulation take about 2.3 s against an 8.1 s product)?

    replay_probe.py ENGINE_DIR state.pkl OUT.json [steps=16] [slab=4] [variants=base,raw,raw_threads4 (also switch,threads4,sub23,sync)]

Builds the merged-pair excitation as region_test.py (hostbg=1), runs `steps` Lanczos steps (no stopping), then replays them
with two host sums once per variant, with per-step timestamps from edc_hubbard_sym._HostRitzSums (trace in _stats):
  base      as production (sub-blocks of 2^20, one accumulation thread, chunks of 2^23)
  switch    sys.setswitchinterval(5e-4) (the GIL changes hands ten times as often)
  threads4  four accumulation threads per chunk
  sub23     whole chunks per ufunc call (fewer GIL hand-overs)
  sync      no overlap (accumulation in the main thread after each product): the product time without a concurrent worker
  raw       chunk copies by cudaMemcpyAsync directly instead of ndarray.get(out=pinned, blocking=False) (the worker spent
            ~6.9 s per step issuing 92 copies of 64 MB while the copies themselves took 0.12 s); raw_threads4: with 4 accumulation threads
  stream    the worker copies chunks on its own stream during the product (the code of 4718986)
  stage     the main thread copies v into a pinned staging vector, 4 threads add it into the sums during the next product (every CUDA call of the worker waited for the product's kernels); stage8: 8 threads
  fast      two reused events without timing, no event creation or elapsed-time query per chunk (issue 0.007 s per step,
            so the 6.8 s are elsewhere in the loop); fast_threads4: with 4 accumulation threads
Per step: main-thread product time, worker start lag, time the worker waited for its copies, accumulation wall and CPU
time, the main thread's wait."""
import sys, os, time, json, pickle


class HostBackground:
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X


def main():
    V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
    import numpy as np
    import cupy as cp
    from scipy.linalg import eigh_tridiagonal
    import edc_dmrg as ed, edc_umps_gpu as ug, edc_uexc_gpu as xg, edc_ublock as ub, edc_hubbard_sym as hs, umps, big_layers
    kw = dict(a.split('=', 1) for a in sys.argv[4:]); steps = int(kw.get('steps', 16)); slab = float(kw.get('slab', 4))
    variants = kw.get('variants', 'stream,stage,stage8').split(',')
    st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']
    m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    big_layers.enable(ed, 12); mB = ed.Model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB)
    ex = xg.ExcitationGPU(HostBackground(ug.Geometry(mB, 2, r0=2), uB), (1, 0), slab_gb=slab); ex.residuals = []
    eng = xg._LanczosEngine(ex, 0.0, 1e-12, True); t = time.perf_counter()
    hs.lanczos(eng, tol=1e-300, maxit=steps, seed=42, nev=2, stable=3, small=64); t_solve = time.perf_counter()-t
    L = dict(eng._lanczos); A, B = np.array(L['A']), np.array(L['B']); m = len(A); _, U = eigh_tridiagonal(A, B[:m-1]); coef = np.ascontiguousarray(U[:, :2])
    res = dict(state=sys.argv[2], numbers=int(ex.n), steps=m, seconds_solve=t_solve, seconds_per_product_solve=t_solve/m, variants={})
    print(f'{ex.n} numbers, {m} steps in {t_solve:.1f} s ({t_solve/m:.3f} s per product)', flush=True)
    for name in variants:
        stats = dict(trace=[])
        if name == 'threads4':
            stats['acc_threads'] = 4
        if name == 'sub23':
            stats['subblock'] = 1 << 23
        if name.startswith('raw'):
            stats['raw_copy'] = True
        if name in ('raw_threads4', 'fast_threads4'):
            stats['acc_threads'] = 4
        if name.startswith('fast'):
            stats['fast_events'] = True
        stats['host_mode'] = 'stage' if name.startswith('stage') else 'stream'
        if name == 'stage8':
            stats['acc_threads'] = 8
        old = sys.getswitchinterval()
        if name == 'switch':
            sys.setswitchinterval(5e-4)
        cp.get_default_memory_pool().free_all_blocks(); t = time.perf_counter()
        sums = hs.lanczos(eng, maxit=m, seed=L['seed'], small=0, _coef=coef, v0=L.get('v0'), _host=True, _overlap=(name != 'sync'), _stats=stats)
        total = time.perf_counter()-t; sys.setswitchinterval(old); eng._lanczos = L
        tr = stats.pop('trace'); sub = [x for x in tr if 'submit' in x]; wk = [x for x in tr if 'start' in x]; wt = [x for x in tr if 'wait_start' in x]
        rows = []
        for i in range(min(len(sub), len(wk))):
            r = dict(lag=wk[i]['start']-sub[i]['submit'], worker=wk[i]['end']-wk[i]['start'], **{k: wk[i].get(k, 0.0) for k in ('wait_event', 'events', 'issue', 'elapsed')}, copy_wait=wk[i]['sync'], acc=wk[i]['acc'], acc_cpu=wk[i]['acc_cpu'])
            if i < len(wt):
                r.update(product=wt[i]['wait_start']-sub[i]['submit'], wait=wt[i]['wait_end']-wt[i]['wait_start'])
            rows.append(r)
        mean = {k: float(np.mean([r[k] for r in rows if k in r])) for k in ('lag', 'worker', 'wait_event', 'events', 'issue', 'copy_wait', 'elapsed', 'acc', 'acc_cpu', 'product', 'wait') if any(k in r for r in rows)}
        res['variants'][name] = dict(total=total, per_step=total/m, stats=stats, mean=mean, rows=rows, sum0=float(np.linalg.norm(sums[0])), sum1=float(np.linalg.norm(sums[1])))
        print(f'{name}: {total:.1f} s ({total/m:.3f} s per step); mean ' + ', '.join(f'{k} {v:.3f}' for k, v in mean.items()) + f"; waited {stats['seconds_wait']:.1f} s, main-thread copies {stats['seconds_copy']:.1f} s ({stats['seconds_copy']/m:.3f} s per step)", flush=True)
        json.dump(res, open(sys.argv[3], 'w'), indent=1, default=float); del sums
    print('done', flush=True)


if __name__ == '__main__':
    main()
