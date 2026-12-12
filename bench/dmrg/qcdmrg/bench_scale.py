#!/usr/bin/env python3
"""Timing and memory of edc.qcdmrg (CPU or GPU engine) on an active-space export: a fixed schedule of stages, every
sweep timed, and on the GPU the memory the sweep needed (QCDMRGGPU.need_hw), its high water as cudaMemGetInfo sees it
(dev_used_hw) and the engine's timers; the host's peak RSS on both.  One JSON line per sweep in OUT/sweeps.jsonl, a
summary in OUT/summary.json.

    python bench/dmrg/qcdmrg/bench_scale.py --npz FILE --out DIR [--engine gpu|cpu] [--mom-map none|trivial|kx]
        [--order eps_asc] [--start hf|random] [--stages f1|scale] [--scale 4000,6000,8000] [--bisect 500]

Stages (one sweep is a full round trip, 2(K-1) two-site steps; a block2 'Sweep' is half of one):
  f1     the fair-comparison ladder (design 2026-12-11, section 1.2): M = 250, 500, 1000; per M 2 sweeps with White's
         correction alpha = 1e-4, 3e-5, 1e-5 (Davidson tol 1e-5 on |r|) and then 2 sweeps at alpha = 0 (tol 1e-6), 3 at
         the last M; maxit 40.  block2's thrds is |r|^2: 1e-10 and 1e-12.
  scale  warm-up M = --warm (default 500, 1000, 2000; 1 sweep alpha = 1e-4 / 3e-5 / 1e-5, 1 at alpha = 0, tol 1e-6), then for every M of
         --scale: 1 expansion sweep (alpha = 1e-5) and --steady sweeps at alpha = 0 (tol 1e-6, maxit 30).  The time to
         quote is the last alpha = 0 sweep of a stage; a stage counts as run only if that sweep finished and the middle
         bond holds >= 0.98 M states ('saturated' in the log; a stage that cannot reach M is logged as not saturated).
A sweep that runs out of device memory (cupy OutOfMemoryError, or a CUDA / cuBLAS / cuSOLVER allocation failure) is
logged with the step it was in (QCDMRGGPU.where), the pool is freed, the MPS of the last finished stage is read back and
the ladder goes on with --bisect: M halfway between the last run and the failed M (rounded to --bisect) until the gap
is --bisect; without --bisect the ladder stops.  --max-sweep-s stops the ladder after a slower sweep.

Starts: hf = the determinant of the lowest one-body energy in the sector (in the target momentum if the bonds carry
momentum, else over all momenta; probe64.lowest_dets) plus 1e-2 of a random MPS of one state per label (with --mom-map kx: the lowest over the momenta with the same image as the target); random = a
random MPS of one state per label.  --mom-map: QCDMRG's mom_map ('trivial': (n_up, n_down) only, the lowest state over
all total momenta; 'kx': the first momentum factor only).  --managed (GPU): cupy's default pool on managed memory
(cudaMallocManaged), so the device can be oversubscribed into host memory (on a GH200 over NVLink-C2C); need_hw is then
the pool's bytes in use, which may exceed the device.  --check-energy: <H> of the final MPS from the MPO, against the
Davidson energy of the last sweep.
"""
import argparse
import gc
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe64 import lowest_dets, save, load, TIMERS                   # noqa: E402

from edc.qcdmrg.model import load_npz                                  # noqa: E402
from edc.qcdmrg.engine import QCDMRG                                   # noqa: E402

F1 = [(250, [1e-4]*2, 1e-5, 2), (500, [3e-5]*2, 1e-5, 2), (1000, [1e-5]*2, 1e-5, 3)]   # (M, alphas, tol of them, zero sweeps)
WARM = [(500, [1e-4], 1e-6, 1), (1000, [3e-5], 1e-6, 1), (2000, [1e-5], 1e-6, 1)]


def rss_gib():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == 'darwin' else r / 2**20


def is_oom(e):
    s = f'{type(e).__name__} {e}'
    return any(x in s for x in ('OutOfMemory', 'out of memory', 'ALLOC_FAILED', 'CUBLAS_STATUS_ALLOC', 'cudaErrorMemoryAllocation'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--engine', default='gpu', choices=['gpu', 'cpu'])
    ap.add_argument('--mom-map', default='none', choices=['none', 'trivial', 'kx'])
    ap.add_argument('--order', default='eps_asc')
    ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--start', default='hf', choices=['hf', 'random'])
    ap.add_argument('--stages', default='scale', choices=['f1', 'scale'])
    ap.add_argument('--scale', default='4000,6000,8000', help='bond dimensions after the warm-up (stages scale)')
    ap.add_argument('--warm', default='500,1000,2000',
                    help='warm-up bond dimensions (stages scale); alpha 1e-4, 3e-5, then 1e-5')
    ap.add_argument('--steady', type=int, default=2, help='alpha = 0 sweeps per --scale stage')
    ap.add_argument('--bisect', type=int, default=0, help='after a failure, bisect down to this gap (0: stop)')
    ap.add_argument('--max-sweep-s', type=float, default=3600.0)
    ap.add_argument('--ws-gib', type=float, default=8.0)
    ap.add_argument('--maxsub', type=int, default=24)
    ap.add_argument('--managed', action='store_true')
    ap.add_argument('--check-energy', action='store_true')
    ap.add_argument('--ckpt', default=None, help='checkpoint file of the last finished stage (default OUT/last.npz)')
    ap.add_argument('--test-oom-above', type=int, default=0,
                    help='test of the recovery: every 5th split of a sweep with M above this raises OutOfMemoryError')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gpu = a.engine == 'gpu'
    cp = None
    if gpu:
        import cupy as cp
        if a.managed:
            pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
            cp.cuda.set_allocator(pool.malloc)
            cp._default_memory_pool = pool                             # what the engine's accounting reads
        from edc.qcdmrg.gpu import QCDMRGGPU
    model, sec, z = load_npz(a.npz)
    nu, nd, q = sec['n_up'], sec['n_down'], sec['q']
    mm = None if a.mom_map == 'none' else a.mom_map
    kw = dict(order=a.order, penalty=a.penalty, seed=11, mom_map=mm)
    eng = QCDMRGGPU(model, nu, nd, q, ws_gib=a.ws_gib, maxsub=a.maxsub, **kw) if gpu else QCDMRG(model, nu, nd, q, **kw)
    cur = dict(M=0, splits=0)
    if a.test_oom_above:
        class OutOfMemoryError(MemoryError):
            pass
        orig = eng._split

        def split(*args, **kw):
            if cur['M'] > a.test_oom_above:
                cur['splits'] += 1
                if cur['splits'] % 5 == 0:
                    raise OutOfMemoryError(f'test: M {cur["M"]} > {a.test_oom_above}')
            return orig(*args, **kw)
        eng._split = split
    t0 = time.time()
    if a.start == 'hf':
        if mm is None:
            dets = lowest_dets(model, nu, nd, q, 1)
        elif mm == 'trivial':
            o = np.argsort(model.eps, kind='stable')
            dets = [(sorted(o[:nu].tolist()), sorted(o[:nd].tolist()))]
        else:                                                           # lowest over the preimage of the mapped q
            km = eng._kmap
            cand = [d for qq in np.nonzero(km == km[q])[0] for d in lowest_dets(model, nu, nd, int(qq), 1)]
            dets = [min(cand, key=lambda d: (model.eps[d[0]].sum() + model.eps[d[1]].sum(), d))]
        eng.init_determinants(dets, mix=1e-2, M=1)
    else:
        dets = None
        eng.init_random(M=1)
    ckpt = a.ckpt or os.path.join(a.out, 'last.npz')
    head = dict(npz=a.npz, sector=[nu, nd, q], K=model.K, engine=a.engine, mom_map=a.mom_map, order=a.order,
                penalty=a.penalty, start=a.start, dets=dets, stages=a.stages, DW_max=int(max(eng.mpo.DW)),
                N_sec=int(max(len(x) for x in eng.space.allowed)), ws_gib=a.ws_gib if gpu else None,
                maxsub=a.maxsub if gpu else None, managed=a.managed, test_oom_above=a.test_oom_above, host=os.uname().nodename,
                slurm_job=os.environ.get('SLURM_JOB_ID'), threads={k: os.environ.get(k) for k in (
                    'EDC_DMRG_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if gpu else None,
                device_bytes=int(cp.cuda.runtime.memGetInfo()[1]) if gpu else None, init_seconds=time.time() - t0)
    log = open(os.path.join(a.out, 'sweeps.jsonl'), 'a')
    log.write(json.dumps(dict(header=head)) + '\n'); log.flush()
    print(json.dumps(head), flush=True)
    rows, nsw = [], 0

    def sweep(M, alpha, tol, maxit, stage):
        nonlocal nsw
        tm0 = dict(eng.timers) if gpu else {}
        t1 = time.time()
        cur['M'] = M
        eng.run([(M, 1, alpha)], tol=tol, maxit=maxit)
        r = eng.log[-1]
        mid = int(eng.bonds[model.K // 2].dims.sum())
        st = r.get('steps', [])
        row = dict(i=nsw, stage=stage, M=M, alpha=alpha, tol=tol, maxit=maxit, E=r['E'], disc=r['disc'], D=r['D'],
                   D_mid=mid, saturated=mid >= 0.98 * M, n_act_mid=r['n_act'][model.K // 2],
                   n_eff2_mid=r['n_eff2'][model.K // 2], its=r['its'], res=r['res'], steps=len(st),
                   its_median=float(np.median([x[2] for x in st])) if st else None, seconds=time.time() - t1,
                   rss_gib=rss_gib(), elapsed=time.time() - t0)
        if gpu:
            tm = {k: eng.timers.get(k, 0.0) - tm0.get(k, 0.0) for k in TIMERS}
            tm['davidson_other'] = tm['solve'] - tm['theta'] - tm['layout'] - tm['matvec'] - tm['transfer']
            tm['split_host'] = tm['split'] - tm['pert']
            row.update(t=tm, need_hw_gib=eng.need_hw / 2**30, dev_used_hw_gib=eng.dev_used_hw / 2**30)
        nsw += 1
        rows.append(row)
        log.write(json.dumps(row) + '\n'); log.flush()
        print(f"sweep {row['i']} [{stage}] M {M} alpha {alpha:.0e} E {row['E']:.12f} D_mid {mid} its {row['its']} "
              f"{row['seconds']:.1f} s" + (f" need {row['need_hw_gib']:.1f} GiB" if gpu else '') +
              f" rss {row['rss_gib']:.1f} GiB", flush=True)
        return row

    def stage(M, alphas, tol_a, nzero, tol0, maxit, name):
        """Run one stage; returns (status, last row): 'ok', 'oom' or 'slow'."""
        last = None
        try:
            for al in alphas:
                last = sweep(M, al, tol_a, maxit, name)
                if last['seconds'] > a.max_sweep_s:
                    return 'slow', last
            for _ in range(nzero):
                last = sweep(M, 0.0, tol0, maxit, name)
                if last['seconds'] > a.max_sweep_s:
                    return 'slow', last
        except Exception as e:
            if not ((gpu or a.test_oom_above) and is_oom(e)):
                raise
            where = getattr(eng, 'where', None)
            fail = dict(oom=True, stage=name, M=M, where=list(where) if where else None,
                        need_hw_gib=eng.need_hw / 2**30 if gpu else None,
                        dev_used_hw_gib=eng.dev_used_hw / 2**30 if gpu else None,
                        error=f'{type(e).__name__}: {str(e)[:300]}', elapsed=time.time() - t0)
            log.write(json.dumps(fail) + '\n'); log.flush()
            print(f'OOM at M {M}: {fail}', flush=True)
            rows.append(fail)
            return 'oom', fail
        return 'ok', last

    def recover():
        gc.collect()
        eng.R = None
        if gpu:
            eng.release_pool()
        load(eng, ckpt)

    done = []                                                           # (M, last row) of finished stages
    status = 'ok'
    if a.stages == 'f1':
        for M, als, tol_a, nz in F1:
            status, last = stage(M, als, tol_a, nz, 1e-6, 40, f'f1-M{M}')
            if status != 'ok':
                break
            done.append((M, last))
    else:
        warm = [int(x) for x in a.warm.split(',')]
        for i, M in enumerate(warm):
            als, tol_a, nz = [WARM[min(i, len(WARM) - 1)][1][0]], 1e-6, 1
            status, last = stage(M, als, tol_a, nz, 1e-6, 30, f'warm-M{M}')
            if status != 'ok':
                break
            done.append((M, last))
            save(eng, ckpt)
        todo = [int(x) for x in a.scale.split(',')] if status == 'ok' else []
        ok_M, bad_M = (done[-1][0] if done else 0), None
        while todo:
            M = todo.pop(0)
            status, last = stage(M, [1e-5], 1e-6, a.steady, 1e-6, 30, f'scale-M{M}')
            if status == 'ok':
                done.append((M, last))
                ok_M = M
                save(eng, ckpt)
                if bad_M is not None and a.bisect and bad_M - ok_M > a.bisect:
                    todo = [ok_M + max(a.bisect, (bad_M - ok_M) // 2 // a.bisect * a.bisect)]
                continue
            if status == 'slow' or not a.bisect:
                break
            bad_M = M if bad_M is None else min(bad_M, M)
            recover()
            if bad_M - ok_M > a.bisect:
                todo = [ok_M + max(a.bisect, (bad_M - ok_M) // 2 // a.bisect * a.bisect)]
            else:
                todo = []
            status = 'ok'
    summary = dict(header=head, stages=[dict(M=M, seconds_last=r['seconds'], E=r['E'], saturated=r['saturated'],
                                              need_hw_gib=r.get('need_hw_gib'), t=r.get('t')) for M, r in done],
                   largest_M_run=max((M for M, r in done if r['saturated']), default=None),
                   smallest_M_failed=min((r['M'] for r in rows if r.get('oom')), default=None),
                   last_status=status, peak_rss_gib=rss_gib(), elapsed=time.time() - t0)
    if a.check_energy and done and status == 'ok':
        Eh = eng.energy()
        summary['check_energy'] = dict(H=Eh, E_davidson=done[-1][1]['E'], diff=Eh - done[-1][1]['E'])
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ('largest_M_run', 'smallest_M_failed', 'last_status', 'peak_rss_gib')}),
          flush=True)


if __name__ == '__main__':
    main()
