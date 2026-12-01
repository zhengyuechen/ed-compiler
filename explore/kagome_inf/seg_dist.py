#!/usr/bin/env python3
"""Two-card segment timeline of the split-A merged-pair excitation product (what keeps the
speed-up at 1.3x).  One process per card, launched like region_dist.py link=edclink:

    srun --ntasks=2 --gpu-bind=none python seg_dist.py ENGINE_DIR state.pkl OUT.json [products=5] [slab=4] [schedule=interleaved] [backend=auto]

Every compute piece is timed with the device synchronised before and after it, every link call is timed as a wait, on a
common clock (perf_counter of rank 0; rank 1's offset from 30 ping-pongs, the one with the shortest round trip).  Events:
  step:<name>[l]   one owner step of the environment programs (left.affine, left.transfer, right.overlap, ...), compute
  advance          the programs' own code between steps (root: GMRES Gram-Schmidt and least squares, reductions)
  send/recv/reduce/barrier   link calls (blocked time, including the transfer)
  project, load_vector, HX[l], local[l]   the pieces of apply outside the environment programs (the rest of apply is 'other')
One warm-up and `products` measured applications on projected random vectors (seeds 0, 1, ...).  Rank r writes OUT.json
(rank 0) or OUT.json.rank1; seg_dist_analyze.py builds the per-product table and the timeline."""
import sys, os, time, json, gc


def main():
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    import region_dist as drv
    drv.paths(sys.argv[1]); kw = dict(a.split('=', 1) for a in sys.argv[4:])
    link = drv.open_edclink(kw.get('backend', 'auto'))
    import numpy as np
    import cupy as cp
    import edc_uexc_gpu as xg
    import edc_uexc_dist as dist
    import edc_dmrg_gpu2 as e2
    import edc_dmrg_gpu3g as e3g
    hb, uh, meta = drv.background(sys.argv[2]); e2._scaled(hb.geo.model); e3g._cublas()
    nprod = int(kw.get('products', 5)); slab = float(kw.get('slab', 4)); schedule = kw.get('schedule', 'interleaved')
    clock = time.perf_counter; ev = []; on = [False]; prod = [-1]
    sync = lambda: cp.cuda.Device().synchronize()

    def rec(name, t0, t1, kind, **extra):
        if on[0]:
            ev.append(dict(p=prod[0], name=name, t0=t0, t1=t1, kind=kind, **extra))

    def timed(name, f, kind='compute', synced=True):
        def g(*a, **k):
            if not on[0]:
                return f(*a, **k)
            nm = name(*a, **k) if callable(name) else name
            if synced:
                sync()
            t0 = clock()
            try:
                return f(*a, **k)
            finally:
                if synced:
                    sync()
                rec(nm, t0, clock(), kind)
        return g

    with cp.cuda.Device(link.device):
        t = clock(); ex = xg.ExcitationGPU(hb, (1, 0), own={link.rank}, link=link, schedule=schedule, slab_gb=slab); sync(); setup = clock()-t
        ex.residuals = []
        # clock offset: rank 1 time minus rank 0 time, from the ping-pong with the shortest round trip
        buf = cp.zeros(1); best = None; link.barrier()
        for _ in range(30):
            if link.rank == 0:
                t0 = clock(); link.send(buf, 1); link.recv(buf, 1); t2 = clock(); rt = t2-t0
                link.send(cp.asarray([t0, t2]), 1)
            else:
                link.recv(buf, 0); t1 = clock(); link.send(buf, 0); pair = cp.zeros(2); link.recv(pair, 0); t0, t2 = (float(v) for v in cp.asnumpy(pair))
                if best is None or t2-t0 < best[0]:
                    best = (t2-t0, t1-0.5*(t0+t2))
        offset = 0.0 if link.rank == 0 else best[1]; rtt = None if link.rank == 0 else best[0]
        # link waits (the adapter's methods; their own stream synchronisation is part of the wait)
        for nm in ('send', 'recv', 'barrier'):
            setattr(link, nm, timed(nm, getattr(link, nm), 'wait', synced=False))
        _red = link.allreduce_sum
        link.allreduce_sum = timed('reduce', _red, 'wait', synced=False)
        # the environment programs: an instrumented copy of edc_uexc_dist.run (same order of steps and moves)
        def run(lk, *programs):
            active = list(programs); values = [None]*len(active); result = [None]*len(active)
            while any(g is not None for g in active):
                batch = []
                t0 = clock()
                for i, g in enumerate(active):
                    if g is None:
                        continue
                    try:
                        batch.append((i, g.send(values[i])))
                    except StopIteration as end:
                        result[i] = end.value; active[i] = None
                rec('advance', t0, clock(), 'compute')
                for _, s in batch:
                    s.local = s.args if lk.rank == s.root else None
                    if s.root != s.owner:
                        if lk.rank == s.owner:
                            s.local = tuple(cp.empty(max(1, n), s.dtype) for n in s.ins)
                        for j in range(len(s.ins)):
                            dist._move(lk, s.root, s.owner, s.local[j] if s.local is not None else None, s.name+':in'+str(j))
                for _, s in batch:
                    if lk.rank == s.owner:
                        sync(); t0 = clock(); s.result = tuple(s.fn(*s.local)); sync(); rec(f'step:{s.name}[{s.owner}]', t0, clock(), 'compute', pairs=len(batch))
                for i, s in batch:
                    if s.root != s.owner:
                        if lk.rank == s.root:
                            s.result = tuple(cp.empty(max(1, n), s.dtype) for n in s.outs)
                        for j in range(len(s.outs)):
                            dist._move(lk, s.owner, s.root, s.result[j] if s.result is not None else None, s.name+':out'+str(j))
                    values[i] = s.result if lk.rank == s.root else None
            return result
        dist.run = run
        ex.project = timed('project', ex.project)
        st = ex.steps; st.load_vector = timed('load_vector', st.load_vector); st.local = timed(lambda l, *a, **k: f'local[{l}]', st.local)
        for l in ex.own:
            ex.HX[l].apply = timed(f'HX[{l}]', ex.HX[l].apply)
        _envs = dist.excitation_envs
        dist.excitation_envs = lambda *a, **k: (lambda t0: (lambda r: (rec('envs', t0, clock(), 'span'), r)[1])(_envs(*a, **k)))(clock())
        apply = ex.apply; rows = []
        for k in range(nprod+1):
            x = dist.random_slice(cp, ex.global_n, ex.vstart, ex.vstop, True, k); x = ex.project(x); link.barrier(); sync()
            prod[0] = k; on[0] = True; t0 = clock(); y = apply(x, 0.0); sync(); t1 = clock(); on[0] = False
            ev.append(dict(p=k, name='apply', t0=t0, t1=t1, kind='span')); rows.append(t1-t0); del x, y; gc.collect()
            print(f'rank {link.rank} product {k}: {t1-t0:.3f} s', flush=True)
        for e in ev:
            e['t0'] -= offset; e['t1'] -= offset
        out = dict(rank=link.rank, device=link.device, backend=getattr(link.ep, 'backend', None), link_info=getattr(link.ep, 'info', None),
                   clock_offset=offset, ping_round_trip=rtt, setup_seconds=setup, products=nprod, schedule=schedule, slab_gb=slab,
                   apply_seconds=rows, numbers_local=int(ex.n), numbers_global=int(ex.global_n),
                   meta={k: v for k, v in meta.items()}, events=ev)
        json.dump(out, open(sys.argv[3] + ('' if link.rank == 0 else '.rank1'), 'w'), default=str)
        print(f'rank {link.rank}: offset {offset:.6f} s (round trip {rtt}), mean product {np.mean(rows[1:]):.3f} s, events {len(ev)}', flush=True)


if __name__ == '__main__':
    main()
