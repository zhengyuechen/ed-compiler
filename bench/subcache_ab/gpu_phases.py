#!/usr/bin/env python3
"""Phase timing of the kq0.py block scan (edc_sub.SubEngine on one GPU), for one code tree.

    python gpu_phases.py CODE_DIR out.json '{"tori": [["12t", "-1,2,-2,0"], ...], "sz1": true, "solve": true,
                                             "hv_reps": 5, "max_blocks": 0, "solve_blocks": null}'

Every block is built exactly as kq0.block_scan builds it (device='gpu', point_ops, stored='partial', reserve_vectors=4) and
solved with the same tolerances (dim <= 400: tol 1e-10, maxit 2000; else tol 1e-9, maxit 4000, rtol 1e-8).  Per block:
  host      SubEngine.tables_seconds (group, top sites, tables, generated source)
  compile   wall time inside cupy.RawModule(...) (NVRTC or the CUPY_CACHE_DIR disk cache, or the in-process cache)
  device    _setup_gpu without its compile: table upload, rep_bits, ranks, representative list (synchronised)
  stored    build_stored without its compile: count and fill passes of the stored connectivity (synchronised)
  other     constructor wall minus the above
  solve     ground_energy (synchronised), its iterations, the energy
  hv        min over hv_reps synchronised products (time_matvec), measured after the solve, not part of the job time
job_seconds = sum of constructor + solve + free; it excludes the hv measurement."""
import sys, os, json, time, math
CODE = os.path.abspath(sys.argv[1]); OUT = sys.argv[2]
ARGS = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
sys.path[:0] = [CODE]
import numpy as np
import cupy as cp
import edc_lattices as L, edc_sub, edc_hubbard_sym as hs

PH = {}
_RM = cp.RawModule                   # an immutable extension type: the module attribute is replaced (edc_sub looks
                                     # it up as cp.RawModule at call time)


def rm_timed(*a, **kw):
    t = time.perf_counter()
    m = _RM(*a, **kw)
    dt = time.perf_counter()-t
    PH['compile'] = PH.get('compile', 0.0)+dt; PH['compile_n'] = PH.get('compile_n', 0)+1
    PH.setdefault('compile_each', []).append(round(dt, 4))
    return m


cp.RawModule = rm_timed


def timed(name, f):
    def g(self, *a, **kw):
        c0 = PH.get('compile', 0.0); t = time.perf_counter()
        r = f(self, *a, **kw)
        cp.cuda.Device().synchronize()
        PH[name] = PH.get(name, 0.0)+time.perf_counter()-t-(PH.get('compile', 0.0)-c0)
        return r
    return g


edc_sub.SubEngine._setup_gpu = timed('device', edc_sub.SubEngine._setup_gpu)
edc_sub.SubEngine.build_stored = timed('stored', edc_sub.SubEngine.build_stored)
SOLVE = ARGS.get('solve', True); HVR = int(ARGS.get('hv_reps', 5)); MAXB = int(ARGS.get('max_blocks', 0))
SOLVE_BLOCKS = ARGS.get('solve_blocks')          # None = every block; else list of block indices per scan
res = dict(code=CODE, args=ARGS, device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
           cupy=cp.__version__, cupy_cache=os.environ.get('CUPY_CACHE_DIR'), scans=[])
if hasattr(edc_sub, 'cache_info'):
    res['sub_cache'] = True
T0 = time.perf_counter()
for tag, cn in ARGS['tori']:
    A = [int(v) for v in cn.split(',')]
    t0 = time.perf_counter()
    cl = L.LatticeCluster('kagome', (A[0], A[1]), (A[2], A[3])); N = cl.N; H = cl.heisenberg(1.0)
    t_cluster = time.perf_counter()-t0
    for dn in ((0, 1) if ARGS.get('sz1', True) else (0,)):
        nup = N//2+dn
        t1 = time.perf_counter(); secs = hs.sectors(cl, nup, N-nup); t_sec = time.perf_counter()-t1
        blocks = []; job = t_sec+(t_cluster if dn == 0 else 0.0)
        for bi, (k, ir, fl, pops, mult) in enumerate(secs):
            if MAXB and bi >= MAXB:
                break
            PH.clear()
            t1 = time.perf_counter()
            e = edc_sub.SubEngine(H, nup, cl, k, ir, fl, device='gpu', point_ops=pops, stored='partial', reserve_vectors=4)
            cp.cuda.Device().synchronize()
            ctor = time.perf_counter()-t1
            rec = dict(block=bi, k=[k[0]/math.pi, k[1]/math.pi], irrep=ir, flip=fl, dim=int(e.dim), real=bool(e.real),
                       host=e.tables_seconds, compile=PH.get('compile', 0.0), compile_n=PH.get('compile_n', 0),
                       compile_each=PH.get('compile_each', []), device=PH.get('device', 0.0), stored=PH.get('stored', 0.0),
                       stored_rows=int(getattr(e, 'stored_rows', 0) or 0), ctor=ctor)
            rec['other'] = ctor-rec['host']-rec['compile']-rec['device']-rec['stored']
            E = its = None; solve = 0.0
            if e.dim > 0 and SOLVE and (SOLVE_BLOCKS is None or bi in SOLVE_BLOCKS):
                t2 = time.perf_counter()
                if e.dim <= 400:
                    r = e.ground_energy(tol=1e-10, maxit=2000)
                else:
                    r = e.ground_energy(tol=1e-9, maxit=4000, rtol=1e-8)
                cp.cuda.Device().synchronize()
                solve = time.perf_counter()-t2
                E = float(np.atleast_1d(r[0])[0]); its = int(r[1])
            rec.update(E=E, its=its, solve=solve)
            if e.dim > 0 and HVR:
                rec['hv'] = e.time_matvec(reps=HVR)
            t3 = time.perf_counter()
            del e; cp.get_default_memory_pool().free_all_blocks()
            free = time.perf_counter()-t3
            rec['free'] = free
            job += ctor+solve+free
            blocks.append(rec)
        tot = {f: sum(b[f] for b in blocks) for f in ('host', 'compile', 'device', 'stored', 'other', 'ctor', 'solve', 'free')}
        tot['hv'] = sum(b.get('hv', 0.0) for b in blocks); tot['compile_n'] = sum(b['compile_n'] for b in blocks)
        res['scans'].append(dict(tag=tag, cluster=cn, N=N, nup=nup, n_blocks=len(blocks), cluster_seconds=t_cluster,
                                 sectors_seconds=t_sec, job_seconds=job, totals=tot, blocks=blocks))
        print(f"[{tag} nup={nup}] {len(blocks)} blocks: job {job:.2f} s = host {tot['host']:.3f} + compile {tot['compile']:.2f} "
              f"({tot['compile_n']}) + device {tot['device']:.3f} + stored {tot['stored']:.3f} + other {tot['other']:.3f} + solve "
              f"{tot['solve']:.2f} + free {tot['free']:.3f} (+ sectors/cluster); hv sum {tot['hv']:.4f} s", flush=True)
        del secs
    del cl, H
res['seconds'] = time.perf_counter()-T0
if hasattr(edc_sub, 'cache_info'):
    res['cache_info'] = edc_sub.cache_info()
json.dump(res, open(OUT, 'w'))
print('done', round(res['seconds'], 2))
