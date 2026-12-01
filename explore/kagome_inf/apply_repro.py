#!/usr/bin/env python3
"""Is the merged-pair excitation product reproducible, and equal between one card and split A?  (diagnosis of a test run:
at D = 800 the two-process joint replay did not rebuild the run's basis, level 1 true residual 2.4e-2.)

    apply_repro.py ENGINE_DIR state.pkl OUT.npz [link=solo|edclink] [stream=null|nonblocking] [slab=4] [vectors=3]

Builds the excitation as region_dist.py does, applies each of `vectors` start vectors (the sliced single-card random
vectors, seeds 0, 1, ...) twice, and saves this rank's outputs.  Prints whether the two applications agree bit for bit.
stream=nonblocking reproduces region_dist's rank context (a non-blocking stream); stream=null runs on the legacy default
stream as the single-card production code does.  Compare runs afterwards with compare mode:

    apply_repro.py compare solo.npz two_rank0.npz two_rank1.npz
"""
import sys, os, json, time


def run():
    import region_dist as drv
    drv.paths(sys.argv[1]); kw = dict(a.split('=', 1) for a in sys.argv[4:]); kind = kw.get('link', 'solo')
    if kind == 'edclink':
        drv.open_edclink(kw.get('backend', 'auto'))
    import numpy as np
    import cupy as cp
    import edc_uexc_gpu as xg
    import edc_uexc_dist as dist
    import edc_dmrg_gpu2 as e2
    import edc_dmrg_gpu3g as e3g
    hb, uh, meta = drv.background(sys.argv[2]); e2._scaled(hb.geo.model); e3g._cublas()
    link = drv.links(kind)[0]; dev = getattr(link, 'device', 0); slab = float(kw.get('slab', 4)); nv = int(kw.get('vectors', 3))
    stream = cp.cuda.Stream(non_blocking=True) if kw.get('stream', 'null') == 'nonblocking' else cp.cuda.Stream.null
    with cp.cuda.Device(dev), stream:
        own = {link.rank} if link.size == 2 else {0, 1}
        ex = xg.ExcitationGPU(hb, (1, 0), own=own, link=link, schedule=kw.get('schedule', 'interleaved'), slab_gb=slab); ex.residuals = []
        out = dict(rank=np.array(link.rank), vstart=np.array(ex.vstart), vstop=np.array(ex.vstop)); same = []
        for i in range(nv):
            x = dist.random_slice(cp, ex.global_n, ex.vstart, ex.vstop, True, i); x = ex.project(x)
            ys = []
            for rep in range(2):
                cp.cuda.get_current_stream().synchronize(); t = time.perf_counter(); y = ex.apply(x, 0.0); cp.cuda.get_current_stream().synchronize()
                ys.append(cp.asnumpy(y)); print(f'rank {link.rank} vector {i} application {rep}: {time.perf_counter()-t:.3f} s', flush=True); del y
            same.append(ys[0].tobytes() == ys[1].tobytes()); out[f'x{i}'] = cp.asnumpy(x); out[f'y{i}'] = ys[0]; out[f'y{i}b'] = ys[1]
            print(f'rank {link.rank} vector {i}: two applications bitwise equal {same[-1]}; relative difference {np.linalg.norm(ys[0]-ys[1])/np.linalg.norm(ys[0]):.3e}', flush=True)
        np.savez(sys.argv[3] + ('' if link.size == 1 or link.rank == 0 else f'.rank{link.rank}.npz'), **out)
    print(json.dumps(dict(rank=link.rank, link=kind, stream=kw.get('stream', 'null'), reproducible=same, meta={k: v for k, v in meta.items() if k != 'state'})), flush=True)


def compare():
    import numpy as np
    solo = np.load(sys.argv[2]); ranks = [np.load(f) for f in sys.argv[3:]]
    for i in range(sum(1 for k in solo.files if k.startswith('y') and not k.endswith('b'))):
        for r in ranks:
            a, b = int(r['vstart']), int(r['vstop']); ys = solo[f'y{i}'][a:b]; yr = r[f'y{i}']
            print(f'vector {i} rank {int(r["rank"])}: inputs equal {solo[f"x{i}"][a:b].tobytes() == r[f"x{i}"].tobytes()}; output bitwise equal to one card {ys.tobytes() == yr.tobytes()}, '
                  f'relative difference {np.linalg.norm(ys-yr)/np.linalg.norm(ys):.3e}', flush=True)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    compare() if sys.argv[1] == 'compare' else run()
