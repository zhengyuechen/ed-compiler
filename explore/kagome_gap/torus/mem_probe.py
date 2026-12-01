#!/usr/bin/env python3
"""Where the device memory of the SU(2) torus GPU product goes: a state saved by su2_far.py ladder ... save= is
loaded into the GPU engine (su2-far-gpu-v1-env), the centre is moved from layer 0 to the right end without truncation, and at
every layer the product of the layer solve (ProductFar) is built once; recorded per layer: pool bytes in use before and
after, the through-term buffers Tb (all intermediates O_L C of every item at once), Wd, Rb, the stacked environments GL, GR,
HL, HR, the size of the centre tensor; and one product timed.  No solve, no truncation: the state stays as saved.

    mem_probe.py state.pkl out.json"""
import sys, os, pickle, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, '..', '..', 'dmrg'), os.path.join(HERE, '..', '..', '..')):
    sys.path.insert(0, p)
import numpy as np
import cupy as cp
import su2_far as sf
from torus_layers import kagome_torus
import edc_dmrg as ed

GiB = 2**30


def nbytes(x):
    if x is None:
        return 0
    if isinstance(x, dict):
        return sum(nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(nbytes(v) for v in x)
    return int(getattr(x, 'nbytes', 0))


if __name__ == '__main__':
    S = pickle.load(open(sys.argv[1], 'rb')); out = sys.argv[2]; t0 = time.perf_counter()
    lat = kagome_torus(S['c'], S['L'], S['t'], ed=ed); model = sf.SU2ModelFar(lat); cls = sf.gpu_class(True)
    eng = cls(model, S['S2'], S['K'], seed=0); n = eng.n
    eng.T = S['T']; eng.D = [dict(d) for d in S['Dims']]; eng.labels = S['labels']
    for r in range(n - 1, 0, -1):
        eng._grow_right(r)
    pool = cp.get_default_memory_pool(); res = dict(state=os.path.basename(sys.argv[1]), D=S['D'], multiplets=[int(sum(d.values())) for d in eng.D], layers=[])
    print(f'{res["state"]}: bond multiplets {res["multiplets"]}; loaded and right environments grown in {time.perf_counter()-t0:.0f} s', flush=True)
    for r in range(n):
        pool.free_all_blocks(); u0 = pool.used_bytes(); t1 = time.perf_counter()
        P = eng._product_class(r, True); u1 = pool.used_bytes(); tb = time.perf_counter() - t1
        rec = dict(layer=r, centre_numbers=int(P.n), used_before_GiB=u0/GiB, product_GiB=(u1 - u0)/GiB, build_s=tb,
                   Tb_GiB=nbytes(getattr(P, 'Tb', None))/GiB, Wd_GiB=nbytes(getattr(P, 'Wd', None))/GiB, Rb_GiB=nbytes(getattr(P, 'Rb', None))/GiB,
                   Ols_GiB=nbytes(getattr(P, 'Ols', None))/GiB, GL_GiB=nbytes(getattr(P, 'GL', None))/GiB, GR_GiB=nbytes(getattr(P, 'GR', None))/GiB,
                   HL_GiB=nbytes(getattr(P, 'HL', None))/GiB, HR_GiB=nbytes(getattr(P, 'HR', None))/GiB,
                   plan_GiB=nbytes([getattr(getattr(P, 'plan', None), 'dW', None)])/GiB)
        x = cp.random.standard_normal(P.n); cp.cuda.Device().synchronize(); t2 = time.perf_counter(); y = P.apply(x); cp.cuda.Device().synchronize()
        rec['apply_s'] = time.perf_counter() - t2; rec['peak_after_apply_GiB'] = pool.total_bytes()/GiB; rec['krylov_40_GiB'] = 40*P.n*8/GiB
        res['layers'].append(rec); del P, x, y
        print('  ' + ', '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
        json.dump(res, open(out, 'w'), indent=1)
        if r < n - 1:
            pool.free_all_blocks(); t3 = time.perf_counter(); eng.move_right(r, 10**9, 0.0); cp.cuda.Device().synchronize()
            rec['move_peak_GiB'] = pool.total_bytes()/GiB; rec['move_s'] = time.perf_counter() - t3
            print(f'    move {r} -> {r+1}: pool after the move (peak held by the pool) {rec["move_peak_GiB"]:.3f} GiB, {rec["move_s"]:.1f} s', flush=True)
            json.dump(res, open(out, 'w'), indent=1)
    print(f'done, {time.perf_counter()-t0:.0f} s', flush=True)
