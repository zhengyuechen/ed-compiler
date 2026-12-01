#!/usr/bin/env python3
"""Device memory of one production ladder step, by phase: continue a saved state of su2_far.py ladder (same
torus, sector, engine su2-far-gpu-v1-env) and run the ladder schedule of one D -- four expansion sweeps (alpha 1e-2 .. 1e-5,
tol 3e-5), then closing sweeps (alpha 0, tol 1e-6) -- with every phase measured:
    solve     the layer solve (product construction, Lanczos)
    move      move_right / move_left (host SVD with expansion, then the device growth of the environment it calls)
    env       _grow_left / _grow_right alone (inside move)
Per phase and layer: peak bytes in use (every device allocation goes through a wrapper that records the pool's used bytes
right after it), bytes held by the pool at the end (reserved: freed blocks are cached), and the formula estimate (centre
numbers n: Krylov m n 8 bytes, product buffers from their sizes).  After every solve the true residual of the centre,
|H x - <x|H|x> x| with a freshly built product, and the energy of every sweep.  The pool is emptied before every phase, so
'reserved' is that phase's own high-water mark.

    peak_probe.py state.pkl D out.json [close=2]   (FAR_TB_GIB, SU2_KRYLOV_GIB select the variants of su2_far.py)"""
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
pool = cp.get_default_memory_pool()


class Track:
    peak = 0


def _malloc(size):
    mem = pool.malloc(size); u = pool.used_bytes()
    if u > Track.peak:
        Track.peak = u
    return mem


cp.cuda.set_allocator(_malloc)


def _nb(x):
    if x is None:
        return 0
    if isinstance(x, dict):
        return sum(_nb(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_nb(v) for v in x)
    return int(getattr(x, 'nbytes', 0))


if __name__ == '__main__':
    S = pickle.load(open(sys.argv[1], 'rb')); D = int(sys.argv[2]); out = sys.argv[3]; kw = dict(a.split('=') for a in sys.argv[4:]); close = int(kw.get('close', 2))
    lat = kagome_torus(S['c'], S['L'], S['t'], ed=ed); model = sf.SU2ModelFar(lat); cls = sf.gpu_class(True); eng = cls(model, S['S2'], S['K'], seed=0); n = eng.n
    eng.T = S['T']; eng.D = [dict(d) for d in S['Dims']]; eng.labels = S['labels']
    for r in range(n - 1, 0, -1):
        eng._grow_right(r)
    res = dict(state=os.path.basename(sys.argv[1]), D_saved=S['D'], E_saved=S['E'], D=D, engine=cls.version, FAR_TB_GIB=os.environ.get('FAR_TB_GIB', '2'),
               SU2_KRYLOV_GIB=os.environ.get('SU2_KRYLOV_GIB', '8'), device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), records=[], sweeps=[])
    print(f'{res["state"]} -> D {D}; {res["device"]}; FAR_TB_GIB {res["FAR_TB_GIB"]}, SU2_KRYLOV_GIB {res["SU2_KRYLOV_GIB"]}', flush=True)
    ctx = dict(sweep=-1, alpha=None)

    def wrap(name, fn):
        def inner(r, *a, **k):
            outer = Track.peak; pool.free_all_blocks() if name != 'env' else None; u0 = pool.used_bytes(); Track.peak = u0; t0 = time.perf_counter()
            val = fn(r, *a, **k); cp.cuda.Device().synchronize()
            rec = dict(phase=name, layer=r, sweep=ctx['sweep'], alpha=ctx['alpha'], used_start_GiB=u0/GiB, peak_used_GiB=Track.peak/GiB,
                       reserved_GiB=pool.total_bytes()/GiB, seconds=time.perf_counter() - t0, bond_multiplets=[int(sum(d.values())) for d in eng.D])
            if name == 'solve':
                lay = sf.sg.Layout(eng, r) if hasattr(sf, 'sg') else None
                import su2_gpu as sg
                lay = sg.Layout(eng, r); m = min(40, lay.n); rec['centre_numbers'] = lay.n
                rec['formula_krylov_GiB'] = m*lay.n*8/GiB; rec['formula_two_vector_GiB'] = 4*lay.n*8/GiB
                Track.peak = pool.used_bytes(); P = eng._product_class(r, True)
                rec['product_buffers_GiB'] = dict(Tb=_nb(getattr(P, 'Tb', None))/GiB, Wd=_nb(getattr(P, 'Wd', None))/GiB, Rb=_nb(getattr(P, 'Rb', None))/GiB,
                                                  Ols=_nb(getattr(P, 'Ols', None))/GiB, chunks=getattr(P, 'nchunks', 1))
                x = cp.asarray(P.lay.to_M(eng, eng.T[r])); x /= cp.linalg.norm(x); y = P.apply(x); E = float(x @ y)
                rec['E_centre'] = E; rec['true_residual'] = float(cp.linalg.norm(y - E*x)); rec['lanczos_E'] = val; del P, x, y
            res['records'].append(rec); Track.peak = max(outer, Track.peak)
            return val
        return inner
    eng.solve = wrap('solve', eng.solve); mr, ml = eng.move_right, eng.move_left
    eng.move_right = wrap('move', mr); eng.move_left = wrap('move', ml)
    gl, gr = eng._grow_left, eng._grow_right; eng._grow_left = wrap('env', gl); eng._grow_right = wrap('env', gr)
    t0 = time.perf_counter(); sched = [(1e-2, 3e-5), (1e-3, 3e-5), (1e-4, 3e-5), (1e-5, 3e-5)] + [(0.0, 1e-6)]*close
    for k, (al, tol) in enumerate(sched):
        ctx['sweep'] = k; ctx['alpha'] = al; ts = time.perf_counter(); E = eng.sweep(D, al, tol, 0.0)
        R = [r_ for r_ in res['records'] if r_['sweep'] == k]
        sw = dict(sweep=k, alpha=al, E=E, seconds=time.perf_counter() - ts, discarded=eng.stats['truncation'], multiplets=max(eng.bond_multiplets()),
                  two_vector_solves=eng.stats.get('two_vector_solves', 0))
        for ph in ('solve', 'move', 'env'):
            P_ = [r_ for r_ in R if r_['phase'] == ph]
            if P_:
                b = max(P_, key=lambda r_: r_['peak_used_GiB']); sw[ph] = dict(peak_used_GiB=b['peak_used_GiB'], reserved_GiB=max(r_['reserved_GiB'] for r_ in P_), layer=b['layer'], seconds=sum(r_['seconds'] for r_ in P_))
        sw['max_true_residual'] = max((r_['true_residual'] for r_ in R if r_['phase'] == 'solve'), default=None)
        res['sweeps'].append(sw); json.dump(res, open(out, 'w'), indent=1)
        print(f'sweep {k} alpha {al:g}: E {E:.10f}, {sw["seconds"]:.0f} s, multiplets {sw["multiplets"]}, discarded {sw["discarded"]:.1e}, max true residual {sw["max_true_residual"]:.1e} | '
              + ' | '.join(f'{ph}: peak used {sw[ph]["peak_used_GiB"]:.2f} GiB (layer {sw[ph]["layer"]}), reserved {sw[ph]["reserved_GiB"]:.2f} GiB, {sw[ph]["seconds"]:.0f} s' for ph in ('solve', 'move', 'env') if ph in sw), flush=True)
    print(f'done, {time.perf_counter()-t0:.0f} s; whole-run reserved {pool.total_bytes()/GiB:.2f} GiB', flush=True)
