#!/usr/bin/env python3
"""Numerical comparisons for far GPU growth and through products."""
import os
import numpy as np
import su2_far as far
import su2_dmrg as sd
import su2_gpu as sg
from torus_layers import kagome_torus


def compare_dicts(a, b):
    assert a.keys() == b.keys(), (a.keys() - b.keys(), b.keys() - a.keys())
    err = scale = 0.0
    for k in a:
        err = max(err, float(np.max(np.abs(a[k] - b[k]))))
        scale = max(scale, float(np.max(np.abs(a[k]))))
    return err / max(scale, 1e-300)


def closing_from(cls, model, s2, momentum, snap, env, through, batched='1'):
    """A fresh engine continued from a saved state (centre on layer 0, as su2_far.py ladder load=), closing sweeps only."""
    import copy
    os.environ['FAR_ENV'] = env; os.environ['FAR_THROUGH'] = through; os.environ['FAR_BATCHED'] = batched
    cls = far.gpu_class(True)                                       # ProductFar.batched is read when the class is made
    eng = cls(model, s2, momentum, seed=5)
    eng.T = copy.deepcopy(snap['T']); eng.D = [dict(d) for d in snap['D']]; eng.labels = copy.deepcopy(snap['labels'])
    for r in range(eng.n - 1, 0, -1):
        eng._grow_right(r)
    E = [eng.sweep(64, 0.0, 1e-9, 0.0) for _ in range(4)]
    os.environ['FAR_BATCHED'] = '1'
    return E


def check(c, length, s2, momentum):
    os.environ['FAR_THROUGH'] = 'ulayout'
    os.environ['FAR_ENV'] = 'dev'
    lat = kagome_torus(c, length, 0, ed=far.ed)
    model = far.SU2ModelFar(lat)
    cls = far.gpu_class(True)
    eng = cls(model, s2, momentum, seed=1)
    for _ in range(2):
        eng.sweep(64, 1e-2, 3e-5, 1e-2)
    rng = np.random.default_rng(2)
    worst_product = worst_slab = worst_env = worst_stacked = worst_dirty = 0.0
    for r in range(eng.n):
        C = {k: rng.standard_normal(x.shape) for k, x in eng.T[r].items()}
        out = {k: np.zeros_like(x) for k, x in C.items()}
        sd.SU2DMRG._left_part(eng, r, C, out)
        sd.SU2DMRG._right_part(eng, r, C, out)
        far.FarMixin._through_part(eng, r, C, out)
        os.environ['FAR_THROUGH'] = 'ulayout'
        P = eng._product_class(r, True)
        x = sg.cp.asarray(P.lay.to_M(eng, C)); ref = P.lay.to_M(eng, out)
        result = sg.cp.asnumpy(P.apply(x)).copy()
        scale = max(float(np.max(np.abs(ref))), 1e-300)
        worst_product = max(worst_product, float(np.max(np.abs(result-ref)))/scale)
        os.environ['FAR_THROUGH'] = 'stacked'
        T = eng._product_class(r, True)
        stacked = sg.cp.asnumpy(T.apply(x)).copy()
        worst_stacked = max(worst_stacked, float(np.max(np.abs(stacked-ref)))/scale, float(np.max(np.abs(stacked-result)))/scale)
        original = T._apply_stacked
        def dirty(out):
            T.SL.fill(1e100); T.SR.fill(-1e100)
            for Y, S, *_ in T.stacked:
                Y.fill(-1e100); S.fill(1e100)
            original(out)
        T._apply_stacked = dirty
        dirty_result = sg.cp.asnumpy(T.apply(x)).copy()
        worst_dirty = max(worst_dirty, float(np.max(np.abs(dirty_result-ref)))/scale)
        # the near-term gathers must also write every block of SL / SR (no fill between products): garbage before the whole product
        T.SL.fill(-1e100); T.SR.fill(1e100)
        dirty_result = sg.cp.asnumpy(T.apply(x)).copy()
        worst_dirty = max(worst_dirty, float(np.max(np.abs(dirty_result-ref)))/scale)
        if not sg.EMULATE:
            os.environ['FAR_THROUGH'] = 'slab'
            Q = eng._product_class(r, True)
            slab = sg.cp.asnumpy(Q.apply(x)).copy()
            worst_slab = max(worst_slab, float(np.max(np.abs(result-slab)))/scale, float(np.max(np.abs(stacked-slab)))/scale)
        if r < eng.n-1:
            eng.move_right(r, 64, 0.0)
    # Both implementations see the same tensor and source environments.
    for left, rs in ((False, range(eng.n-1, 0, -1)), (True, range(eng.n-1))):
        for r in rs:
            (far.FarMixin._grow_left if left else far.FarMixin._grow_right)(eng, r)
            dest = eng.OL[r+1] if left else eng.OR[r]
            reference = [{k: v.copy() for k, v in o.items()} for o in dest]
            eng._far_grow_dev(r, left)
            dest = eng.OL[r+1] if left else eng.OR[r]
            worst_env = max(worst_env, *(compare_dicts(a, b) for a, b in zip(reference, dest)))
    assert worst_product < 1e-12 and worst_env < 1e-12 and worst_slab < 1e-12 and worst_stacked < 1e-12 and worst_dirty < 1e-12, (worst_product, worst_env, worst_slab, worst_stacked, worst_dirty)
    # one warm-up from a random start (expansion and noise amplify rounding, so two code paths may end in different
    # metastable states from there), then both code paths continue from the same saved state with closing sweeps
    import copy
    os.environ['FAR_ENV'] = 'dev'; os.environ['FAR_THROUGH'] = 'ulayout'
    warm = cls(model, s2, momentum, seed=3)
    for _ in range(3):
        warm.sweep(64, 1e-2, 3e-5, 1e-2)
    snap = dict(T=copy.deepcopy(warm.T), D=[dict(d) for d in warm.D], labels=copy.deepcopy(warm.labels))
    En = closing_from(cls, model, s2, momentum, snap, 'dev', 'ulayout')
    Eo = closing_from(cls, model, s2, momentum, snap, 'host', 'slab', '0' if sg.EMULATE else '1')
    Es = closing_from(cls, model, s2, momentum, snap, 'dev', 'stacked')
    enew, eold = En[-1], Eo[-1]; dmax = max(abs(x - y) for x, y in zip(En, Eo)); ds = max(abs(x - y) for x, y in zip(Es, Eo))
    os.environ['FAR_ENV'] = 'dev'; os.environ['FAR_THROUGH'] = 'ulayout'
    print(f'{c}x{length} S2={s2} K={momentum}: host product {worst_product:.3g}, slab {"skipped" if sg.EMULATE else f"{worst_slab:.3g}"}, env {worst_env:.3g}, '
          f'stacked {worst_stacked:.3g}, dirty scratch {worst_dirty:.3g}, stacked closing diff {ds:.3g}, converged energy new {enew:.12f} old {eold:.12f} diff {abs(enew-eold):.3g} (worst over 4 closing sweeps {dmax:.3g})', flush=True)
    assert dmax < 1e-10 and ds < 1e-10


if __name__ == '__main__':
    if sg.EMULATE:
        print('NumPy emulation: slab cuBLAS comparison skipped', flush=True)
    os.environ['FAR_BATCHED'] = '1'
    os.environ['FAR_ENV'] = 'dev'
    os.environ['FAR_THROUGH'] = 'ulayout'
    for c, length in ((2, 2), (2, 4)):
        for s2 in (0, 2):
            for momentum in (0, 1):
                check(c, length, s2, momentum)
    print('product and environment checks ok', flush=True)
