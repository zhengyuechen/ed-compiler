#!/usr/bin/env python3
"""Compare canonicalizers without solving: python test_glayout_canon.py [gpu] [full]."""
import sys, time
import numpy as np
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout

DEVICE = 'gpu' if 'gpu' in sys.argv else 'cpu'
FULL = 'full' in sys.argv


def host(x):
    return x.get() if hasattr(x, 'get') else x


def equal(a, b, path):
    if isinstance(a, np.ndarray) or hasattr(a, '__cuda_array_interface__'):
        np.testing.assert_array_equal(host(a), host(b), err_msg=path)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a: equal(a[k], b[k], path + '.' + str(k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)): equal(x, y, path + '.' + str(i))
    else:
        assert a == b, (path, a, b)


def model(cl, shells, delta):
    m = edc.SpinHalfModel(cl.N)
    for sh, J in enumerate(shells, 1):
        if J:
            for a, b in cl.bonds(sh):
                m.exchange(a, b, J); m.zz(a, b, J*delta)
    return m


def check(kind, a, b, shells, delta, nups, real_nups):
    cl = L.LatticeCluster(kind, a, b); mod = model(cl, shells, delta)
    total = anti = 0; rng = np.random.default_rng(71)
    for nup in nups:
        for k, ir, fl, pops, _ in hs.sectors(cl, nup, cl.N-nup):
            for real_form in ((False, True) if nup in real_nups else (False,)):
                kw = dict(device=DEVICE, point_ops=pops, real_form=real_form, chunk=4096)
                x = edc_glayout.LayoutEngine(mod, nup, cl, k, ir, fl, canon='loop', **kw)
                y = edc_glayout.LayoutEngine(mod, nup, cl, k, ir, fl, canon='batched', **kw)
                for attr in ('dim', 'levels', 'real_dim', 'selfconjugate', '_CE', '_SG', '_SIDX', '_TE', '_TF', '_CJ'):
                    equal(getattr(x, attr), getattr(y, attr), attr)
                equal(x._lays.keys(), y._lays.keys(), '_lays keys')
                for q in x._lays:
                    lx, ly = x._lays[q], y._lays[q]
                    for name in vars(lx):
                        equal(getattr(lx, name), getattr(ly, name), f'{q}.{name}')
                    if lx.nexp:
                        entries = x.xp.asarray(rng.integers(lx.nexp, size=min(1000, lx.nexp), dtype=np.int64))
                        ca = x._canon(x._decode(lx, entries)); cb = y._canon(y._decode(ly, entries))
                        for i in (0, 2, 3): equal(ca[i], cb[i], f'canon {i}')
                        good = ~host(ca[3]); np.testing.assert_array_equal(host(ca[1])[good], host(cb[1])[good])
                        if q == x._home.q:
                            # Force cuts through a large stabiliser, including chunk < smax.
                            old = y.chunk; y.chunk = 3
                            short = entries[:min(16, len(entries))]
                            small = y._canon(y._decode(ly, short)); y.chunk = old
                            expected = x._canon(x._decode(lx, short))
                            for i in (0, 2, 3): equal(expected[i], small[i], f'small chunk {i}')
                            good = ~host(expected[3])
                            np.testing.assert_array_equal(host(expected[1])[good], host(small[1])[good])
                total += 1; anti += x.antiunitary
    print(f'{kind} {a},{b}: {total} blocks, {anti} antiunitary', flush=True)
    return total, anti


if __name__ == '__main__':
    t = time.perf_counter(); totals = [0, 0]
    # Full enumerates all sectors of the requested clusters; default is a bounded
    # smoke test. The full sweep can take much longer than a minute on a CPU.
    cases = [
        ('kagome', (2, 0), (-2, 4), (1., .3), 1., (12, 13, 16)),
        ('kagome', (1, 2), (-3, 2), (1., .3), 1., (12, 13, 16)),
        ('triangular', (2, 2), (-2, 4), (1., .1), 1.3, (6, 7)),
        ('square', (4, 0), (0, 4), (1., .5), 1., (8, 9, 11)),
        ('square', (4, 2), (-2, 4), (1., .4), .7, (10, 11, 13, 15)),
    ]
    for kind, a, b, shells, delta, nups in cases:
        real_nups = nups
        if FULL:
            N = L.LatticeCluster(kind, a, b).N
            nups = range((N+1)//2, N+1)
        elif not FULL:
            nups = (nups[-1],)
            real_nups = nups
        count = check(kind, a, b, shells, delta, nups, real_nups)
        totals = [x+y for x, y in zip(totals, count)]
    print(f'canon: ok, {totals[0]} blocks, {totals[1]} antiunitary, {time.perf_counter()-t:.1f} s ({DEVICE})')
