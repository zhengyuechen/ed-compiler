#!/usr/bin/env python3
"""Host-only cache identity, lifetime and scan benchmark; no compiler or GPU required."""
import gc, itertools, sys, weakref
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc.lattice.clusters as lattices
import edc.hubbard.sym as hs
import edc.ed.sub as sub

CASES = [('36b', 'kagome', (3, 0), (-2, 4)), ('36d', 'kagome', (2, 2), (-2, 4)),
         ('24c', 'kagome', (2, 0), (-2, 4)), ('12t', 'kagome', (-1, 2), (-2, 0)),
         ('30t', 'kagome', (5, 0), (-1, 2)), ('triangular', 'triangular', (2, 2), (-2, 4)),
         ('square', 'square', (4, 0), (0, 3))]
sub.SubEngine._setup_gpu = lambda self, *args: setattr(self, 'dim', 0)
sub.SubEngine._setup_cpu = lambda self, *args: setattr(self, 'dim', 0)


def cluster(case):
    return lattices.LatticeCluster(*case[1:])


def prepare(case):
    cl = cluster(case); model = cl.heisenberg(1.0)
    sectors = []
    a = hs.sectors(cl, cl.N//2, cl.N-cl.N//2)
    b = hs.sectors(cl, cl.N//2+1, cl.N-cl.N//2-1)
    for x, y in itertools.zip_longest(a, b):
        if x is not None: sectors.append((cl.N//2, x))
        if y is not None: sectors.append((cl.N//2+1, y))
    return cl, model, sectors


def build(cl, model, item):
    n, (k, ir, fl, pops, _) = item
    return sub.SubEngine(model, n, cl, k, ir, fl, device='gpu', point_ops=pops, stored='partial', reserve_vectors=4)


def signature(e):
    attrs = ('src', 'top', 'w', 'nK', 'ncos', 'group_order', 'nq', 'index_bits', 'real', '_perms', '_order')
    return (tuple(getattr(e, a) for a in attrs), e._chars_all.dtype.str, e._chars_all.shape, e._chars_all.tobytes(),
            {k: (v.dtype.str, v.shape, v.tobytes()) for k, v in e.host.items()})


def symmetry(cl):
    # Compare the original implementation path and cached path on every momentum, irrep and subgroup used in sectors.
    lattices.CACHE = False
    ops = cl.point_ops(); permutations = {o: cl.point_perm(o) for o in ops}
    cases = []
    for k in cl.momenta():
        lg = cl.little_group(k)
        for allowed in (None, cl.rotations()):
            table = cl.irrep_table(k, allowed)
            cases.append((k, allowed, lg, table, {ir: cl.group(k, ir, allowed=allowed) for ir in table}))
    lattices.CACHE = True
    assert cl.point_ops() == ops
    x = cl.point_ops(); x.clear(); assert cl.point_ops() == ops
    for o, p in permutations.items():
        assert cl.point_perm(o) == p
        x = cl.point_perm(o); x.clear(); assert cl.point_perm(o) == p
    for k, allowed, lg, table, groups in cases:
        assert cl.little_group(k) == lg and cl.irrep_table(k, allowed) == table
        x = cl.little_group(k); x.clear(); assert cl.little_group(k) == lg
        x = cl.irrep_table(k, allowed); next(iter(x.values())).clear(); x.clear()
        assert cl.irrep_table(k, allowed) == table
        for ir, g in groups.items():
            assert cl.group(k, ir, allowed=allowed) == g
            x = cl.group(k, ir, allowed=allowed); x[0][0].clear(); x[1].clear(); x[2].clear()
            assert cl.group(k, ir, allowed=allowed) == g


def identity():
    prepared = [prepare(case) for case in CASES]
    for cl, _, _ in prepared: symmetry(cl)
    # Alternate tori and magnetisations; evaluate both modes for the same block in opposite order on alternate blocks.
    for i, rows in enumerate(itertools.zip_longest(*(p[2] for p in prepared))):
        for j in (range(len(prepared)) if i % 2 == 0 else reversed(range(len(prepared)))):
            item = rows[j]
            if item is None: continue
            cl, model, _ = prepared[j]; results = {}
            for mode in ((False, True) if (i+j) % 2 == 0 else (True, False)):
                sub.CACHE = lattices.CACHE = mode
                e = build(cl, model, item); results[mode] = signature(e)
                if mode:
                    for name in ('MINT', 'KARG', 'SPTR', 'SIDX', 'PTK', 'QIDX', 'QMIN', 'LOWS', 'OFF', 'JB', 'JAP'):
                        a = e.host[name]
                        assert not a.flags.writeable, name
                        if a.size:
                            try: a.flat[0] = a.flat[0]
                            except ValueError: pass
                            else: raise AssertionError(f'{name} accepted a write')
            assert results[False] == results[True], (CASES[j][0], item)
    # A translation-only wrapper has its own identity and may share tables only when the permutations match.
    class TranslationsOnly:
        def __init__(self, base): self.base = base
        def __getattr__(self, name): return getattr(self.base, name)
        def group(self, k, irrep, allowed=None): return self.base.group(k, irrep, allowed=['E'])
    cl, model, _ = prepared[0]; wrapper = TranslationsOnly(cl); signatures = []
    for mode in (False, True):
        sub.CACHE = lattices.CACHE = mode
        e = sub.SubEngine(model, cl.N//2, wrapper, (0., 0.), 'X0', 1, device='gpu',
                          point_ops=['E'], stored='partial', reserve_vectors=4)
        signatures.append(signature(e))
    assert signatures[0] == signatures[1]
    print('Interleaved block, symmetry and translation-wrapper identity: PASS', flush=True)


def scan(case, mode):
    sub.clear_caches(); sub.CACHE = lattices.CACHE = mode
    if mode:
        sub._group_cache.peak = sub._lin_cache.peak = 0
    cl, model, sectors = prepare(case)
    total = 0.
    for item in sectors:
        total += build(cl, model, item).tables_seconds
    return total, len(sectors), (sub.cache_info()['group']['peak_bytes'], sub.cache_info()['lin']['peak_bytes'])


def main():
    identity()
    # Exercise both count and byte eviction, and the over-budget no-store path.
    sub.CACHE = True
    test = sub._LRU(2, 16)
    for key in range(3): test.get(key, lambda: (np.zeros(2, np.uint64),))
    assert test.evictions == 2 and test.bytes == 16 and len(test.data) == 1
    test.get(3, lambda: (np.zeros(3, np.uint64),))
    assert len(test.data) == 1 and test.bytes == 16 and test.clear() == 16
    print('LRU eviction and oversized-entry checks: PASS', flush=True)
    for case in CASES:
        times = {False: [], True: []}; peaks = []
        for i in range(3):
            for mode in ((False, True) if i % 2 == 0 else (True, False)):
                t, n, peak = scan(case, mode); times[mode].append(t)
                if mode: peaks.append(peak)
        print(f'{case[0]:10s} blocks={n:3d} uncached={min(times[False]):.4f}s cached={min(times[True]):.4f}s '
              f'group_peak={max(p[0] for p in peaks)} lin_peak={max(p[1] for p in peaks)}', flush=True)
    # The memo belongs to the cluster, and the module LRUs do not hold the cluster.
    cl = cluster(CASES[0]); cl.point_ops(); assert cl._memo
    ref = weakref.ref(cl); del cl; gc.collect(); assert ref() is None
    freed = sub.clear_caches(); assert not sub.cache_info()['group']['bytes'] and not sub.cache_info()['lin']['bytes']
    print(f'Cluster memo collected: PASS; clear_caches released {freed} bytes of LRU references; {sub.cache_info()}', flush=True)


if __name__ == '__main__': main()
