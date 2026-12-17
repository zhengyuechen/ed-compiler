"""Compare preflight with actual single-device tables. Large cases never allocate a basis."""
import math
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
import edc
from edc.ed.storage import full_storage
from edc.ed.sub import SubEngine
from edc.lattice.clusters import LatticeCluster


def bulk_copies(est, real):
    # Trace actual scheduling with fake streams, buffers and CUDA runtime.
    # This tests byte counts, including unequal and empty shards, on the CPU.
    for p in (2, 3, 4):
        cuts = [est.rows*i//p for i in range(p+1)]
        rows = [(a, b-a) for a, b in zip(cuts, cuts[1:])]
        parts = [dict(ns=m, cs=MagicMock(), ts=MagicMock(), bufs=[MagicMock()]*2,
                      blocks=[dict.fromkeys(('RP', 'JJ', 'MM'))]*p,
                      k=MagicMock(), DG=None, STR=None, VT=None) for _, m in rows]
        buffers = [MagicMock() for _ in rows]
        e = SimpleNamespace(devices=list(range(p)), block=256, rows=rows,
                            real=real, _stm=parts, xfull=buffers)
        for fn in (SubEngine._gather_full, SubEngine._ring_product):
            cp = MagicMock()
            with patch.dict(sys.modules, cupy=cp):
                if fn is SubEngine._ring_product:
                    fn(e, buffers, buffers, False)
                else:
                    fn(e, buffers)
            received = [0]*p
            for call in cp.cuda.runtime.memcpyPeerAsync.call_args_list:
                _, dst, _, src, nbytes, _ = call.args
                assert src != dst
                received[dst] += nbytes
            assert tuple(received) == est.peer_receives(p)


def cyclic(device):
    # Cyclic translations act freely on sites. Some configurations have a
    # period and disappear at nonzero momentum, including as destinations.
    class Translations:
        def group(self, k, irrep):
            shift = np.arange(n)
            return (shift[:, None]+shift) % n, np.exp(1j*k[0]*shift), None

    for n, up, q in [(6, 3, 1), (9, 3, 1), (12, 6, 1), (12, 6, 2),
                     (12, 6, 3), (12, 6, 6), (12, 4, 2)]:
        args = edc.ring(n), up, Translations(), (2*np.pi*q/n, 0.), 'T'
        est = full_storage(*args)
        e = SubEngine(*args, top=list(range(0, n, 3)), device=device, stored=True)
        assert (est.rows, est.entries, est.payload_bytes) == (e.dim, e.stored_nnz, e.stored_bytes)
        assert est.vector_bytes == e.dim*(8 if e.real else 16)
        if n == 6 or q == 6:
            bulk_copies(est, e.real)
        if n == 6:
            # 60 oriented exchanges out of surviving states, 12 end in
            # the two excluded alternating states. Six sources per orbit.
            assert (est.rows, est.entries) == (3, 8)
            assert est.peer_receives(2) == (32, 16)
        for devices in (1, 2, 3, 4):
            assert sum(est.peer_receives(devices)) == (devices-1)*est.vector_bytes
        print(device, 'cyclic', n, up, q, est)
    assert full_storage(args[0], 0, *args[2:]).rows == 0
    # Translation on two independent axes (Klein four) can exchange
    # two different periodic states, so the cyclic correction is unsafe.
    class Klein:
        def group(self, k, irrep):
            g = np.arange(4)
            return g[:, None] ^ g, [1, 1, -1, -1], None
    try:
        full_storage(edc.ring(4), 2, Klein(), (0., 0.), 'T')
    except ValueError as exc:
        assert 'excludes' in str(exc)
    else:
        raise AssertionError('noncyclic correction')


def check(device):
    cyclic(device)
    gamma = (0., 0.)
    cl = LatticeCluster('kagome', (2, 0), (0, 2))
    h = cl.heisenberg(1., .05)
    for nup, flip, fmt in [(6, 1, 5), (5, 0, 6), (8, 0, 8), (6, 0, 'auto'), (12, 0, 5)]:
        args = h, nup, cl, gamma, 'X0', flip
        est = full_storage(*args, fmt=fmt)
        e = SubEngine(*args, device=device, stored=False)
        assert e.dim == est.rows
        assert not e.build_stored(est.payload_bytes-1, fmt=fmt)
        assert e.build_stored(est.payload_bytes, fmt=fmt)
        assert (e.stored_format, e.stored_nnz) == (est.entry_bytes, est.entries)
        assert est.payload_bytes == sum(x.nbytes for x in e._st.values() if isinstance(x, e.xp.ndarray))
        rp = e._st['RP']
        if device == 'gpu':
            rp = rp.get()
        fixed = est.payload_bytes - 18*est.rows - est.entry_bytes*est.entries
        sizes = fixed + 18*np.arange(1, e.dim+1) + est.entry_bytes*rp[1:].astype(np.int64)
        for budget in [0, *sizes, *(sizes-1)]:
            exact = int(np.searchsorted(sizes, budget, side='right'))
            lo, hi = est.prefix_bounds(budget)
            assert lo <= (exact if 20*exact >= e.dim else 0) <= hi
        print(device, nup, flip, est)
    # Zero-xy diagonal bonds still have coupling classes. A scan can keep them active.
    h = cl.heisenberg(1., .05)
    for pair in cl.bonds(2):
        h.bonds[pair][0] = 0.
    for keep in (False, True):
        h.keep_zero = keep
        args = h, 6, cl, gamma, 'X0', 1
        est = full_storage(*args)
        e = SubEngine(*args, device=device, stored=True)
        assert e.stored_bytes == est.payload_bytes and e.stored_nnz == est.entries
    h.keep_zero = False
    for ir, flip in [('X0', -1), ('X2', 0), ('X0', 1)]:
        if flip == 1:
            h.bonds[cl.bonds(1)[0]][0] = 0
        try:
            full_storage(h, 6, cl, gamma, ir, flip)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid sector or active mask')
    for periods, j, rows, payload in [(((2, 2), (-2, 2)), .05, 43276, 11612740),
                                      (((2, 2), (-2, 4)), 0., 31527894, 6404662158),
                                      (((4, 0), (0, 4)), 0., 83979009353, None)]:
        cl = LatticeCluster('kagome', *periods)
        est = full_storage(cl.heisenberg(1., j), cl.N//2, cl, gamma, 'X0', 1)
        print(periods, est)
        assert (est.rows, est.payload_bytes) == (rows, payload)
    # A complex momentum with a free translation action on configurations.
    class Ring:
        def group(self, k, irrep):
            return [(np.arange(9)+i) % 9 for i in range(9)], np.exp(1j*k[0]*np.arange(9)), None
    args = edc.ring(9), 4, Ring(), (2*np.pi/9, 0.), 'T'
    est = full_storage(*args)
    e = SubEngine(*args, top=[0, 3, 6], device=device, stored=True)
    assert est.rows == 14 and est.payload_bytes == e.stored_bytes and est.entries == e.stored_nnz
    cl = LatticeCluster('triangular', (5, 2), (-2, 7))
    h = cl.heisenberg(1.)
    for k in [(0., 0.), (3.55e-15, 2*np.pi-7.1e-15)]:
        assert full_storage(h, 20, cl, k, 'X0').rows == 294559576
    # Check the high limb of the entry count against a closed form.
    class Identity:
        def group(self, *args):
            return [list(range(64))], [1], None
    h = edc.SpinHalfModel(64)
    for i in range(64):
        for j in range(i):
            h.heisenberg(i, j, 1.)
    est = full_storage(h, 32, Identity(), gamma, 'X0')
    assert est.rows == math.comb(64, 32) and est.entries == est.rows*32**2
    assert est.payload_bytes is None
    for keep, saved, products, live in [(0, False, 17, 5), (7, False, 17, 10),
                                        (8, True, 10, 12), (True, True, 10, 12)]:
        p = est.verified_krylov(8, keep)
        assert p.retained is saved and p.applications == products
        assert p.peak_vector_bytes == live*est.vector_bytes


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
