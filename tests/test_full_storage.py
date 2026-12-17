"""Compare preflight with actual single-device tables. Large cases never allocate a basis."""
import math
import sys
import numpy as np
import edc
from edc.ed.storage import full_storage
from edc.ed.sub import SubEngine
from edc.lattice.clusters import LatticeCluster


def check(device):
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


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
