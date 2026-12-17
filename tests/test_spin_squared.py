"""Compare the compact S² action with a sum of pair operators on arbitrary vectors."""
import sys
import numpy as np
import edc
from edc.ed.sub import SubEngine
from edc.lattice.clusters import LatticeCluster


def check(device):
    cl = LatticeCluster('kagome', (2, 0), (0, 2))
    h = edc.SpinHalfModel(cl.N)
    for i in range(cl.N):
        for j in range(i):
            h.heisenberg(i, j, 2.)
    rng = np.random.default_rng(42)
    for nup, flip, store in [(6, 1, True), (6, -1, False), (5, 0, True), (8, 0, False)]:
        e = SubEngine(cl.heisenberg(1.), nup, cl, (0., 0.), 'X0', flip,
                      device=device, stored=False, store_states=store)
        xp = e.xp
        assert e.dim > 0
        x = xp.asarray(rng.standard_normal(e.dim))
        y, ref = xp.empty_like(x), x.copy()
        full, compact = e.operator(h), e.spin_squared_operator()
        full(x, ref)
        ref += (.75*cl.N)*x
        compact(x, y)
        assert float(xp.linalg.norm(ref-y)) < 1e-11
        compact(x, y, accumulate=True)
        assert float(xp.linalg.norm(2*ref-y)) < 2e-11
        print(device, nup, flip, e.dim, float(xp.linalg.norm(ref-.5*y)))


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
