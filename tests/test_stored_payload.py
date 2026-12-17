"""Persistent connectivity byte caps including offsets and LUTs. Run on cpu or gpu."""
import sys
from edc.ed.sub import SubEngine
from edc.lattice.clusters import LatticeCluster

device = sys.argv[1] if len(sys.argv) == 2 else 'cpu'
cl = LatticeCluster('kagome', (2, 2), (-2, 2))


def make():
    return SubEngine(cl.heisenberg(1., .05), 12, cl, (0., 0.), 'X0', 1, device=device, stored=False)


for fmt in (5, 6, 8):
    e = make()
    assert e.build_stored(fmt=fmt)
    def payload():
        return sum(a.nbytes for a in e._st.values() if isinstance(a, e.xp.ndarray))
    size = payload()
    assert size == e.stored_bytes
    if fmt == 5:
        assert size == 11612740
    e = make()
    assert not e.build_stored(budget_bytes=size-1, fmt=fmt)
    assert e.build_stored(budget_bytes=size, fmt=fmt)
    assert e.stored_rows == e.dim and payload() == size
    e = make()
    assert e.build_stored(budget_bytes=size//2, fmt=fmt, partial=True)
    assert 0 < e.stored_rows < e.dim and payload() == e.stored_bytes <= size//2
    print(device, fmt, size, e.stored_rows, e.stored_bytes)
