#!/usr/bin/env python3
"""How local are the gathers of the stored-connectivity product, and does the order of the basis matter?  (LOG section 61)
The product reads, for every stored entry, one vector component x[column].  On a GPU every such read fetches a 32-byte
piece of memory; reads that fall into a piece fetched a moment ago are served from the cache.  With stored connectivity
the order of the basis states is free, so it can be chosen to make reads local.
For three orders (as built: representatives sorted as integers; reverse Cuthill-McKee; random) this prints
  near[W]  : share of entries with |column - row| < W
  reuse[f] : share of reads whose 32-byte piece was read less than f * (number of pieces of the vector) reads ago
             (a lower bound on the hit rate of a cache holding the fraction f of the vector)
Usage: gather_locality.py Lx Ly"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, scipy.sparse as sp, edc_lattice as el, edc_sub
from scipy.sparse.csgraph import reverse_cuthill_mckee

Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); cl = el.Cluster((Lx, 0), (0, Ly)); flip = 1 if (cl.N//2) % 2 == 0 else -1
e = edc_sub.SubEngine(cl.j1j2(1.0), cl.N//2, cl, (0.0, 0.0), 'A1', flip, device='cpu', stored=True)
st = e._st; n = e.dim; RP = np.asarray(st['RP']).astype(np.int64); JJ = np.asarray(st['JJ']).astype(np.int64)
rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(RP)); PER = 4                 # 4 doubles per 32-byte piece


def measure(perm):
    """perm[old] = new position."""
    r, c = perm[rows], perm[JJ]
    o = np.argsort(r, kind='stable'); r, c = r[o], c[o]                              # the product runs over the new rows in order
    d = np.abs(c-r); out = dict(near={f'{W}': float((d < W).mean()) for W in (1 << 10, 1 << 14, 1 << 16, 1 << 18)})
    piece = c//PER; npieces = (n+PER-1)//PER
    o = np.argsort(piece, kind='stable'); pos = o.astype(np.int64); same = piece[o][1:] == piece[o][:-1]
    gap = np.full(len(c), np.iinfo(np.int64).max); gap[pos[1:][same]] = (pos[1:]-pos[:-1])[same]
    out['reuse'] = {f'{f}': float((gap < f*npieces).mean()) for f in (0.01, 0.05, 0.2)}
    return out


res = dict(torus=f'{Lx}x{Ly}', dim=int(n), entries=int(len(JJ)), as_built=measure(np.arange(n, dtype=np.int64)))
G = sp.csr_matrix((np.ones(len(JJ), np.int8), JJ, RP), shape=(n, n)); G = (G+G.T).tocsr()
order = reverse_cuthill_mckee(G, symmetric_mode=True).astype(np.int64); perm = np.empty(n, np.int64); perm[order] = np.arange(n)
res['cuthill_mckee'] = measure(perm)
res['random'] = measure(np.random.default_rng(1).permutation(n).astype(np.int64))
print(json.dumps(res))
