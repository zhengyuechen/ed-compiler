#!/usr/bin/env python3
"""Compare every independent Emery fixture block, including spin-flip sectors."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from edc.lattice.clusters import LatticeCluster
from edc.hubbard import emery as em, sym as hs


def cases(node, path=()):
    if isinstance(node, dict) and 'sectors' in node:
        yield path, node
    elif isinstance(node, dict):
        for name, child in node.items():
            yield from cases(child, path+(name,))


def values(e, count):
    if e.dim <= 400 or count >= e.dim:
        h = np.empty((e.dim, e.dim), dtype=complex)
        for j in range(e.dim):
            x = np.zeros(e.dim, complex); x[j] = 1
            h[:, j] = e.matvec(x, np.empty_like(x))
        assert np.max(np.abs(h-h.conj().T)) < 1e-12
        return np.linalg.eigvalsh(h)[:count]
    def mv(x):
        return e.matvec(np.asarray(x, dtype=complex), np.empty(e.dim, complex))
    op = LinearOperator((e.dim, e.dim), matvec=mv, dtype=np.complex128)
    return np.sort(eigsh(op, k=count, which='SA', tol=1e-13, maxiter=3000,
                         v0=np.random.default_rng(42).normal(size=e.dim), return_eigenvectors=False))


fixture = json.loads((Path(__file__).parent/'data'/'m4b_fixtures.json').read_text())
total = flips = 0
for path, case in cases(fixture['fixtures']):
    cl = LatticeCluster('cuo2', tuple(case['T1']), tuple(case['T2']))
    twist = tuple(v*math.pi for v in case['twist_over_pi'])
    model = em.emery_model(cl, twist=twist, **case['params'])
    for block in case['sectors']:
        k = tuple(v*math.pi for v in block['k_uni_over_pi'])
        e = hs.HubbardSym(cl, nup=case['Nup'], ndn=case['Ndn'], k=k, irrep='X0', flip=block['flip'],
                          point_ops=['E'], stored=False, **model)
        assert e.dim == block['dim'], (path, k, block['flip'], e.dim, block['dim'])
        target = np.asarray(block['K_phys_over_pi'])*math.pi
        dk = (np.asarray(e.K_phys)-target+math.pi) % (2*math.pi)-math.pi
        assert np.max(np.abs(dk)) <= 1e-12, (path, k, block['flip'], dk)
        reference = np.asarray(block['evals'])
        if len(reference):
            err = np.max(np.abs(values(e, len(reference))-reference))
            assert err <= 1e-10, (path, k, block['flip'], err)
        total += 1
        flips += bool(block['flip'])
    print('T9 PASS', '/'.join(path), len(case['sectors']), flush=True)
assert total and flips, (total, flips)
print('T9 all fixture blocks pass', total, 'including flip blocks', flips, flush=True)
