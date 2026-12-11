#!/usr/bin/env python3
"""Compare the twisted Emery CPU and GPU products."""
import math
import numpy as np
import cupy as cp
from edc.lattice.clusters import LatticeCluster
from edc.hubbard import emery as em, sym as hs

cl = LatticeCluster('cuo2', (2, 2), (-2, 2))
model = em.emery_model(cl, tpp2=0.15, Ud=8.0, Up=3.0, Delta_pd=3.0, Vpd=0.2,
                       twist=(0.37*math.pi, 0.61*math.pi))
args = dict(nup=2, ndn=2, k=cl.momenta()[0], irrep='X0', point_ops=['E'], stored=False)
cpu = hs.HubbardSym(cl, device='cpu', **args, **model)
gpu = hs.HubbardSym(cl, device='gpu', **args, **model)
rng = np.random.default_rng(17)
x = rng.normal(size=cpu.dim)+1j*rng.normal(size=cpu.dim)
yc = cpu.matvec(x, np.empty_like(x))
xg = cp.asarray(x)
yg = cp.asnumpy(gpu.matvec(xg, cp.empty_like(xg)))
err = np.max(np.abs(yc-yg))/max(1, np.max(np.abs(yc)))
assert err <= 1e-12, err
print('T8 GPU vs CPU pass', err, flush=True)
