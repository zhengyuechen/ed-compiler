#!/usr/bin/env python3
"""QCDMRGGPU(mom_map=...) against QCDMRG(mom_map=...) (CPU), and the device-memory numbers of QCDMRGGPU.mem_sample.

(G) from the same random MPS, 2 sweeps with White's correction (alpha = 1e-3) and 2 with alpha = 0: every sweep energy
    within 1e-12 and the same bond dimensions, the GPU engine with and without Hermitian folding (a quotient makes
    channels of different momentum, e.g. D(Delta) and D(-Delta), carry the same label, so the folding tables meet
    degenerate charges).  Quotients 'trivial' and k_x mod 2; synthetic tiny (K = 8) and medium (K = 20, M = 64) models,
    sectors with n_up != n_down (spin-flip partners in S_z = 0 sectors carry equal weights and a cut between them
    depends on rounding).
(V) mem_sample: 0 < need_hw <= dev_used_hw <= dev_total after a sweep.

    PYTHONPATH=src:tests python tests/test_qcdmrg_mommap_gpu.py          (a GPU node)
"""
import sys
import time

import numpy as np

from edc.qcdmrg.engine import QCDMRG, momentum_map
from edc.qcdmrg.gpu import QCDMRGGPU
from test_qcdmrg_gpu import synthetic, state, load

FAIL = []


def check(name, value, tol):
    ok = bool(np.isfinite(value) and value < tol)
    print(f'  {"PASS" if ok else "FAIL"} {name}: {value:.3e} (< {tol:.0e})', flush=True)
    if not ok:
        FAIL.append((name, float(value)))


def kx_mod2(mom):
    kx = np.unravel_index(np.arange(mom.n), mom.shape)[0]
    return ((2,), (kx % 2).astype(np.int64))


def case(name, model, nu, nd, M, spec, label, penalty):
    sched = [(M, 2, 1e-3), (M, 2, 0.0)]
    cpu = QCDMRG(model, nu, nd, 0, penalty=penalty, seed=4, mom_map=spec)
    cpu.init_random(M=2)
    st = state(cpu)
    cpu.run(sched, etol=0.0)
    for fold in (True, False):
        t0 = time.time()
        g = QCDMRGGPU(model, nu, nd, 0, penalty=penalty, seed=4, mom_map=spec, fold=fold)
        load(g, st)
        g.run(sched, etol=0.0)
        tag = f'{name} {label} penalty {penalty} fold {fold}'
        check(f'(G) {tag}: max |E_GPU - E_CPU| over sweeps', max(abs(a['E'] - b['E']) for a, b in zip(cpu.log, g.log)) +
              float(len(cpu.log) != len(g.log)), 1e-12)
        same = all(np.array_equal(a.codes, b.codes) and np.array_equal(a.dims, b.dims) for a, b in zip(cpu.bonds, g.bonds))
        check(f'(G) {tag}: bonds differ', 0.0 if same else 1.0, 0.5)
        ok = 0 < g.need_hw <= g.dev_used_hw <= g.dev_total
        check(f'(V) {tag}: need_hw {g.need_hw/2**20:.0f} MiB, dev_used_hw {g.dev_used_hw/2**20:.0f} MiB, '
              f'dev_total {g.dev_total/2**30:.1f} GiB in order', 0.0 if ok else 1.0, 0.5)
        print(f'    ({time.time()-t0:.1f} s)', flush=True)


def main():
    t0 = time.time()
    for name, seed, shape, K, nu, nd, M in [('synthetic 2x2x2 K=8', 13, (2, 2, 2), 8, 3, 2, 4096),
                                             ('medium 4x2x2 K=20', 21, (4, 2, 2), 20, 5, 3, 64)]:
        model = synthetic(seed, shape, K)
        for spec, label in [('trivial', 'trivial'), (kx_mod2(model.mom), 'kx mod 2')]:
            momentum_map(model.mom, spec)
            for penalty in (0.0, 0.3):
                case(name, model, nu, nd, M, spec, label, penalty)
    print(f'{len(FAIL)} failures ({time.time()-t0:.0f} s)', flush=True)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
