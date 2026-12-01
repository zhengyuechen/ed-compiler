#!/usr/bin/env python3
"""v3g with the record of v3r (kagome gap stage 4, 2026-11-24): the layer products as grouped cuBLAS calls
(edc_dmrg_gpu3g.ProductG, the GPU production default from 2026-11-24) and, for every layer solve, the number of Krylov
vectors used and the residual estimate against the tolerance (edc_dmrg_gpu3r.DMRGGPU3r).  Nothing else changes: the
solve is v3r's line by line with ProductG in place of eg.Product, the moves are v3's.

    eng = DMRGGPU3gr(model, nup, K, seed=0)       as DMRGGPU3r; eng.reslog, edc_dmrg_gpu3r.cap_table(eng)
    eng.free_pool = True (default)                the cupy memory pool gives its free blocks back before every layer solve
                                                  and every move, and after every sweep.  Without it the pool keeps the
                                                  Krylov blocks of earlier layers (each 40 x the tensor, a different size
                                                  per layer): ~78 GiB on YC8 at D = 2400 with 33 GiB in use, and the next
                                                  block cannot be allocated (also at 128 spins, and at D = 3200,
                                                  where one block is 33 GB).  Version gr2 (2026-11-24).
    eng.krylov = 40, eng.krylov_fallback          the reserve of Krylov vectors of a solve; if the device runs out of memory
                                                  the solve is repeated with the next smaller reserve (24, then 16) and
                                                  the event is kept in eng.oom.  The arithmetic of a solve that fits is
                                                  unchanged.
    eng.sweep_log                                 per sweep: D, expansion, energy, discarded weight, seconds, pool GiB

Compared with v3r with explore/kagome_gap/stage4.py (cls=r against the default): 32 spins, D = 400, identical to 7e-15
per sweep; a saved 104-spin K = 1 triplet at D = 2400, 5.1e-6 apart after one ladder and 12 closing sweeps,
no solve above tolerance in either."""
import time
import cupy as cp
import edc_dmrg_gpu as eg
import edc_dmrg_grouped as e3g
import edc_dmrg_solvelog as e3r


class DMRGGPU3gr(e3r.DMRGGPU3r):
    version = 'dmrg-grouped-log'; product_cls = e3g.ProductG; free_pool = True; krylov = 40; krylov_fallback = (24, 16)

    def _free(self):
        if self.free_pool:
            cp.get_default_memory_pool().free_all_blocks()

    def solve(self, r, tol=1e-6, maxit=None):
        first = maxit or self.krylov; caps = [first] + [k for k in self.krylov_fallback if k < first]
        for i, cap in enumerate(caps):                                      # the layer product is self.product_cls
            self._free()
            try:
                return super().solve(r, tol, cap)
            except cp.cuda.memory.OutOfMemoryError:
                if i == len(caps)-1:
                    raise
                if not hasattr(self, 'oom'):
                    self.oom = []
                self.oom.append(dict(sweep=getattr(self, 'sweep_no', 0), layer=int(r), reserve=int(cap)))

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        self._free(); return super().move_right(r, Dmax, alpha, cutoff)

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        self._free(); return super().move_left(r, Dmax, alpha, cutoff)

    def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
        if not hasattr(self, 'sweep_log'):
            self.sweep_log = []
        t0 = time.perf_counter(); self.peak = 0; E = super().sweep(Dmax, alpha, tol, noise)
        self.sweep_log.append(dict(D=int(Dmax), alpha=float(alpha), tol=float(tol), E=float(E), discarded=float(self.stats['truncation']),
                                   largest_bond=int(max(b.dims.sum() for b in self.bond)), seconds=time.perf_counter()-t0, pool_gib=self.peak/2**30,
                                   oom_retries=len(getattr(self, 'oom', []))))
        self._free()
        return E
