"""Optional, bounded specialization of the ring-layer DMRG contraction layout.

The key contains the full immutable quantum-number labels and current dimensions.
Only offsets and sparse-operator schedules are reused; state tensors, Hamiltonian
environments, and numerical results are never cached.  The generated C schedule
preserves term and element order from the baseline implementation.
"""
from collections import OrderedDict
import time
import weakref

import numpy as np


class PlanFactory:
    """LRU of immutable shape plans for one DMRG model, bounded to 64 MiB by default.

    Plans still referenced by the active MPS live until those references disappear;
    the limit bounds retained cache entries, not the solver's tensor storage.  No
    individual C schedule may exceed this limit.  Setting cache_bytes=0 is useful
    for the uncached planning ablation and does not retain any schedule.
    """
    def __init__(self, model, lib, cache_bytes=64 * 1024 * 1024, specialize=True):
        self.model = model
        self.lib = lib
        self.limit = max(0, int(cache_bytes))
        self.specialize = specialize
        self.cache = OrderedDict()
        self.bytes = self.peak_bytes = 0
        self.hits = self.misses = self.evictions = self.scheduled = self.skipped = 0
        self.build_seconds = 0.0

    def __call__(self, r, bl, br):
        # Bond labels are immutable for a solve, but including them makes the
        # factory safe for independently constructed bonds in public API use.
        key = (r, bl.m.tobytes(), bl.k.tobytes(), br.m.tobytes(), br.k.tobytes(),
               bl.dims.tobytes(), br.dims.tobytes())
        entry = self.cache.get(key)
        if entry is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return entry[0]
        self.misses += 1
        start = time.perf_counter()
        from edc.dmrg.layer import Plan
        plan = Plan(self.model, r, bl, br)
        size = sum(a.nbytes for a in vars(plan).values() if isinstance(a, np.ndarray))
        size += sum(len(k) for k in key if isinstance(k, bytes))
        if self.specialize and self.limit > size:
            nbytes = int(self.lib.prepare_contract(plan.ref, self.limit - size))
            if nbytes:
                ptr = plan.c.contract
                plan._contract_finalizer = weakref.finalize(plan, self.lib.free_contract, ptr)
                self.scheduled += 1
                size += nbytes
            else:
                self.skipped += 1
        self.build_seconds += time.perf_counter() - start
        plan._contract_bytes = size
        if size <= self.limit:
            while self.cache and self.bytes + size > self.limit:
                _, (_, old_size) = self.cache.popitem(last=False)
                self.bytes -= old_size
                self.evictions += 1
            self.cache[key] = (plan, size)
            self.bytes += size
            self.peak_bytes = max(self.peak_bytes, self.bytes)
        return plan

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                    scheduled=self.scheduled, skipped=self.skipped, entries=len(self.cache),
                    cache_bytes=self.bytes, peak_cache_bytes=self.peak_bytes,
                    limit_bytes=self.limit, build_seconds=self.build_seconds)
