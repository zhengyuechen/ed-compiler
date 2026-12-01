"""Optional per-solve timings for the existing single-slab Hamiltonian product."""
from collections import defaultdict

import edc_dmrg_gpu3g as grouped_engine
from edc_dmrg_gpu3gr import DMRGGPU3gr
from edc_dmrg_gpu3g1slab import ProductG1slab


STAGES = (
    ("copy", "copy_in"), ("slab", "slab_sl"), ("gemm", "gemm_l"),
    ("layout", "layout_m2u"), ("slab", "slab_sr"), ("gemm", "gemm_r"),
    ("slab", "slab_hr"), ("layout", "layout_u2m"), ("copy", "copy_out"),
)


class SplitProduct(ProductG1slab):
    """Observe the timestamps returned by the original nine timing calls."""

    def __init__(self, eng, r, prof):
        self._stage = None  # Product.__init__ also times its upload.
        super().__init__(eng, r, prof)
        self.seconds = {name: 0.0 for _, name in STAGES}
        self.sample = {
            "sweep": len(getattr(eng, "sweep_log", [])) + 1,
            "engine_sweep": eng.sweep_no,
            "r": int(r), "calls": 0, "seconds": self.seconds, "grouped": self.grouped,
            "n": int(self.n), "S": int(self.S), "nL": int(self.nL), "nR": int(self.nR),
            "NTL": int(self.NTL), "NTR": int(self.NTR),
            "SL_size": int(self.SL.size), "SR_size": int(self.SR.size),
            "hasL": bool(self.hasL), "hasR": bool(self.hasR),
            "ev_lengths": {name: int(table[2].size) if table is not None else 0
                           for name, table in (("tL", self.tL), ("tR", self.tR), ("tH", self.tH))},
        }
        eng.slab_samples.append(self.sample)

    def _t(self, key, start):
        end = super()._t(key, start)
        index = self._stage
        if index is not None:
            if index >= len(STAGES) or key != STAGES[index][0]:
                raise RuntimeError(f"Unexpected apply timing key {key!r} at position {index}")
            self.seconds[STAGES[index][1]] += end - start
            self._stage = index + 1
        return end

    def apply(self, v):
        self._stage = 0
        try:
            out = super().apply(v)
            if self._stage != len(STAGES):
                raise RuntimeError(f"Expected {len(STAGES)} timings, observed {self._stage}")
            self.sample["calls"] += 1
            return out
        finally:
            self._stage = None


class SplitEngine(DMRGGPU3gr):
    """Use the single-slab product and the same v3gr2 solve and move paths."""

    version = "gpu-v3gr2-1slabsplit"
    product_cls = SplitProduct

    def __init__(self, *args, **kwargs):
        self.slab_samples = []
        super().__init__(*args, **kwargs)


def split_rows(samples):
    """Snapshot per-Product rows and combine the two visits to each layer."""
    grouped = defaultdict(list)
    for row in samples:
        grouped[row["sweep"], row["r"]].append(dict(row, seconds=row["seconds"].copy()))
    return [
        {"sweep": sweep, "r": r, "calls": sum(row["calls"] for row in visits),
         "seconds": {name: sum(row["seconds"][name] for row in visits) for _, name in STAGES},
         "visits": visits}
        for (sweep, r), visits in sorted(grouped.items())
    ]

