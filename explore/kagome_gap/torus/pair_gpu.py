"""GPU version of cross_k.Pair with a byte-bounded layer cache: <A| ... |B> for two layer states.

    import pair_gpu; ck.Pair = pair_gpu.make(ck.Pair)          (or pass the class to the caller)

Why a new one.  The device pair of the certificate line (gapcert/pair_dev.py) keeps up to seven (state, layer) block sets on the
device whatever their size; at 3000 SU(2) multiplets on the 48-site torus the converted (S_z, k) layers are several GB each and
the H insertions of torus_ident.hamiltonian_pair ran out of the 80 GB.  Here the cache is a least-recently-used
list bounded in bytes (PAIR_GPU_GIB, default 24 GiB, shared by all pairs of the class): the H insertions walk the chain from left to right, so the layers they
need are reused from the cache and every layer is uploaded a few times per pass over the chain, not once per term.  Blocks are
built on the host as before (Reversed and Mapped apply their layer maps there).  The block loops and products are those of the
host class (same order of operations), every product on the GPU; environments OL, OR live on the device; close() returns a
Python scalar, so the callers (projected_energies, symmetry_classes, hamiltonian_pair) need no change.  Peak bytes in use are
tracked per pair class (PairGPU.peak) when the allocator wrapper of track() is installed.
"""
import os
from collections import OrderedDict
import cupy as cp


class _Track:
    peak = 0
    on = False


def track():
    """Install an allocator wrapper that records the pool's bytes in use after every allocation (for the tests)."""
    pool = cp.get_default_memory_pool()
    if _Track.on:
        return
    def _malloc(size):
        mem = pool.malloc(size); u = pool.used_bytes()
        if u > _Track.peak:
            _Track.peak = u
        return mem
    cp.cuda.set_allocator(_malloc); _Track.on = True


def peak_used():
    return _Track.peak


def make(Base, budget_gib=None):
    class PairGPU(Base):
        device = 'gpu'
        budget = int(float(budget_gib if budget_gib is not None else os.environ.get('PAIR_GPU_GIB', '24'))*2**30)
        uploads = 0
        uploaded_bytes = 0

        _lru = OrderedDict()                                           # shared by all pairs of this class: projected_energies and
        _bytes = 0                                                     # symmetry_classes hold several pairs of one state at once

        @classmethod
        def reset(cls):
            """Empty the shared cache; call between states (the keys are object ids)."""
            cls._lru.clear(); cls._bytes = 0; cp.get_default_memory_pool().free_all_blocks()

        def lay(self, X, r):
            cls = type(self); key = (id(X), r)
            hit = cls._lru.get(key)
            if hit is not None:
                cls._lru.move_to_end(key)
                return hit[0]
            host = X.blocks(r); nb = sum(int(v.nbytes) for v in host.values())
            evicted = False
            while cls._lru and cls._bytes + nb > cls.budget:
                _, (dev, b) = cls._lru.popitem(last=False); cls._bytes -= b; del dev; evicted = True
            if evicted:
                cp.get_default_memory_pool().free_all_blocks()
            dev = {k: cp.asarray(v) for k, v in host.items()}
            cls._lru[key] = (dev, nb); cls._bytes += nb; cls.uploads += 1; cls.uploaded_bytes += nb
            return dev

        def step(self, E, shift, r, op):
            TA = self.lay(self.A, r); TB = self.lay(self.B, r); new = {}
            ops = None if op is None else {q: (q2, cp.asarray(Bm)) for q, (q2, Bm) in op[1].items()}
            for (i, q), T in TB.items():
                Ei = E.get(i)
                if Ei is None:
                    continue
                Ei = cp.asarray(Ei)
                if ops is None:
                    q2 = q; Bm = None
                else:
                    hit = ops.get(q)
                    if hit is None:
                        continue
                    q2, Bm = hit
                Ab = TA.get((self.add(i, shift), q2))
                if Ab is None:
                    continue
                Di, nq, Dj = T.shape; X = (Ei @ T.reshape(Di, nq*Dj)).reshape(Ei.shape[0], nq, Dj)
                if Bm is not None:
                    X = cp.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)
                j = self.add(i, q); val = Ab.reshape(-1, Ab.shape[2]).T @ X.reshape(-1, Dj)
                new[j] = new[j] + val if j in new else val
            return new

        def step_right(self, E, r):
            TA = self.lay(self.A, r); TB = self.lay(self.B, r); new = {}
            for (i, q), T in TB.items():
                Ej = E.get(self.add(i, q)); Ab = TA.get((self.add(i, self.shift), q))
                if Ej is None or Ab is None:
                    continue
                Ej = cp.asarray(Ej); Di, nq, Dj = T.shape; Z = (T.reshape(Di*nq, Dj) @ Ej.T).reshape(Di, -1)
                val = Ab.reshape(Ab.shape[0], -1) @ Z.T
                new[i] = new[i] + val if i in new else val
            return new

        def close(self, E, r):
            R = self.OR[r]; tot = 0
            for j in E:
                if j in R:
                    tot = tot + cp.sum(E[j]*cp.asarray(R[j]))
            if not isinstance(tot, cp.ndarray):
                return float(tot)
            return complex(tot) if cp.iscomplexobj(tot) else float(tot)


    PairGPU.__name__ = 'PairGPU'
    return PairGPU
