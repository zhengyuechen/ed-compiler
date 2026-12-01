"""Device (CuPy) version of cross_k.Pair: <A| ... |B> for two layer states, with the same block loops as the host class and every
block product on the GPU.

    import pair_dev; ck.Pair = pair_dev.make(ck.Pair)

States stay duck-typed (model, n, label, blocks(r)); their blocks are built on the host as before (Reversed, Mapped apply their layer maps
there) and moved to the device once per (state, layer) through the cache of the host class.  Environments OL, OR live on the device;
close() returns a Python scalar, so callers (projected_energies, symmetry_classes, hamiltonian_pair) need no change.
"""
import cupy as cp


def make(Base):
    class PairDev(Base):
        device = 'gpu'

        def lay(self, X, r):
            key = (id(X), r)
            if key not in self._cache:
                if len(self._cache) > 6:
                    self._cache.clear()
                self._cache[key] = {k: cp.asarray(v) for k, v in X.blocks(r).items()}
            return self._cache[key]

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

    PairDev.__name__ = 'PairDev'
    return PairDev
