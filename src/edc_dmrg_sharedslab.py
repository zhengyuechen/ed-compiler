#!/usr/bin/env python3
"""v3gr2 with ONE change (2026-11-24): the slabs S^L and S^R of a Product share one block of device memory.

A product with the effective Hamiltonian (edc_dmrg_gpu.Product.apply, edc_dmrg_gpu3g.ProductG.apply) runs in this order:
    sl_build writes S^L  ->  left matrix products read S^L (O_i += GL_i S^L_i)  ->  m2u
    sr_build writes S^R  ->  right matrix products read S^R (oU_j += S^R_j GR_j)  ->  hr_add, u2m_add
S^L is not read after the left products and S^R is written in full by sr_build before it is read (the kernel is launched
over all SR.size elements), so the two can live in the same block of max(|S^L|, |S^R|) numbers.  The moves use one slab
each from a fresh build (move_right: sr_build then S^R; move_left: sl_build then S^L; edc_dmrg_gpu3).  Kernels, matrix
products, their order and the Krylov solve are those of v3gr2; the views S^L_i, S^R_j keep their sizes and shapes, only
their addresses change.  All kernels and cuBLAS calls of a Product go to one stream in program order.

What it saves: min(|S^L|, |S^R|) per Product.  On YC8 the two slabs are 11.2 n each for the largest tensor n against 40 n
for the Krylov reserve and ~70 n at the peak of a solve: about one sixth of the peak.

    eng = DMRGGPU3g1slab(model, nup, K, seed=0)       everything else as edc_dmrg_gpu3gr.DMRGGPU3gr

Check without a GPU: bench/dmrg_gpu/check_shared_slab.py (identical sweeps, tensors and solve records against v3gr2 on the
kernel emulation; the grouped cuBLAS path needs a GPU run).

Option (2026-12-06, off by default): thick-restart Lanczos with an FP32 Krylov basis for the layer solves.

    eng = DMRGGPU3g1slab(model, nup, K, seed=0, trlan=(12, 4))      basis of at most 12 vectors, 4 Ritz vectors kept
                                                                      at a restart; trlan_fp32=False keeps it in FP64;
                                                                      trlan_max_mv caps the products (default krylov)
Products, dot products, the tridiagonal/arrow matrix and the Ritz vector are FP64; only the stored basis is FP32
(two-pass classical Gram-Schmidt against it).  Same stop rule and solve record as v3r.  Device pool peak on YC6-60 and
YC8-56 at D = 2400: 41-45 % lower; end energies 2e-6 to 1.3e-5 below the default in every run, against a seed-to-seed
spread of the default of 7e-6 on YC8 (benchmarks/results/2026-12-06_dmrg-trlan-fp32/)."""
import time
import numpy as np
import cupy as cp
import edc_dmrg_grouped as e3g
import edc_dmrg_groupedlog as e3gr


class ProductG1slab(e3g.ProductG):
    def _slabs(self, nl, nr):
        buf = cp.empty(max(nl, nr))
        return buf[:nl], buf[:nr]


class DMRGGPU3g1slab(e3gr.DMRGGPU3gr):
    version = 'dmrg-shared-slab'; product_cls = ProductG1slab

    def __init__(self, *args, trlan=None, trlan_fp32=True, trlan_max_mv=None, **kwargs):
        self.trlan = tuple(trlan) if trlan is not None else None
        self.trlan_fp32 = bool(trlan_fp32)
        self.trlan_max_mv = int(trlan_max_mv) if trlan_max_mv is not None else None
        super().__init__(*args, **kwargs)

    def solve(self, r, tol=1e-6, maxit=None):
        if self.trlan is None:
            return super().solve(r, tol=tol, maxit=maxit)
        assert not self.host
        n = int(self.M[r].size)                 # = the product's n
        max_mv = min(int(maxit or self.trlan_max_mv or self.krylov), n)
        m_max = min(int(self.trlan[0]), n)
        if n <= 64 or max_mv <= m_max:          # no restart needed: the default solve (before any random draw)
            return super().solve(r, tol=tol, maxit=max_mv)
        self._free()
        t00 = time.perf_counter()
        H = self.product_cls(self, r, self.prof)
        assert H.n == n
        v = self.M[r] / cp.linalg.norm(self.M[r])
        if self.noise > 0:
            xi = cp.random.standard_normal(n)
            v = v + (self.noise / float(cp.linalg.norm(xi))) * xi
            v /= cp.linalg.norm(v)

        k_keep = min(int(self.trlan[1]), max(1, m_max - 2))
        v_dtype = cp.float32 if self.trlan_fp32 else cp.float64

        V = cp.empty((m_max, n), dtype=v_dtype)
        tmp = cp.empty(n, dtype=cp.float64)
        acc = cp.empty(n, dtype=cp.float64)
        h_gpu = cp.empty(m_max, dtype=cp.float64)

        cp.copyto(V[0], v)
        T = np.zeros((m_max, m_max), dtype=np.float64)
        k_start = 0
        total_mv = 0
        E = 0.0
        y = np.array([1.0])
        b = 0.0
        m_used = 1
        ta = tol
        stop = False

        while total_mv < max_mv and not stop:
            for m in range(k_start, m_max):
                cp.copyto(acc, V[m])
                t0 = time.perf_counter()
                w = H.apply(acc)
                self.stats['products'] += 1
                total_mv += 1
                t0 = H._t('lanczos', t0)

                h_gpu[:m + 1].fill(0.0)
                for _ in range(2):
                    for j in range(m + 1):
                        cp.copyto(tmp, V[j])
                        c = cp.dot(tmp, w)
                        h_gpu[j] += c
                        w -= c * tmp
                h_cpu = cp.asnumpy(h_gpu[:m + 1])
                T[m, m] = float(h_cpu[m])

                b = float(cp.linalg.norm(w))
                m_used = m + 1
                ev, Sv = np.linalg.eigh(T[:m_used, :m_used])
                E = float(ev[0])
                y = Sv[:, 0]
                ta = tol * max(1.0, abs(E))
                stop = (b * abs(y[-1]) < ta) or (b < 1e-13) or (total_mv == n) or (total_mv == max_mv)
                t0 = H._t('lanczos', t0)
                if stop or m == m_max - 1:
                    break

                T[m, m + 1] = T[m + 1, m] = b
                w /= b
                cp.copyto(V[m + 1], w)

            if stop or total_mv >= max_mv:
                break

            Q_new = cp.empty((k_keep, n), dtype=v_dtype)
            for i in range(k_keep):
                acc.fill(0.0)
                for j in range(m_used):
                    cp.copyto(tmp, V[j])
                    acc += float(Sv[j, i]) * tmp
                cp.copyto(Q_new[i], acc)
            V[:k_keep] = Q_new
            del Q_new

            w /= b
            cp.copyto(V[k_keep], w)
            T.fill(0.0)
            for i in range(k_keep):
                T[i, i] = float(ev[i])
                rc = float(b * Sv[-1, i])
                T[i, k_keep] = rc
                T[k_keep, i] = rc
            k_start = k_keep

        res = float(b * abs(y[-1]))
        if hasattr(self, 'reslog'):
            self.reslog.append(dict(
                sweep=self.sweep_no, D=int(self.sweep_D), layer=r, n=int(n),
                k=total_mv, residual=res, tolerance=ta,
                capped=bool(total_mv == max_mv and res >= ta and total_mv < n),
            ))

        x = cp.zeros(n, dtype=cp.float64)
        for j in range(m_used):
            cp.copyto(tmp, V[j])
            x += float(y[j]) * tmp
        x /= cp.linalg.norm(x)
        self.M[r] = x
        H._t('lanczos', time.perf_counter())
        self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes())
        self._dev = (r, H, x)
        del V, v, tmp, acc, h_gpu
        self.stats['solves'] += 1
        self.stats['t_products'] += time.perf_counter() - t00
        return E
