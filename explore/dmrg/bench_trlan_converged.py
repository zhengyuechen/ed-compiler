#!/usr/bin/env python3
"""Converged DMRG benchmark: Baseline(40) vs TRLan(12,4) FP32 (max_mv=40 and 80)
on YC6-24 (D=400), YC6-60 (D=2400), and YC8-56 (D=2400).
Sweeps at target D until |E_sw - E_{sw-1}| < 1e-7.
"""
import argparse
import gc
import os
import sys
import time
import numpy as np
import cupy as cp

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(_ROOT, 'src'))

import edc_dmrg as ed  # noqa: E402
import edc_dmrg_sharedslab as e1s  # noqa: E402


class DMRGGPU3g1slabTRLan(e1s.DMRGGPU3g1slab):
    """DMRGGPU3g1slab with Thick-Restart Lanczos and optional FP32 Krylov basis V."""
    version = 'dmrg-shared-slab-trlan'

    def __init__(self, *args, trlan_max=12, trlan_keep=4, v_fp32=True, max_mv=40, **kwargs):
        self.trlan_max = int(trlan_max)
        self.trlan_keep = int(trlan_keep)
        self.v_fp32 = bool(v_fp32)
        self.max_mv = int(max_mv)
        super().__init__(*args, **kwargs)

    def solve(self, r, tol=1e-6, maxit=None):
        assert not self.host
        t00 = time.perf_counter()
        H = self.product_cls(self, r, self.prof)
        n = H.n
        v = self.M[r] / cp.linalg.norm(self.M[r])
        if self.noise > 0:
            xi = cp.random.standard_normal(n)
            v = v + (self.noise / float(cp.linalg.norm(xi))) * xi
            v /= cp.linalg.norm(v)

        max_mv = min(int(maxit or self.max_mv), n)
        m_max = min(self.trlan_max, n)
        if n <= 64 or max_mv <= m_max:
            # Tiny sector or fits inside m_max without restart: exact standard Lanczos in v_dtype
            return self._solve_single(r, H, v, n, tol, max_mv, t00)

        k_keep = min(self.trlan_keep, max(1, m_max - 2))
        v_dtype = cp.float32 if self.v_fp32 else cp.float64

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

                # Two-pass CGS with async GPU dot accumulations and 1n FP64 scratch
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

            # Thick restart: keep k_keep lowest Ritz vectors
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

    def _solve_single(self, r, H, v, n, tol, m, t00):
        V = cp.empty((m, n), dtype=cp.float64)
        V[0] = v
        al, be = [], []
        E = 0.0
        y = np.array([1.0])
        b = 0.0
        k = 1
        t0 = H._t('lanczos', time.perf_counter())
        for it in range(m):
            w = H.apply(V[it])
            self.stats['products'] += 1
            t0 = time.perf_counter()
            a = float(V[it] @ w)
            al.append(a)
            w -= a * V[it]
            if be:
                w -= be[-1] * V[it - 1]
            w -= V[:k].T @ (V[:k] @ w)
            b = float(cp.linalg.norm(w))
            ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1))
            E = float(ev[0])
            y = Sv[:, 0]
            stop = b * abs(y[-1]) < tol * max(1.0, abs(E)) or b < 1e-13 or k == n or k == m
            if not stop:
                be.append(b)
                V[k] = w / b
                k += 1
            t0 = H._t('lanczos', t0)
            if stop:
                break
        res = float(b * abs(y[-1]))
        ta = tol * max(1.0, abs(E))
        if hasattr(self, 'reslog'):
            self.reslog.append(dict(
                sweep=self.sweep_no, D=int(self.sweep_D), layer=r, n=int(n),
                k=k, residual=res, tolerance=ta, capped=bool(k == m and res >= ta and m < n),
            ))
        x = cp.asarray(y[:k]) @ V[:k]
        x /= cp.linalg.norm(x)
        self.M[r] = x
        H._t('lanczos', t0)
        self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes())
        self._dev = (r, H, x)
        del V, v
        self.stats['solves'] += 1
        self.stats['t_products'] += time.perf_counter() - t00
        return E


def run_converged(name, Lx, c, D, warm_Ds, max_close=25):
    print(f"\n=== Converged DMRG Benchmark: {name} (Lx={Lx}, c={c}, D={D}) ===")
    lat = ed.kagome_cylinder(Lx, c)
    model = ed.Model(lat)
    nup = lat.N // 2
    K = 0

    configs = [
        ('Baseline(40)',          e1s.DMRGGPU3g1slab,   dict()),
        ('TRLan(12,4) FP32 m40',  DMRGGPU3g1slabTRLan, dict(trlan_max=12, trlan_keep=4, v_fp32=True, max_mv=40)),
        ('TRLan(12,4) FP32 m80',  DMRGGPU3g1slabTRLan, dict(trlan_max=12, trlan_keep=4, v_fp32=True, max_mv=80)),
    ]

    e_base = None
    for label, cls, kw in configs:
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        t0 = time.perf_counter()
        eng = cls(model, nup, K, seed=0, **kw)
        dev_peak_b = 0

        def track_dev():
            nonlocal dev_peak_b
            free, tot = cp.cuda.runtime.memGetInfo()
            dev_peak_b = max(dev_peak_b, tot - free)

        for Dw in warm_Ds:
            eng.sweep(Dw, 1e-2, tol=1e-4, noise=1e-4)
            track_dev()
        for al in (1e-2, 1e-3, 1e-4, 1e-5):
            eng.sweep(D, al, tol=3e-5, noise=0.0)
            track_dev()

        E_prev = None
        close_sweeps = 0
        for sw in range(1, max_close + 1):
            E = eng.sweep(D, 0.0, tol=1e-6, noise=0.0)
            track_dev()
            close_sweeps = sw
            dE_sw = abs(E - E_prev) if E_prev is not None else float('inf')
            print(f"    [{label}] close sw={sw:2d}: E={E:.10f}, |dE_sw|={dE_sw:.2e}, prod={eng.stats['products']}", flush=True)
            if E_prev is not None and dE_sw < 1e-7:
                break
            E_prev = E

        cp.cuda.Stream.null.synchronize()
        wall = time.perf_counter() - t0
        pool_gib = max((e['pool_gib'] for e in getattr(eng, 'sweep_log', [])), default=0.0)
        peak_gib = eng.peak / (2 ** 30)
        dev_peak_gib = dev_peak_b / (2 ** 30)
        trunc = float(eng.stats.get('truncation', 0.0))
        prods = int(eng.stats['products'])
        lbond = int(max(b.dims.sum() for b in eng.bond))
        if e_base is None:
            e_base = float(E)
        print(
            f"  SUMMARY {label:<22} | E={E:.10f} (dE={E - e_base:+.2e}) | "
            f"Dmax={lbond:4d} | close={close_sweeps:2d} | disc={trunc:.2e} | "
            f"prod={prods:5d} | t={wall:7.2f}s | pool={pool_gib:5.2f}GiB | "
            f"peak={peak_gib:5.2f}GiB | dev_peak={dev_peak_gib:5.2f}GiB",
            flush=True,
        )
        del eng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', choices=['sanity', 'yc6', 'yc8', 'all'], default='all')
    args = ap.parse_args()
    if args.suite in ('sanity', 'all'):
        run_converged('YC6-24 sanity', Lx=3, c=3, D=400, warm_Ds=(100, 200), max_close=15)
    if args.suite in ('yc6', 'all'):
        run_converged('YC6-60 D=2400', Lx=7, c=3, D=2400, warm_Ds=(600, 1200), max_close=25)
    if args.suite in ('yc8', 'all'):
        run_converged('YC8-56 D=2400', Lx=5, c=4, D=2400, warm_Ds=(600, 1200), max_close=25)


if __name__ == '__main__':
    main()
