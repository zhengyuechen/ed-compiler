#!/usr/bin/env python3
"""su2ed on several GPUs of one node.  The input blocks are dealt to the cards (largest first, each to the least loaded
card); every card holds the whole input vector, runs stage 1 and the stage-2 GEMMs of its own input blocks into a
full-length partial product; the partial products are summed on card 0 (bulk peer copies).  Lanczos runs on card 0."""
import sys, os, time
import numpy as np, cupy as cp
import su2ed_gpu as G
import su2ed_proto as S


class SU2Multi:
    def __init__(self, A1, A2, K=None, Stot=0, ngpu=2, log=print):
        t0 = time.time()
        host = S.KagomeSU2(A1, A2, K=K, xp=np, real=True, Stot=Stot)
        cost = np.array([sh[0] * sh[1] * sh[2] * (sh[0] + sh[2]) for _, sh, _ in host.blocks], float)   # ~ GEMM work per block
        load = np.zeros(ngpu); own = [set() for _ in range(ngpu)]
        for bi in np.argsort(-cost):
            g = int(np.argmin(load)); own[g].add(int(bi)); load[g] += cost[bi]
        self.ngpu, self.dim = ngpu, host.dim
        self.w = []
        for g in range(ngpu):
            with cp.cuda.Device(g):
                self.w.append(G.SU2GPU(A1, A2, K=K, Stot=Stot, host=host, owned=own[g], log=lambda *a: None, pair_basis=()))
        for g in range(ngpu):
            with cp.cuda.Device(g):
                for h in range(ngpu):
                    if g != h:
                        try:
                            cp.cuda.runtime.deviceEnablePeerAccess(h)
                        except cp.cuda.runtime.CUDARuntimeError:
                            pass
        self.xs, self.ys = [], []
        for g in range(ngpu):
            with cp.cuda.Device(g):
                self.xs.append(cp.zeros(self.dim)); self.ys.append(cp.zeros(self.dim))
        with cp.cuda.Device(0):
            self.tmp = cp.zeros(self.dim)
        log(f'su2ed multi: kagome {host.N}, S = {Stot}, dim {self.dim:,}, {ngpu} cards, load balance {load.min() / load.max():.3f}, '
            f'set-up {time.time() - t0:.1f} s')

    def matvec(self, x, y=None):
        """x, y on card 0."""
        n8 = self.dim * 8
        with cp.cuda.Device(0):
            if y is None:
                y = cp.empty_like(x)
            cp.cuda.Device(0).synchronize()
        for g in range(self.ngpu):                              # broadcast x (bulk)
            with cp.cuda.Device(g):
                if g == 0:
                    self.xs[0][...] = x
                else:
                    cp.cuda.runtime.memcpyPeerAsync(self.xs[g].data.ptr, g, x.data.ptr, 0, n8, cp.cuda.get_current_stream().ptr)
        import threading                                         # one host thread per card: cuBLAS calls block the issuing thread
        def work(g):
            with cp.cuda.Device(g):
                self.w[g].matvec(self.xs[g], self.ys[g])
        th = [threading.Thread(target=work, args=(g,)) for g in range(self.ngpu)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        for g in range(self.ngpu):
            cp.cuda.Device(g).synchronize()
        with cp.cuda.Device(0):                                 # sum the partial products on card 0 (bulk)
            y[...] = self.ys[0]
            for g in range(1, self.ngpu):
                cp.cuda.runtime.memcpyPeer(self.tmp.data.ptr, 0, self.ys[g].data.ptr, g, n8)
                y += self.tmp
        return y

    def lanczos(self, tol=1e-12, maxit=400, seed=7):
        with cp.cuda.Device(0):
            rng = np.random.default_rng(seed)
            v = cp.asarray(rng.standard_normal(self.dim)); v /= cp.linalg.norm(v)
            vp = cp.zeros_like(v); w = cp.zeros_like(v)
            al, be = [], []; b = 0.0; last = None; t0 = time.time()
            for it in range(maxit):
                self.matvec(v, w)
                a = float(cp.dot(v, w)); w -= a * v
                if b:
                    w -= b * vp
                al.append(a); b = float(cp.linalg.norm(w)); be.append(b)
                if it >= 3:
                    T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
                    e = np.linalg.eigvalsh(T)[0]
                    if last is not None and abs(e - last) < tol:
                        return e, it + 1, time.time() - t0
                    last = e
                vp, v = v, vp
                v[...] = w / b
            return last, maxit, time.time() - t0


if __name__ == '__main__':
    A1 = (int(sys.argv[1]), int(sys.argv[2])); A2 = (int(sys.argv[3]), int(sys.argv[4]))
    St = int(sys.argv[5]); ngpus = [int(x) for x in sys.argv[6].split(',')]
    ref = None
    for ng in ngpus:
        M = SU2Multi(A1, A2, Stot=St, ngpu=ng)
        with cp.cuda.Device(0):
            x = cp.asarray(np.random.default_rng(1).standard_normal(M.dim))
            y = M.matvec(x); cp.cuda.Device(0).synchronize()
            if ref is None:
                ref = cp.asnumpy(y)
            err = float(np.abs(cp.asnumpy(y) - ref).max() / np.abs(ref).max())
            t0 = time.time()
            for _ in range(3):
                M.matvec(x, y)
            cp.cuda.Device(0).synchronize(); tp = (time.time() - t0) / 3
        if os.environ.get('SU2ED_NO_LANCZOS'):                     # product timing only (fits a 30-minute job at S = 1)
            print(f'{ng} card(s): product {tp:.4f} s (vs first set {err:.1e} relative)', flush=True)
        else:
            e, it, tl = M.lanczos()
            print(f'{ng} card(s): product {tp:.4f} s (vs first set {err:.1e} relative), E = {e:.12f}, {it} steps, Lanczos {tl:.1f} s', flush=True)
        del M; 
        for g in range(ng):
            with cp.cuda.Device(g):
                cp.get_default_memory_pool().free_all_blocks()
