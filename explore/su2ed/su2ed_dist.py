#!/usr/bin/env python3
"""su2ed with the vector distributed over several GPUs of one node: no card holds a whole vector.

Ownership.  A block is labelled by the (spin, momentum) of each of the three parts.  The bonds of the pair (a, b) change
the labels of a and b only; the spectator c keeps its label.  In layout L_c every block lives on the card that owns its
part-c label (greedy balance over the labels), so every GEMM of the pair with spectator c is local:
    pair (0, 2): spectator 1, layout L_1 = the home layout of the vectors (no exchange);
    pair (0, 1): spectator 2, layout L_2;      pair (1, 2): spectator 0, layout L_0.
For L_2 and L_0 the input is sent from the home layout in bulk: card g packs its blocks for card h (already permuted to
the pair layout (a, c, b) of the GEMM plan) into one contiguous segment, card h receives it into its pair-layout buffer
(its blocks ordered by source card, then block index, so every segment is contiguous on both sides); after the GEMMs
the product goes back the same way and card g adds it into its home piece.  Per card: the home pieces of the vectors,
the pair-layout buffers of x and of the product, one pack buffer, one stage buffer T shared by the three pairs, and the
GEMM plan of the card's own blocks (built for each card in parallel threads).

    python explore/su2ed/su2ed_dist.py A1x A1y A2x A2y S cards[,cards...] [check]"""
import sys, os, time, threading
import numpy as np
import cupy as cp
from cupy import cublas

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S
import su2ed_gpu as G

SPECTATOR_PAIR = {1: (0, 2), 2: (0, 1), 0: (1, 2)}
ORDER = (1, 2, 0)                      # layouts in the order of the product (home layout first)

_MOVE = r'''
typedef double T;
extern "C" __global__ void move(const T* __restrict__ src, T* __restrict__ dst, const long long* __restrict__ soff,
                                const long long* __restrict__ doff, const int* __restrict__ dims, const int* __restrict__ cblk,
                                const long long* __restrict__ cstart, int p0, int p1, int p2, int back, int chunk) {
    // block b: canonical order (C order of the part axes) <-> pair layout (axes p0, p1, p2)
    // back = 0: dst[doff + j] = src[soff + i];  back = 1: dst[doff + i] += src[soff + j]
    int b = cblk[blockIdx.x];
    long long so = soff[b], d0 = doff[b], s0 = cstart[blockIdx.x];
    int m[3] = {dims[3 * b], dims[3 * b + 1], dims[3 * b + 2]};
    long long n = (long long)m[0] * m[1] * m[2];
    for (long long i = s0 + threadIdx.x; i < s0 + chunk && i < n; i += blockDim.x) {
        int a[3]; long long r = i;
        a[2] = r % m[2]; r /= m[2]; a[1] = r % m[1]; a[0] = (int)(r / m[1]);
        long long j = ((long long)a[p0] * m[p1] + a[p1]) * m[p2] + a[p2];
        if (back) dst[d0 + i] += src[so + j]; else dst[d0 + j] = src[so + i];
    }
}
'''
CHUNK = 4096


def greedy(weights, p):
    load = np.zeros(p); own = {}
    for lab, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
        g = int(np.argmin(load)); own[lab] = g; load[g] += w
    return own, load


class Mover:
    """One move kernel launch over a set of blocks (per-block source and destination offsets)."""

    def __init__(self, kern, blocks, sizes, dims, soff, doff):
        cb, cs = [], []
        for i, b in enumerate(blocks):
            for s0 in range(0, int(sizes[b]), CHUNK):
                cb.append(i); cs.append(s0)
        self.k, self.n = kern, len(cb)
        self.dims = cp.asarray(dims[blocks].ravel().astype(np.int32))
        self.soff, self.doff = cp.asarray(soff.astype(np.int64)), cp.asarray(doff.astype(np.int64))
        self.cblk, self.cstart = cp.asarray(np.array(cb, np.int32)), cp.asarray(np.array(cs, np.int64))

    def __call__(self, src, dst, perm, back, stream=None):
        if self.n:
            self.k((self.n,), (256,), (src, dst, self.soff, self.doff, self.dims, self.cblk, self.cstart,
                                       np.int32(perm[0]), np.int32(perm[1]), np.int32(perm[2]), np.int32(back), np.int32(CHUNK)),
                   stream=stream)


class SU2Dist:
    def __init__(self, A1, A2, K=None, Stot=0, devices=(0, 1), log=print, threads=True, chunks=1):
        t0 = time.time()
        self.devices = list(devices); P = self.P = len(self.devices)
        H = self.host = S.KagomeSU2(A1, A2, K=K, xp=np, real=True, Stot=Stot)
        if not hasattr(H.part, 'A'):
            H.part.reduced()
        self.N, self.dim = H.N, H.dim
        labs = [lab for lab, _, _ in H.blocks]
        dims = np.array([sh for _, sh, _ in H.blocks], np.int64)
        sizes = dims.prod(1)
        nb = len(labs)
        t_host = time.time() - t0
        # owners of every block in each layout
        own = {}; chunk_of = {}
        nK = self.nchunks = max(1, int(chunks))
        for c in range(3):
            wt = {}
            for lab, s in zip(labs, sizes):
                wt[lab[c]] = wt.get(lab[c], 0) + int(s)
            o, _ = greedy(wt, P)
            own[c] = np.array([o[lab[c]] for lab in labs], np.int64)
            # chunks: the part-c labels of each card split into nK groups (greedy by size).  The pair of layout c keeps
            # the part-c label, so the product of one chunk needs the input of that chunk only.
            ch = {}
            for h in range(P):
                oh, _ = greedy({l_: w for l_, w in wt.items() if o[l_] == h}, nK)
                ch.update(oh)
            chunk_of[c] = np.array([ch[lab[c]] for lab in labs], np.int64)
        self.own, self.chunk_of = own, chunk_of
        # home layout L_1: card g holds the blocks it owns in L_1, in block order
        self.home_blocks = [np.nonzero(own[1] == g)[0] for g in range(P)]
        self.home_off = []
        for g in range(P):
            off = np.zeros(nb, np.int64); hb = self.home_blocks[g]
            off[hb] = np.concatenate([[0], np.cumsum(sizes[hb])[:-1]]) if len(hb) else []
            self.home_off.append(off)
        self.home_n = [int(sizes[hb].sum()) for hb in self.home_blocks]
        # layouts L_c, chunk k: card h holds its blocks of chunk k ordered by (home card, block); pack segments per chunk
        self.lay = {}
        for c in range(3):
            for k in range(nK):
                inch = chunk_of[c] == k
                L = dict(blocks=[], off=[], n=[], seg={}, pack_off=[np.zeros(nb, np.int64) for _ in range(P)], pack_seg={},
                         pack_blocks=[], pack_n=[])
                for h in range(P):
                    hb = np.nonzero((own[c] == h) & inch)[0]
                    hb = hb[np.lexsort((hb, own[1][hb]))]
                    off = np.zeros(nb, np.int64)
                    if len(hb):
                        off[hb] = np.concatenate([[0], np.cumsum(sizes[hb])[:-1]])
                    L['blocks'].append(hb); L['off'].append(off); L['n'].append(int(sizes[hb].sum()))
                    for g in range(P):      # segment of the blocks coming from home card g
                        sel = hb[own[1][hb] == g]
                        L['seg'][g, h] = (int(off[sel[0]]) if len(sel) else 0, int(sizes[sel].sum()), sel)
                for g in range(P):          # pack order on home card g: by destination card, then block
                    hb = self.home_blocks[g]; hb = hb[inch[hb]]
                    hb = hb[np.lexsort((hb, own[c][hb]))]
                    if len(hb):
                        L['pack_off'][g][hb] = np.concatenate([[0], np.cumsum(sizes[hb])[:-1]])
                    L['pack_blocks'].append(hb); L['pack_n'].append(int(sizes[hb].sum()))
                    for h in range(P):
                        sel = hb[own[c][hb] == h]
                        L['pack_seg'][g, h] = (int(L['pack_off'][g][sel[0]]) if len(sel) else 0, int(sizes[sel].sum()))
                self.lay[c, k] = L
        lmax = [max(max(self.lay[c, k]['n'][g] for c in range(3) for k in range(nK)), 1) for g in range(P)]
        bmax = [max([self.lay[c, k]['pack_n'][g] for c in (0, 2) for k in range(nK)] + [1]) for g in range(P)]
        # per card: chunk buffers, movers, plans
        self.cards = []
        for g, d in enumerate(self.devices):
            with cp.cuda.Device(d):
                kern = cp.RawModule(code=_MOVE).get_function('move')
                cd = dict(dev=d, xl=cp.zeros(lmax[g]), yl=cp.zeros(lmax[g]), buf=cp.zeros(bmax[g]),
                          stream=cp.cuda.Stream(non_blocking=True), mv={})
                for c in range(3):
                    for k in range(nK):
                        L = self.lay[c, k]
                        if c == 1:          # home layout: relayout of the card's own chunk blocks
                            hb = L['blocks'][g]
                            cd['mv'][c, k, 'in'] = Mover(kern, hb, sizes, dims, self.home_off[g][hb], L['off'][g][hb])
                            cd['mv'][c, k, 'out'] = Mover(kern, hb, sizes, dims, L['off'][g][hb], self.home_off[g][hb])
                        else:               # pack x into buf (pack order), unpack the returned product from buf
                            hb = L['pack_blocks'][g]
                            cd['mv'][c, k, 'in'] = Mover(kern, hb, sizes, dims, self.home_off[g][hb], L['pack_off'][g][hb])
                            cd['mv'][c, k, 'out'] = Mover(kern, hb, sizes, dims, L['pack_off'][g][hb], self.home_off[g][hb])
                self.cards.append(cd)
        for g, a in enumerate(self.devices):
            with cp.cuda.Device(a):
                for b in self.devices:
                    if a != b:
                        try:
                            cp.cuda.runtime.deviceEnablePeerAccess(b)
                        except cp.cuda.runtime.CUDARuntimeError:
                            pass
        t1 = time.time()
        self.plan_seconds = [0.0] * P

        def build(g):
            cd = self.cards[g]
            with cp.cuda.Device(cd['dev']):
                ts = time.time()
                eng = G.SU2GPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=())
                eng.xl, eng.yl = cd['xl'], cd['yl']
                calls, Tmax = {}, 0
                for c in ORDER:
                    for k in range(self.nchunks):
                        L = self.lay[c, k]
                        eng.owned = set(int(b) for b in L['blocks'][g])
                        eng.boff = L['off'][g]
                        if not eng.owned:
                            calls[c, k] = []; continue
                        Tmax = max(Tmax, eng._plan_fast(pairs=(SPECTATOR_PAIR[c],), finalize=False))
                        calls[c, k] = eng.calls
                T = cp.zeros(max(Tmax, 1))
                cd['exe'] = {}
                for key, cl_ in calls.items():
                    eng.calls = cl_
                    eng._finalize(Tmax, ts, T=T)
                    cd['exe'][key] = eng.exe
                cd['T'], cd['eng'] = T, eng
                cp.cuda.Device().synchronize()
                self.plan_seconds[g] = time.time() - ts

        if threads:
            th = [threading.Thread(target=build, args=(g,)) for g in range(P)]
            [t.start() for t in th]; [t.join() for t in th]
        else:
            for g in range(P):
                build(g)
        self.setup = dict(host=t_host, layouts=t1 - t0 - t_host, plans_wall=time.time() - t1, plans_per_card=self.plan_seconds)
        self.memory = []
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                self.memory.append(dict(home_piece=self.home_n[g] * 8, xl_yl=2 * cd['xl'].nbytes, buf=cd['buf'].nbytes,
                                        T=cd['T'].nbytes, pool=cp.get_default_memory_pool().used_bytes()))
        log(f'su2ed dist: kagome {self.N}, S = {Stot}, dim {self.dim:,} ({self.dim * 8 / 1e9:.2f} GB per vector), {P} cards, '
            f'home pieces {[round(n * 8 / 1e9, 2) for n in self.home_n]} GB, set-up {self.setup}')

    # ------------------------------------------------------------------ vectors
    def empty(self):
        out = []
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                out.append(cp.zeros(max(self.home_n[g], 1)))
        return out

    def scatter(self, x):
        """home pieces of a full host vector (canonical order)"""
        out = self.empty()
        for g, cd in enumerate(self.cards):
            idx = np.concatenate([np.arange(o, o + int(np.prod(sh))) for _, sh, o in (self.host.blocks[b] for b in self.home_blocks[g])]) \
                if len(self.home_blocks[g]) else np.zeros(0, np.int64)
            with cp.cuda.Device(cd['dev']):
                out[g][:len(idx)] = cp.asarray(x[idx])
        return out

    def gather(self, xs):
        x = np.zeros(self.dim)
        for g in range(self.P):
            idx = np.concatenate([np.arange(o, o + int(np.prod(sh))) for _, sh, o in (self.host.blocks[b] for b in self.home_blocks[g])]) \
                if len(self.home_blocks[g]) else np.zeros(0, np.int64)
            x[idx] = cp.asnumpy(xs[g][:len(idx)])
        return x

    def dot(self, a, b):
        tot = 0.0
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                # cuBLAS ddot: cp.dot of two 1-D arrays allocates a temporary of the whole piece (seen in mem_trace.py)
                tot += float(cublas.dot(a[g][:self.home_n[g]], b[g][:self.home_n[g]]))
        return tot

    # ------------------------------------------------------------------ product
    def _sync(self):
        for cd in self.cards:
            cd['stream'].synchronize()

    def _par(self, f):
        th = [threading.Thread(target=f, args=(g,)) for g in range(self.P)]
        [t.start() for t in th]; [t.join() for t in th]

    def matvec(self, xs, ys, timing=None, accumulate=False):
        """ys = H xs (accumulate: ys += H xs) on the home pieces, one chunk of one layout at a time."""
        tm = timing if timing is not None else {}
        if not accumulate:
            for g, cd in enumerate(self.cards):
                with cp.cuda.Device(cd['dev']):
                    ys[g].fill(0)
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                cp.cuda.Device().synchronize()
        for c in ORDER:
            pair = SPECTATOR_PAIR[c]; a, b = pair; perm = (a, c, b)
            for k in range(self.nchunks):
                L = self.lay[c, k]
                t = time.time()
                for g, cd in enumerate(self.cards):
                    with cp.cuda.Device(cd['dev']):
                        dst = cd['xl'] if c == 1 else cd['buf']
                        cd['mv'][c, k, 'in'](xs[g], dst, perm, 0, stream=cd['stream'])
                        cd['yl'][:max(L['n'][g], 1)].fill(0)
                self._sync()
                if c != 1:
                    for g, cg in enumerate(self.cards):
                        for h, ch in enumerate(self.cards):
                            so, n = L['pack_seg'][g, h]
                            do, n2, _ = L['seg'][g, h]
                            assert n == n2
                            if n:
                                with cp.cuda.Device(ch['dev']):
                                    cp.cuda.runtime.memcpyPeerAsync(ch['xl'].data.ptr + do * 8, ch['dev'], cg['buf'].data.ptr + so * 8,
                                                                    cg['dev'], n * 8, ch['stream'].ptr)
                    self._sync()
                tm['in', c] = tm.get(('in', c), 0.0) + time.time() - t
                t = time.time()

                def gemms(g, c=c, k=k):
                    cd = self.cards[g]
                    with cp.cuda.Device(cd['dev']):
                        for _, c1, c2 in cd['exe'].get((c, k), []):
                            G.gg.run(c1)
                            for cc in c2:
                                G.gg.run(cc)
                        cp.cuda.Device().synchronize()
                self._par(gemms)
                tm['gemm', c] = tm.get(('gemm', c), 0.0) + time.time() - t
                t = time.time()
                if c == 1:
                    for g, cd in enumerate(self.cards):
                        with cp.cuda.Device(cd['dev']):
                            cd['mv'][c, k, 'out'](cd['yl'], ys[g], perm, 1, stream=cd['stream'])
                else:                       # product back to the home cards, into buf, then added into ys
                    for g, cg in enumerate(self.cards):
                        for h, ch in enumerate(self.cards):
                            so, n = L['pack_seg'][g, h]
                            do, _, _ = L['seg'][g, h]
                            if n:
                                with cp.cuda.Device(cg['dev']):
                                    cp.cuda.runtime.memcpyPeerAsync(cg['buf'].data.ptr + so * 8, cg['dev'], ch['yl'].data.ptr + do * 8,
                                                                    ch['dev'], n * 8, cg['stream'].ptr)
                    self._sync()
                    for g, cd in enumerate(self.cards):
                        with cp.cuda.Device(cd['dev']):
                            cd['mv'][c, k, 'out'](cd['buf'], ys[g], perm, 1, stream=cd['stream'])
                self._sync()
                tm['out', c] = tm.get(('out', c), 0.0) + time.time() - t
        return ys

    _AXPBY = cp.ElementwiseKernel('float64 x, float64 a, float64 b', 'float64 y', 'y = a * x + b * y', 'su2dist_axpby')
    # y = a y with y as the only (output) argument: an elementwise call whose input aliases its output makes CuPy copy
    # the input first, a temporary of a whole vector piece
    _SCALE = cp.ElementwiseKernel('float64 a', 'float64 y', 'y = a * y', 'su2dist_scale')

    def _scale(self, a, y):
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                self._SCALE(float(a), y[g][:self.home_n[g]])

    def _random_fill(self, v, seed):
        """home pieces of a random start vector, uploaded in pieces of 2^24 (same numbers as one draw per card)"""
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                n = self.home_n[g]; rng = np.random.default_rng(seed + g)
                for s in range(0, n, 1 << 24):
                    e = min(n, s + (1 << 24)); v[g][s:e] = cp.asarray(rng.standard_normal(e - s))

    def _axpby(self, a, x, b, y):
        """y = a x + b y on every card, in place and without a temporary vector"""
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                n = self.home_n[g]
                self._AXPBY(x[g][:n], float(a), float(b), y[g][:n])

    def lanczos2(self, tol=1e-12, maxit=500, seed=7, steps=None, start=None):
        """Two-vector Lanczos: u <- H v - beta u (the product accumulates into the buffer of the previous vector).
        steps: run exactly that many steps (no convergence test).  Returns (lowest Ritz value, steps, seconds, product
        seconds, alphas, betas)."""
        v = self.empty() if start is None else start
        if start is None:
            self._random_fill(v, seed)
        u = self.empty()
        nrm = np.sqrt(self.dot(v, v)); self._scale(1.0 / nrm, v)
        al, be = [], []; b = 0.0; last = None; t0 = time.time(); tmv = 0.0
        n = steps if steps else maxit
        for it in range(n):
            if b:
                self._axpby(0.0, v, -b, u)          # u = -beta q_{j-1}
            t = time.time(); self.matvec(v, u, accumulate=True); tmv += time.time() - t
            a = self.dot(v, u); self._axpby(-a, v, 1.0, u)
            al.append(a); b = np.sqrt(self.dot(u, u)); be.append(b)
            if not steps and it >= 3:
                e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
                if last is not None and abs(e - last) < tol:
                    return e, it + 1, time.time() - t0, tmv, al, be
                last = e
            self._axpby(0.0, v, 1.0 / b, u)         # u = q_{j+1}
            v, u = u, v
        e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
        return e, n, time.time() - t0, tmv, al, be

    def lanczos(self, tol=1e-12, maxit=500, seed=7):
        rng = np.random.default_rng(seed)
        v = self.empty(); vp = self.empty(); w = self.empty()
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                v[g][:self.home_n[g]] = cp.asarray(np.random.default_rng(seed + g).standard_normal(self.home_n[g]))
        nrm = np.sqrt(self.dot(v, v))
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                v[g] /= nrm
        al, be = [], []; b = 0.0; last = None; t0 = time.time(); tmv = 0.0
        for it in range(maxit):
            t = time.time(); self.matvec(v, w); tmv += time.time() - t
            a = self.dot(v, w)
            for g, cd in enumerate(self.cards):
                with cp.cuda.Device(cd['dev']):
                    w[g] -= a * v[g]
                    if b:
                        w[g] -= b * vp[g]
            al.append(a); b = np.sqrt(self.dot(w, w)); be.append(b)
            if it >= 3:
                Tm = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
                e = np.linalg.eigvalsh(Tm)[0]
                if last is not None and abs(e - last) < tol:
                    return e, it + 1, time.time() - t0, tmv
                last = e
            vp, v = v, vp
            for g, cd in enumerate(self.cards):
                with cp.cuda.Device(cd['dev']):
                    v[g][...] = w[g] / b
        return last, maxit, time.time() - t0, tmv


def main():
    import json
    A1 = (int(sys.argv[1]), int(sys.argv[2])); A2 = (int(sys.argv[3]), int(sys.argv[4])); St = int(sys.argv[5])
    cards = [int(c) for c in sys.argv[6].split(',')]
    check = 'check' in sys.argv[7:]
    ref = None
    if check:                                    # one-card reference product (fits only small sectors)
        E1 = G.SU2GPU(A1, A2, Stot=St, log=lambda *a: None)
        x = np.random.default_rng(1).standard_normal(E1.dim)
        ref = cp.asnumpy(E1.matvec(cp.asarray(x)))
        del E1; cp.get_default_memory_pool().free_all_blocks()
    for P in cards:
        M = SU2Dist(A1, A2, Stot=St, devices=list(range(P)))
        rec = dict(N=M.N, S=St, cards=P, dim=int(M.dim), setup=M.setup,
                   memory_GB=[{k: round(v / 1e9, 3) for k, v in m.items()} for m in M.memory])
        xs = M.scatter(x) if check else M.empty()
        if not check:
            for g, cd in enumerate(M.cards):
                with cp.cuda.Device(cd['dev']):
                    xs[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(g).standard_normal(M.home_n[g]))
        ys = M.empty()
        M.matvec(xs, ys)
        if check:
            y = M.gather(ys); rec['max_rel_diff_vs_one_card'] = float(np.abs(y - ref).max() / np.abs(ref).max())
        best, tm = np.inf, None
        for _ in range(3):
            t = {}; s = time.time(); M.matvec(xs, ys, timing=t); s = time.time() - s
            if s < best:
                best, tm = s, t
        rec['product_seconds'] = best
        fl = lambda c: sum(2.0 * c['m'][i] * c['n'][i] * c['k'][i] * c['size'][i] for i in range(c['G']))
        flop = [sum(fl(c1) + sum(fl(cc) for cc in c2) for key in cd['exe'] for _, c1, c2 in cd['exe'][key]) for cd in M.cards]
        gem = sum(v for k, v in tm.items() if k[0] == 'gemm')
        rec['flop_per_product'] = sum(flop); rec['flop_per_card'] = flop
        rec['tflops_total'] = sum(flop) / best / 1e12; rec['tflops_per_card_in_gemm'] = max(flop) / gem / 1e12
        rec['phases'] = {f'{k[0]}{k[1]}': round(v, 4) for k, v in tm.items()}
        if 'nolanczos' not in sys.argv[7:]:
            e, it, tl, tmv = M.lanczos()
            rec.update(energy=float(e), steps=it, lanczos_seconds=tl, product_seconds_in_lanczos=tmv)
        print(json.dumps(rec), flush=True)
        del M, xs, ys
        for g in range(P):
            with cp.cuda.Device(g):
                cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
