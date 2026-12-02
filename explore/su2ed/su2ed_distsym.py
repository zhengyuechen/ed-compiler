#!/usr/bin/env python3
"""Point-group sectors of su2ed on several GPUs of one node (su2ed_dist layouts + su2ed_symfast coordinates).

Vectors: the redundant coordinates of su2ed_symfast (whole representative block group of every orbit, x sqrt(size)),
each orbit stored on one home card (greedy balance by size).  The product runs layout by layout (spectator c = 1, 2, 0)
and chunk by chunk as in su2ed_dist: in layout L_c every block lives on the card that owns its part-c label, so the
GEMMs of the pair with spectator c are local.  Per (c, chunk):
  1. every home card expands (scale 1/(sqrt(size)|Stab|), permutation to the pair layout) the representative blocks of
     its orbits that the chunk needs into a pack buffer, ordered by destination card; one peer copy per (home, card);
  2. each card runs the GEMMs of its representative input blocks (owned inputs, separate input offsets) into the chunk's
     output blocks (all blocks of the chunk on that card);
  3. each card folds those output blocks onto the orbits they belong to (only the descriptors whose source block is in
     its chunk output), into partial sums ordered by the orbit's home card; one peer copy per (card, home);
  4. every home card adds the partial sums into its pieces.
Transfers carry representative blocks and folded partial sums only (about 1/|G| of the momentum-sector volume each).
Memory per card: the home pieces, the chunk input (representative blocks only), the chunk output, the partial sums,
pack/receive buffers and the stage buffer T.

    python explore/su2ed/su2ed_distsym.py A1x A1y A2x A2y S Kname irrep cards[,cards] [chunks] [ops|-] [check]"""
import sys, os, time, threading, json
import numpy as np
import cupy as cp
from cupy import cublas

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S
import su2ed_pg as PGm
import su2ed_adapt as AD
import su2ed_gpu as G
import su2ed_dist as DI
import su2ed_symfast as SF

_ADD = r'''
typedef long long i64;
extern "C" __global__ void seg_add(const i64* dst_off, const i64* src_off, const i64* len, const double* src, double* dst) {
    i64 s = blockIdx.x, n = len[s];
    const double* a = src + src_off[s]; double* b = dst + dst_off[s];
    for (i64 i = threadIdx.x; i < n; i += blockDim.x) b[i] += a[i];
}
'''


def _dev_arrays(d):
    return {k: cp.asarray(np.ascontiguousarray(v)) for k, v in d.items()}


def _tasks(orbs, dims, task_entries=1 << 15):
    to, tl, th = [], [], []
    for i, o in enumerate(orbs):
        ne = int(np.prod(dims[o]))
        for lo in range(0, ne, task_entries):
            to.append(i); tl.append(lo); th.append(min(ne, lo + task_entries))
    return np.asarray(to, np.int64), np.asarray(tl, np.int64), np.asarray(th, np.int64)


class SU2DistSym:
    def __init__(self, A1, A2, K, Stot, irrep, devices=(0, 1), chunks=1, ops=None, log=print, threads=True, part=None, AB=None,
                 dry=False):
        """dry=True: layouts and per-card plan sizes only (no GPU; the plans are built by the CPU back end with host
        pointers), for memory budgets before a run (self.budget)."""
        t0 = time.time()
        self.devices = list(devices); P = self.P = len(self.devices)
        E0 = S.KagomeSU2(A1, A2, Stot=Stot, part=part); Pp = E0.part
        AB = AB if AB is not None else AD.AdaptedBasis(E0, log=lambda *x: None)
        H = self.host = S.KagomeSU2(A1, A2, K=K, Stot=Stot, part=Pp, Apart=AB.reduced())
        PG = PGm.PointGroup(H, log=lambda *x: None)
        if ops is not None:
            assert ops[0] == 'E' and set(ops) <= set(PG.little), ops
            PG.little = list(ops)
        self.little = PG.little
        chars = H.cl.irrep_table(Pp.ks[K], PG.little)[irrep]
        B = self.B = SF.SymBlocks(H, AB, chars, PG, log=lambda *x: None)
        self.N, self.dim = H.N, H.dim
        labs = [lab for lab, _, _ in H.blocks]
        dims = np.array([sh for _, sh, _ in H.blocks], np.int64)
        sizes = dims.prod(1); nb = len(labs)
        no = B.norb; n12max = B.n12max
        odims = B.odims.reshape(no, 3); on12 = B.on12
        osize = on12 * odims.prod(1)                          # stored numbers per orbit
        orb_of_block = np.full(nb, -1, np.int64)
        for o in range(no):
            orb_of_block[B.oblkb[o][B.oblkb[o] >= 0]] = o
        dorb = np.repeat(np.arange(no), np.diff(B.optr))       # orbit of every descriptor
        t_host = time.time() - t0
        # ---- layouts and chunks of su2ed_dist (owners by part-c label), home card of every orbit (greedy by size)
        own, chunk_of = {}, {}
        nK = self.nchunks = max(1, int(chunks))
        for c in range(3):
            wt = {}
            for lab, s in zip(labs, sizes):
                wt[lab[c]] = wt.get(lab[c], 0) + int(s)
            o_, _ = DI.greedy(wt, P)
            own[c] = np.array([o_[lab[c]] for lab in labs], np.int64)
            if os.environ.get('SYMDIST_OWN') is not None:     # diagnosis: every block computed on one card
                own[c][:] = int(os.environ['SYMDIST_OWN'])
            ch = {}
            for h in range(P):
                oh, _ = DI.greedy({l_: w for l_, w in wt.items() if o_[l_] == h}, nK)
                ch.update(oh)
            chunk_of[c] = np.array([ch[lab[c]] for lab in labs], np.int64)
        home, _ = DI.greedy({o: int(osize[o]) for o in range(no)}, P)
        self.home = home = np.array([home[o] for o in range(no)], np.int64)
        if os.environ.get('SYMDIST_HOME0'):                    # diagnosis: every orbit stored on card 0
            self.home = home = np.zeros(no, np.int64)
        self.home_orbs = [np.nonzero(home == g)[0] for g in range(P)]
        self.hoff = np.zeros(no, np.int64); self.home_n = []
        for g in range(P):
            ho = self.home_orbs[g]
            self.hoff[ho] = np.concatenate([[0], np.cumsum(osize[ho])[:-1]]) if len(ho) else []
            self.home_n.append(int(osize[ho].sum()))
        # ---- per (c, chunk): inputs (rep blocks), outputs (all blocks), fold descriptors, segments
        self.lay = {}
        rep_owner = {c: own[c][B.oblkb[:, 0]] for c in range(3)}          # owner of each orbit's rep block in layout c
        rep_chunk = {c: chunk_of[c][B.oblkb[:, 0]] for c in range(3)}
        mx = dict(xl=1, yl=1, pack=1, pbuf=1, recv=1)
        for c in range(3):
            for k in range(nK):
                L = dict(in_orbs=[], in_off=[], in_seg={}, pack=[], pack_seg={}, out_blocks=[], out_off=[], fold=[],
                         pf_seg={}, recv=[], recv_seg={})
                for h in range(P):
                    orbs = np.nonzero((rep_owner[c] == h) & (rep_chunk[c] == k))[0]
                    orbs = orbs[np.lexsort((orbs, home[orbs]))]          # by home card, then orbit
                    ioff = np.zeros(nb, np.int64); o_ = 0; segs = {}
                    for o in orbs:
                        segs.setdefault(int(home[o]), [o_, 0])
                        for j in range(on12[o]):
                            ioff[B.oblkb[o][j]] = o_; o_ += int(odims[o].prod())
                        segs[int(home[o])][1] = o_ - segs[int(home[o])][0]
                    L['in_orbs'].append(orbs); L['in_off'].append(ioff); mx['xl'] = max(mx['xl'], o_)
                    for g in range(P):
                        L['in_seg'][g, h] = tuple(segs.get(g, (0, 0)))
                    ob = np.nonzero((own[c] == h) & (chunk_of[c] == k))[0]
                    ooff = np.zeros(nb, np.int64)
                    if len(ob):
                        ooff[ob] = np.concatenate([[0], np.cumsum(sizes[ob])[:-1]])
                    L['out_blocks'].append(ob); L['out_off'].append(ooff); mx['yl'] = max(mx['yl'], int(sizes[ob].sum()))
                    # fold on h: descriptors whose source block is a chunk output on h
                    inout = np.zeros(nb, bool); inout[ob] = True
                    dsel = np.nonzero(inout[B.dsrcb[:, 0]])[0]
                    torbs = np.unique(dorb[dsel])
                    torbs = torbs[np.lexsort((torbs, home[torbs]))]
                    slot = {int(o): 0 for o in torbs}; p_ = 0; psegs = {}
                    for o in torbs:
                        psegs.setdefault(int(home[o]), [p_, 0]); slot[int(o)] = p_; p_ += int(osize[o])
                        psegs[int(home[o])][1] = p_ - psegs[int(home[o])][0]
                    mx['pbuf'] = max(mx['pbuf'], p_)
                    for g in range(P):
                        L['pf_seg'][h, g] = tuple(psegs.get(g, (0, 0)))
                    # descriptor arrays of this fold (orbits in slot order)
                    order = np.lexsort((dsel, np.array([slot[int(o)] for o in dorb[dsel]])))
                    dsel = dsel[order]
                    optr = np.zeros(len(torbs) + 1, np.int64)
                    pos = {int(o): i for i, o in enumerate(torbs)}
                    cnt = np.bincount([pos[int(o)] for o in dorb[dsel]], minlength=len(torbs)) if len(dsel) else np.zeros(len(torbs), int)
                    optr[1:] = np.cumsum(cnt)
                    dsrc = np.where(B.dsrcb[dsel] >= 0, ooff[np.maximum(B.dsrcb[dsel], 0)], -1)
                    t_o, t_l, t_h = _tasks(torbs, odims)
                    L['fold'].append(dict(t_orb=t_o, t_lo=t_l, t_hi=t_h, optr=optr, odims=odims[torbs].reshape(-1),
                                          on12=on12[torbs], ovoff=np.array([slot[int(o)] for o in torbs], np.int64),
                                          oscale=B.oscale[torbs], dsig=B.dsig.reshape(-1, 3)[dsel].reshape(-1).astype(np.int32),
                                          dtab=B.dtab.reshape(-1, 3)[dsel].reshape(-1), dsrc=dsrc.reshape(-1), dR=B.dR[dsel],
                                          dchi=B.dchi[dsel], n=len(t_o), orbs=torbs))
                for g in range(P):
                    # pack on home g: its orbits whose rep is a chunk input somewhere, by destination card then orbit
                    ho = self.home_orbs[g]
                    ho = ho[rep_chunk[c][ho] == k]
                    ho = ho[np.lexsort((ho, rep_owner[c][ho]))]
                    poff = []; o_ = 0; segs = {}
                    for o in ho:
                        h = int(rep_owner[c][o]); segs.setdefault(h, [o_, 0])
                        poff.append([o_ + j * int(odims[o].prod()) for j in range(on12[o])] + [-1] * (n12max - on12[o]))
                        o_ += int(osize[o]); segs[h][1] = o_ - segs[h][0]
                    mx['pack'] = max(mx['pack'], o_)
                    for h in range(P):
                        L['pack_seg'][g, h] = tuple(segs.get(h, (0, 0)))
                        assert L['pack_seg'][g, h][1] == L['in_seg'][g, h][1]
                    t_o, t_l, t_h = _tasks(ho, odims)
                    L['pack'].append(dict(t_orb=t_o, t_lo=t_l, t_hi=t_h, odims=odims[ho].reshape(-1), on12=on12[ho],
                                          ovoff=self.hoff[ho], ofac=B.ofac[ho],
                                          oblk=np.asarray(poff, np.int64).reshape(-1) if len(ho) else np.zeros(0, np.int64), n=len(t_o)))
                    # receive on home g: partial sums from every card h, by h (tables filled in _fold_orbs)
                    r_ = 0
                    for h in range(P):
                        pn = L['pf_seg'][h, g][1]
                        L['recv_seg'][h, g] = (r_, pn); r_ += pn
                    mx['recv'] = max(mx['recv'], r_)
                    L['recv'].append(None)
                self.lay[c, k] = L
        self._fold_orbs(B, osize, dorb)
        if dry:
            self._dry_budget(A1, A2, K, Stot, H, B, osize, nK, t0, log)
            return
        # ---- per card: buffers, kernels, plans
        self.cards = []
        for g, d in enumerate(self.devices):
            with cp.cuda.Device(d):
                cd = dict(dev=d, stream=cp.cuda.Stream(non_blocking=True), xl=cp.zeros(mx['xl']), yl=cp.zeros(mx['yl']),
                          pack=cp.zeros(mx['pack']), pbuf=cp.zeros(mx['pbuf']), recv=cp.zeros(mx['recv']),
                          add=cp.RawModule(code=_ADD).get_function('seg_add'))
                SF._CUK = None                                  # kernels are per device: compile in this context
                cd['kf'], cd['ke'] = SF._cuk()
                cd['tab'] = _dev_arrays(dict(pinv=B.pinv, psgn=B.psgn, Rpool=B.Rpool))
                cd['pack_d'] = {ck: _dev_arrays({kk: v for kk, v in self.lay[ck]['pack'][g].items() if kk != 'n'}) for ck in self.lay}
                cd['fold_d'] = {ck: _dev_arrays({kk: v for kk, v in self.lay[ck]['fold'][g].items() if kk not in ('n', 'orbs')}) for ck in self.lay}
                cd['recv_d'] = {ck: [tuple(cp.asarray(np.asarray(a, np.int64)) for a in t) for t in self.lay[ck]['recv'][g]] for ck in self.lay}
                self.cards.append(cd)
        SF._CUK = None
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
                eng = G.SU2GPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None)
                eng.xl, eng.yl = cd['xl'], cd['yl']
                calls, Tmax = {}, 0
                for c in DI.ORDER:
                    for k in range(nK):
                        L = self.lay[c, k]
                        owned = set(int(b) for o in L['in_orbs'][g] for b in B.oblkb[o] if b >= 0)
                        eng.owned, eng.boff_in, eng.boff = owned, L['in_off'][g], L['out_off'][g]
                        if not owned:
                            calls[c, k] = []; continue
                        Tmax = max(Tmax, eng._plan_fast(pairs=(DI.SPECTATOR_PAIR[c],), finalize=False))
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
        self.setup = dict(host=round(t_host, 1), layouts=round(t1 - t0 - t_host, 1), plans_wall=round(time.time() - t1, 1))
        self.memory = []
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                self.memory.append(dict(home_piece=self.home_n[g] * 8, xl=cd['xl'].nbytes, yl=cd['yl'].nbytes, pack=cd['pack'].nbytes,
                                        pbuf=cd['pbuf'].nbytes, recv=cd['recv'].nbytes, T=cd['T'].nbytes,
                                        pool=cp.get_default_memory_pool().used_bytes()))
        self.n = B.n
        log(f'su2ed distsym: kagome {self.N}, S = {Stot}, irrep {irrep} of {len(self.little)} ops, stored {B.n:,} '
            f'(momentum sector {self.dim:,}), {P} cards, {nK} chunks, home pieces {[round(n * 8 / 1e9, 2) for n in self.home_n]} GB, '
            f'set-up {self.setup}')

    def _dry_budget(self, A1, A2, K, Stot, H, B, osize, nK, t0, log):
        """Per-card bytes (FP64) of every buffer of a run, the stage buffer T and the GEMM count of the plan."""
        import su2ed_cpu as C
        P = self.P
        sizes = np.array([int(np.prod(sh)) for _, sh, _ in H.blocks], np.int64)
        per = []
        for g in range(P):
            xl = max(int(sum(int(osize[o]) for o in self.lay[ck]['in_orbs'][g])) for ck in self.lay)
            yl = max(int(sizes[self.lay[ck]['out_blocks'][g]].sum()) for ck in self.lay)
            pk = max(int(sum(n for (gg_, h), (o_, n) in self.lay[ck]['pack_seg'].items() if gg_ == g)) for ck in self.lay)
            pb = max(int(sum(n for (h, gg_), (o_, n) in self.lay[ck]['pf_seg'].items() if h == g)) for ck in self.lay)
            rv = max(int(sum(n for (h, gg_), (o_, n) in self.lay[ck]['recv_seg'].items() if gg_ == g)) for ck in self.lay)
            eng = C.SU2CPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None)
            eng.xl = eng.yl = np.zeros(1)
            Tmax, ngemm, ts = 0, 0, time.time()
            for c in DI.ORDER:
                for k in range(nK):
                    L = self.lay[c, k]
                    owned = set(int(b) for o in L['in_orbs'][g] for b in B.oblkb[o] if b >= 0)
                    if not owned:
                        continue
                    eng.owned, eng.boff_in, eng.boff = owned, L['in_off'][g], L['out_off'][g]
                    Tmax = max(Tmax, eng._plan_fast(pairs=(DI.SPECTATOR_PAIR[c],), finalize=False))
                    for _, s1g, s2all in eng.calls:
                        ngemm += sum(len(gr['A']) for gr in s1g)
                        for col in s2all:
                            ngemm += len(col['A']) if col.get('packed') else sum(len(v[0]) for v in col.values())
            per.append(dict(home_piece=self.home_n[g] * 8, xl=xl * 8, yl=yl * 8, pack=pk * 8, pbuf=pb * 8, recv=rv * 8, T=Tmax * 8,
                            gemms=ngemm, plan_pointer_bytes_est=ngemm * 3 * 8, plan_seconds=round(time.time() - ts, 1)))
            log(f'dry budget card {g}: {per[-1]}')
        self.budget = per
        self.n = B.n
        self.setup = dict(total=round(time.time() - t0, 1))

    def _fold_orbs(self, B, osize, dorb):
        """Receive tables: for every (c, k), home g and source card h, the (dst offset in the piece, src offset in recv,
        length) of each orbit.  One add launch per source card: an orbit can get partial sums from several cards, and
        within one launch every orbit appears once (no two thread blocks add into the same numbers)."""
        for (c, k), L in self.lay.items():
            for g in range(self.P):
                per_h = []
                for h in range(self.P):
                    dst, src, ln = [], [], []
                    r0, pn = L['recv_seg'][h, g]
                    if pn:
                        po = L['pf_seg'][h, g][0]
                        f = L['fold'][h]
                        for o, so in zip(f['orbs'], f['ovoff']):
                            if self.home[o] != g:
                                continue
                            dst.append(int(self.hoff[o])); src.append(r0 + int(so) - po); ln.append(int(osize[o]))
                    assert len(set(dst)) == len(dst)
                    per_h.append((dst, src, ln))
                L['recv'][g] = per_h

    # ------------------------------------------------------------------ vectors
    def empty(self):
        out = []
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                out.append(cp.zeros(max(self.home_n[g], 1)))
        return out

    def scatter(self, v):
        """home pieces of a whole stored vector (su2ed_symfast order)"""
        out = self.empty()
        for g, cd in enumerate(self.cards):
            idx = np.concatenate([np.arange(self.B.ovoff[o], self.B.ovoff[o] + self.B.on12[o] * int(np.prod(self.B.odims.reshape(-1, 3)[o])))
                                  for o in self.home_orbs[g]]) if len(self.home_orbs[g]) else np.zeros(0, np.int64)
            with cp.cuda.Device(cd['dev']):
                out[g][:len(idx)] = cp.asarray(v[idx])
        return out

    def gather(self, vs):
        v = np.zeros(self.B.n)
        for g in range(self.P):
            idx = np.concatenate([np.arange(self.B.ovoff[o], self.B.ovoff[o] + self.B.on12[o] * int(np.prod(self.B.odims.reshape(-1, 3)[o])))
                                  for o in self.home_orbs[g]]) if len(self.home_orbs[g]) else np.zeros(0, np.int64)
            v[idx] = cp.asnumpy(vs[g][:len(idx)])
        return v

    def dot(self, a, b):
        tot = 0.0
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                tot += float(cublas.dot(a[g][:self.home_n[g]], b[g][:self.home_n[g]]))
        return tot

    # ------------------------------------------------------------------ product
    def _sync(self):
        for cd in self.cards:
            with cp.cuda.Device(cd['dev']):
                cp.cuda.Device().synchronize()

    def _par(self, f):
        th = [threading.Thread(target=f, args=(g,)) for g in range(self.P)]
        [t.start() for t in th]; [t.join() for t in th]

    def matvec(self, xs, ys, timing=None, accumulate=False):
        tm = timing if timing is not None else {}
        I = np.int32
        if not accumulate:
            for g, cd in enumerate(self.cards):
                with cp.cuda.Device(cd['dev']):
                    ys[g].fill(0)
        self._sync()
        for c in DI.ORDER:
            pair = DI.SPECTATOR_PAIR[c]; a, b = pair; perm = (a, c, b)
            for k in range(self.nchunks):
                L = self.lay[c, k]
                t = time.time()
                for g, cd in enumerate(self.cards):            # 1. pack (expand) on the home cards
                    with cp.cuda.Device(cd['dev']):
                        pk = L['pack'][g]
                        if pk['n']:
                            d = cd['pack_d'][c, k]
                            cd['ke']((pk['n'],), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['odims'], d['on12'], d['ovoff'], d['ofac'],
                                                          d['oblk'], I(self.B.n12max), xs[g], cd['pack'], I(perm[0]), I(perm[1]), I(perm[2])))
                        cd['yl'].fill(0)
                self._sync()
                for g, cg in enumerate(self.cards):
                    for h, ch in enumerate(self.cards):
                        so, n = L['pack_seg'][g, h]; do, n2 = L['in_seg'][g, h]
                        if n:
                            with cp.cuda.Device(ch['dev']):
                                cp.cuda.runtime.memcpyPeerAsync(ch['xl'].data.ptr + do * 8, ch['dev'], cg['pack'].data.ptr + so * 8,
                                                                cg['dev'], n * 8, ch['stream'].ptr)
                for cd in self.cards:
                    cd['stream'].synchronize()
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
                for h, cd in enumerate(self.cards):            # 3. fold the chunk outputs into partial sums
                    with cp.cuda.Device(cd['dev']):
                        f = L['fold'][h]
                        if f['n']:
                            d = cd['fold_d'][c, k]; tb = cd['tab']
                            cd['kf']((f['n'],), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['optr'], d['odims'], d['on12'], d['ovoff'],
                                                         d['oscale'], d['dsig'], d['dtab'], d['dsrc'], d['dR'], d['dchi'], tb['pinv'],
                                                         tb['psgn'], tb['Rpool'], I(self.B.n12max), cd['yl'], cd['pbuf'], I(0),
                                                         I(perm[0]), I(perm[1]), I(perm[2])))
                self._sync()
                for h, ch in enumerate(self.cards):
                    for g, cg in enumerate(self.cards):
                        so, n = L['pf_seg'][h, g]; do, n2 = L['recv_seg'][h, g]
                        if n:
                            with cp.cuda.Device(cg['dev']):
                                cp.cuda.runtime.memcpyPeerAsync(cg['recv'].data.ptr + do * 8, cg['dev'], ch['pbuf'].data.ptr + so * 8,
                                                                ch['dev'], n * 8, cg['stream'].ptr)
                for cd in self.cards:
                    cd['stream'].synchronize()
                for g, cd in enumerate(self.cards):            # 4. add into the home pieces, one launch per source card
                    with cp.cuda.Device(cd['dev']):
                        for dst, src, ln in cd['recv_d'][c, k]:
                            if len(ln):
                                cd['add']((len(ln),), (256,), (dst, src, ln, cd['recv'], ys[g]))
                self._sync()
                tm['out', c] = tm.get(('out', c), 0.0) + time.time() - t
        return ys

    _AXPBY = cp.ElementwiseKernel('float64 x, float64 a, float64 b', 'float64 y', 'y = a * x + b * y', 'su2dsym_axpby')
    _SCALE = cp.ElementwiseKernel('float64 a', 'float64 y', 'y = a * y', 'su2dsym_scale')

    def _scale(self, a, y):
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                self._SCALE(float(a), y[g][:self.home_n[g]])

    def _axpby(self, a, x, b, y):
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                n = self.home_n[g]
                self._AXPBY(x[g][:n], float(a), float(b), y[g][:n])

    def lanczos2(self, tol=1e-12, maxit=500, seed=7):
        """Two-vector Lanczos from H r (r random: the product is in the symmetric subspace)."""
        r = self.empty()
        for g, cd in enumerate(self.cards):
            with cp.cuda.Device(cd['dev']):
                r[g][:self.home_n[g]] = cp.asarray(np.random.default_rng(seed + g).standard_normal(self.home_n[g]))
        v = self.empty(); self.matvec(r, v); del r
        u = self.empty()
        nrm = np.sqrt(self.dot(v, v)); self._scale(1.0 / nrm, v)
        al, be = [], []; b = 0.0; last = None; t0 = time.time(); tmv = 0.0
        for it in range(maxit):
            if b:
                self._axpby(0.0, v, -b, u)
            t = time.time(); self.matvec(v, u, accumulate=True); tmv += time.time() - t
            a = self.dot(v, u); self._axpby(-a, v, 1.0, u)
            al.append(a); b = np.sqrt(self.dot(u, u)); be.append(b)
            if it >= 3:
                e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
                if last is not None and abs(e - last) < tol:
                    return e, it + 1, time.time() - t0, tmv
                last = e
            self._axpby(0.0, v, 1.0 / b, u)
            v, u = u, v
        return last, maxit, time.time() - t0, tmv


def main():
    a = sys.argv[1:]
    A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
    cards = [int(x) for x in a[7].split(',')]
    nK = int(a[8]) if len(a) > 8 else 1
    ops = a[9].split(',') if len(a) > 9 and a[9] != '-' else None
    check = 'check' in a[10:]
    E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
    K = Pp.zero if Kname == 'G' else next(i for i in range(Pp.nk) if i != Pp.zero and Pp.add[i, i] == Pp.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    ref = x = None
    if check:                       # one-card fused product (su2ed_symfast on the GPU) of a random stored vector
        M1 = SF.SU2SymFast(A1, A2, K, St, irr, part=Pp, AB=AB, ops=ops, backend='gpu', log=lambda *x: None)
        x = np.random.default_rng(3).standard_normal(M1.n)
        ref = cp.asnumpy(M1.matvec(cp.asarray(x)))
        del M1; cp.get_default_memory_pool().free_all_blocks()
    for P in cards:
        M = SU2DistSym(A1, A2, K, St, irr, devices=list(range(P)), chunks=nK, ops=ops, part=Pp, AB=AB)
        rec = dict(N=M.N, S=St, K=Kname, irrep=irr, group=len(M.little), cards=P, chunks=nK, stored=M.n, dim=int(M.dim), setup=M.setup,
                   memory_GB=[{kk: round(v / 1e9, 3) for kk, v in m.items()} for m in M.memory])
        xs = M.scatter(x) if check else M.empty()
        if not check:
            for g, cd in enumerate(M.cards):
                with cp.cuda.Device(cd['dev']):
                    xs[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(g).standard_normal(M.home_n[g]))
        ys = M.empty()
        M.matvec(xs, ys)
        if check:
            y = M.gather(ys); rec['max_rel_diff_vs_one_card'] = float(np.abs(y - ref).max() / np.abs(ref).max())
        best, tmb = np.inf, None
        for _ in range(3):
            t = {}; s = time.time(); M.matvec(xs, ys, timing=t); s = time.time() - s
            if s < best:
                best, tmb = s, t
        rec['product_seconds'] = round(best, 4)
        rec['phases'] = {f'{kk[0]}{kk[1]}': round(v, 4) for kk, v in tmb.items()}
        if 'nolanczos' not in a[10:]:
            e, it, tl, tmv = M.lanczos2()
            rec.update(energy=float(e), steps=it, lanczos_seconds=round(tl, 1), product_seconds_in_lanczos=round(tmv, 1))
        print(json.dumps(rec), flush=True)
        del M, xs, ys
        for g in range(P):
            with cp.cuda.Device(g):
                cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
