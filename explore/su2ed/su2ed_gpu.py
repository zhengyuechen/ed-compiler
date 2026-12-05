#!/usr/bin/env python3
"""SU(2) x momentum ED of the kagome Heisenberg model on one GPU: the product of su2ed_proto as planned
grouped GEMMs.

Layout.  The vector of one total momentum K is a list of blocks X[S1 k1, S2 k2, S3 k3] (C order, axes = parts 0, 1, 2).
For the bond pair (a, b) with spectator c the product needs the parts a and b on the outer axes, so the vector is
copied into the pair layout (a, c, b) (one kernel); then for every momentum transfer q and spin change dSa of part a
    stage 1:  T[Sa ka, c, Sb' kb'] = A[Sa ka <- Sa' ka'] X[Sa' ka', c, Sb' kb']          (one GEMM per block)
    stage 2:  Y[Sa ka, c, Sb kb]  += c_ab(q) W  T[...] A[Sb kb <- Sb' kb']^T             (one GEMM per block and dSb)
with ka = ka' + q, kb = kb' - q.  All GEMMs of one stage go to cublasGemmGroupedBatchedEx in one call; the plan (device
pointer arrays, shapes, coefficients) is built once.  Y is added back into canonical order (one kernel).
"""
import ctypes, itertools, math, os, sys, time
import numpy as np
try:
    import cupy as cp
except ImportError:                     # CPU back end only (su2ed_cpu)
    cp = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S
import grouped_gemm as gg

PAIRS = ((0, 2), (0, 1), (1, 2))            # bond pairs (a, b); layout (a, c, b)

def _relayout_src(fp32):
    T = 'float' if fp32 else 'double'
    return f'typedef {T} T;\n' + r'''
extern "C" __global__ void relayout(const T* __restrict__ src, T* __restrict__ dst, const long long* __restrict__ boff,
                                    const int* __restrict__ dims, const int* __restrict__ cblk, const long long* __restrict__ cstart,
                                    int p0, int p1, int p2, int back, int chunk) {
    // canonical block (m0, m1, m2), C order; layout block with axes (p0, p1, p2) of the parts
    int b = cblk[blockIdx.x];
    long long o = boff[b], s0 = cstart[blockIdx.x];
    int m[3] = {dims[3 * b], dims[3 * b + 1], dims[3 * b + 2]};
    long long n = (long long)m[0] * m[1] * m[2];
    for (long long i = s0 + threadIdx.x; i < s0 + chunk && i < n; i += blockDim.x) {
        int a[3]; long long r = i;
        a[2] = r % m[2]; r /= m[2]; a[1] = r % m[1]; a[0] = (int)(r / m[1]);
        long long j = ((long long)a[p0] * m[p1] + a[p1]) * m[p2] + a[p2];
        if (back) dst[o + i] = (T)((double)dst[o + i] + (double)src[o + j]); else dst[o + j] = src[o + i];
    }
}
'''


def _ptr(a):
    """Address of an array's data: device pointer (CuPy) or host pointer (NumPy, for the CPU back end)."""
    return a.ctypes.data if isinstance(a, np.ndarray) else a.data.ptr


def _unique_rows(A):
    """np.unique(A, axis=0, return_inverse=True) through a lexicographic sort of the columns (float columns compared by
    their bit patterns) instead of np.unique's structured-dtype sort, which took half of the plan time at S >= 2.  The
    order of the unique rows can differ from np.unique's; callers only use them as group keys."""
    A = np.ascontiguousarray(A)
    n = A.shape[0]
    if n == 0:
        return A[:0], np.zeros(0, np.int64)
    if n == 1:
        return A, np.zeros(1, np.int64)
    K = A.view(np.int64) if A.dtype == np.float64 else A.astype(np.int64, copy=False)
    if n == 2:
        if np.array_equal(K[0], K[1]):
            return A[:1], np.zeros(2, np.int64)
        return (A, np.array([0, 1], np.int64)) if tuple(K[0]) <= tuple(K[1]) else (A[[1, 0]], np.array([1, 0], np.int64))
    o = np.lexsort(K.T[::-1])
    Ks = K[o]
    new = np.empty(n, bool); new[0] = True
    new[1:] = (Ks[1:] != Ks[:-1]).any(axis=1)
    inv = np.empty(n, np.int64); inv[o] = np.cumsum(new) - 1
    return A[o[new]], inv


UNIQUE_ROWS = _unique_rows                  # replaceable (tests compare against np.unique)
PACKED = True                               # stage-2 colours as packed records (False: one dict entry per group)


def _split_by(inv, n):
    """Index arrays of the entries of each group 0..n-1 (inv: group of every entry), in entry order: one stable sort
    instead of one scan of all entries per group."""
    if n == 1:
        return [np.arange(len(inv), dtype=np.int64)]
    o = np.argsort(inv, kind='stable')
    return np.split(o, np.cumsum(np.bincount(inv, minlength=n))[:-1])


def _low_mem_mode():
    return os.environ.get('SU2ED_MEM_MODE', 'fast').lower() == 'low' or os.environ.get('SU2ED_LOW_MEM', '0') != '0'


def _tcap_elements(es):
    v = os.environ.get('SU2ED_TCAP_MB')
    if v is not None:
        mb = float(v)
    elif _low_mem_mode():
        mb = 256.0
    else:
        mb = 0.0
    return int(mb * (1 << 20) // es) if mb > 0 else 0


def _greedy_t_slices(sz, cap):
    """Partition block sizes sz into contiguous sub-batches each <= cap (unless a single block exceeds cap)."""
    n = len(sz)
    sub_id = np.empty(n, dtype=np.int64)
    toff = np.empty(n, dtype=np.int64)
    sid, cur, mx = 0, 0, 0
    for i, s in enumerate(sz.tolist()):
        if cur > 0 and cur + s > cap:
            mx = max(mx, cur)
            sid += 1
            cur = 0
        sub_id[i] = sid
        toff[i] = cur
        cur += s
    mx = max(mx, cur)
    return sub_id, toff, mx, sid + 1


class SU2GPU:
    xp = cp                             # array module of the vectors and plan buffers (NumPy in the CPU back end)

    def __init__(self, A1, A2, K=None, J=1.0, log=print, build=True, Stot=0, part=None, owned=None, host=None, plan='fast', alloc=True,
                 q0_diag=False, orient=False, pair_basis=None, fp32=False):
        t0 = time.time()
        self.fp32 = bool(fp32)
        self.vdtype = np.float32 if self.fp32 else np.float64
        self.es = 4 if self.fp32 else 8
        if pair_basis is None:                                # pairs whose stage 2 runs in the pair-coupled basis
            pair_basis = ((0, 2), (1, 2)) if os.environ.get('SU2ED_PAIRB', '1') != '0' else ()   # default on (H100 36d S=1 -35 %)
        self.pair_basis = tuple(tuple(p_) for p_ in pair_basis)
        assert all(p_ in ((0, 2), (1, 2)) for p_ in self.pair_basis), 'pair (0, 1) is already coupled in the storage basis'
        self.q0_diag = q0_diag          # q = 0 terms as a diagonal (host.q0_diag) instead of GEMMs
        self.orient = orient            # per (pair, input block, q) the cheaper order of the two factors (b-first steps)
        self.orient_ratio = float(os.environ.get('SU2ED_ORIENT_RATIO', '0.98'))   # b-first only when it costs < ratio x a-first
        self.host = H = host if host is not None else S.KagomeSU2(A1, A2, K=K, J=J, xp=np, real=True, Stot=Stot, part=part)
        self.owned = owned              # multi-GPU: only these input blocks (stage 1 and the stage-2 GEMMs they feed)
        self.P, self.N, self.dim = H.part, H.N, H.dim
        self.log = log
        P = self.P
        # reduced matrices on the device (C order m(S) x m(S')), per part (the parts may use different multiplet bases,
        # su2ed_adapt); parts that share a host matrix share the device copy
        dev = {}
        Ah = getattr(H, 'Apart', None) or [P.A, P.A, P.A]
        self.Adev = [{} for _ in range(3)]
        for pa in range(3):
            for key, v in Ah[pa].items():
                if id(v) not in dev:
                    dev[id(v)] = self.xp.asarray(np.ascontiguousarray(v), dtype=self.vdtype)
                self.Adev[pa][key] = dev[id(v)]
        nb = len(H.blocks)
        self.boff = np.array([o for _, _, o in H.blocks], np.int64)
        self.bdims = np.array([sh for _, sh, _ in H.blocks], np.int32)
        self.chunk = 4096
        self.h_cblk = self.h_cstart = None
        if alloc:
            self._init_relayout()
        self.log(f'su2ed: kagome {self.N}, S = {Stot}, K = {P.ks[H.K]}, blocks {nb}, dim {self.dim:,} ({self.dim * self.es / 2**30:.2f} GiB per vector); '
                 f'part: n = {P.n}, m(S) = {dict(P.m)}; host set-up {time.time() - t0:.1f} s')
        if alloc:                                         # alloc=False: the caller (su2ed_dist) sets xl, yl and boff
            self.xl = self.xp.zeros(self.dim, self.vdtype)      # pair layout of x
            self.yl = self.xp.zeros(self.dim, self.vdtype)      # pair layout of the product
        if build:
            self._plan_fast() if plan == 'fast' else self._plan()

    def _init_relayout(self):
        """Build chunk tables (and GPU copies) for _relayout / _diag_add; skipped when alloc=False unless called."""
        if self.h_cblk is not None:
            return
        chunk = self.chunk
        ns = self.bdims.astype(np.int64).prod(axis=1)
        nt = (ns + chunk - 1) // chunk
        self.h_cblk = np.repeat(np.arange(len(ns), dtype=np.int32), nt)
        starts = np.repeat(np.cumsum(nt) - nt, nt)
        self.h_cstart = (np.arange(len(self.h_cblk), dtype=np.int64) - starts) * chunk
        if self.xp is cp:
            self.d_boff, self.d_dims = cp.asarray(self.boff), cp.asarray(self.bdims.ravel())
            self.d_cblk, self.d_cstart = cp.asarray(self.h_cblk), cp.asarray(self.h_cstart)
            self._k = cp.RawModule(code=_relayout_src(self.fp32)).get_function('relayout')

    # ------------------------------------------------------------------ layouts
    def _relayout(self, src, dst, pair, back):
        if self.h_cblk is None:
            self._init_relayout()
        a, b = pair; c = 3 - a - b
        perm = (a, c, b)
        cb, cs = self.d_cblk, self.d_cstart
        if not back and self.owned is not None:          # inputs: only the owned blocks are read by stage 1
            if getattr(self, '_in_src', None) is not self.owned:
                self._in_src = self.owned
                keep = np.isin(self.h_cblk, np.array(sorted(self.owned), np.int32))
                self._d_in = (cp.asarray(self.h_cblk[keep]), cp.asarray(self.h_cstart[keep]))
            cb, cs = self._d_in
        self._k((len(cb),), (256,), (src, dst, self.d_boff, self.d_dims, cb, cs,
                                               np.int32(perm[0]), np.int32(perm[1]), np.int32(perm[2]), np.int32(back), np.int32(self.chunk)))

    # ------------------------------------------------------------------ pair-coupled bases
    MIX_CHUNK = 8192

    def _pair_families(self, T, Kk, T12, tval, enc):
        """Sibling families (blocks with the same (t, k) of all three parts, every allowed t12; slot = position by t12) and,
        per (pair, spin triple), the orthogonal R whose rows are the eigenvectors of the pair's own dS = 0 coefficient
        matrix over the allowed t12: the pair-coupled basis.  W(pair, spins_out, spins_in) = R_o W R_i^T, with W the
        storage-basis coefficients; any orthogonal R gives the same product, the eigenvectors make W' diagonal in the pair
        spin.  Builds the mixing tables of every pair in self.pair_basis ('in': the families of the inputs, 'out': all)."""
        if getattr(self, '_pb', None) is not None:
            self._own_mix_tables()
            return self._pb
        H = self.host; nb = len(T); tS = H.tS
        fkey = enc(T[:, 0], Kk[:, 0], T[:, 1], Kk[:, 1], T[:, 2], Kk[:, 2], np.full(nb, -4))
        o = np.lexsort((T12, fkey)); fs = fkey[o]
        new = np.r_[True, fs[1:] != fs[:-1]]
        fid = np.cumsum(new) - 1
        fam = np.empty(nb, np.int64); fam[o] = fid
        fstart = np.flatnonzero(new); fcount = np.diff(np.r_[fstart, nb])
        slot = np.empty(nb, np.int64); slot[o] = np.arange(nb) - fstart[fid]
        fk = fs[new]

        def famof(kq):
            pos = np.clip(np.searchsorted(fk, kq), 0, len(fk) - 1)
            return np.where(fk[pos] == kq, pos, -1)

        def allowed(sp):
            t0, t1, t2 = sp
            return [t for t in range(abs(t0 - t1), t0 + t1 + 1, 2) if abs(t - t2) <= tS <= t + t2]
        Rc, Wc = {}, {}

        def Rm(pair, sp):
            key = (pair,) + sp
            if key not in Rc:
                s12 = allowed(sp)
                W0 = np.array([[S.wcoup(pair, sp + (x,), sp + (y,), tS) for y in s12] for x in s12], float).reshape(len(s12), len(s12))
                assert np.abs(W0 - W0.T).max() < 1e-12, 'dS = 0 coefficient matrix not symmetric'
                Rc[key] = np.ascontiguousarray(np.linalg.eigh(W0)[1].T)
            return Rc[key]

        def Wm(pair, spo, spi):
            key = (pair,) + spo + spi
            if key not in Wc:
                so, si = allowed(spo), allowed(spi)
                W = np.array([[S.wcoup(pair, spo + (x,), spi + (y,), tS) for y in si] for x in so], float).reshape(len(so), len(si))
                Wp = Rm(pair, spo) @ W @ Rm(pair, spi).T
                Wp[np.abs(Wp) < 1e-13] = 0.0
                Wc[key] = Wp
            return Wc[key]
        # every family holds exactly the allowed t12 of its spin triple, in the order of R's columns
        spf = tval[T[o[fstart]]]
        us, inv = np.unique(spf, axis=0, return_inverse=True); inv = inv.ravel()
        for u_, sp in enumerate(us):
            al = np.array(allowed(tuple(int(z) for z in sp)), np.int64)
            fsel = np.flatnonzero(inv == u_)
            assert np.all(fcount[fsel] == len(al)), 'a family misses an allowed t12'
            got = T12[o[fstart[fsel][:, None] + np.arange(len(al))[None, :]]]
            assert np.array_equal(got, np.broadcast_to(al, got.shape)), 'sibling order differs from the allowed t12'
        self._pb = dict(famof=famof, slot=slot, sib=o, fstart=fstart, fcount=fcount, W=Wm, R=Rm, Wc=Wc, fam=fam, spf=spf,
                        bsize=self.bdims.astype(np.int64).prod(axis=1))
        self._own_mix_tables()
        return self._pb

    def _own_mix_tables(self):
        """Mixing tables of a single engine (inputs and outputs in the pair layouts at the block offsets self.boff).  Engines
        with separate input offsets (multi-GPU chunks) build theirs with mix_tables per chunk."""
        if getattr(self, 'boff_in', None) is not None or getattr(self, '_mixtab', None) is not None:
            return
        nb = len(self._pb['fam'])
        ins = np.arange(nb) if self.owned is None else np.array(sorted(self.owned), np.int64)
        self._mixtab = self.mix_tables(ins, self.boff, np.arange(nb), self.boff)
        self._mixdev = {}

    def mix_tables(self, in_blocks, in_off, out_blocks, out_off, pairs=None, sides_sel=('in', 'out')):
        """Pair-basis mixing tables {(pair, 'in'|'out'): arrays} for the input blocks at element offsets in_off[block] and
        the output blocks at out_off[block]; both block sets must hold whole sibling families (asserted)."""
        pb = self._pb; fam, fstart, fcount, o, spf, bsize = pb['fam'], pb['fstart'], pb['fcount'], pb['sib'], pb['spf'], pb['bsize']
        nf = len(fstart)
        sides = {}
        for side, blocks, off in (('in', in_blocks, in_off), ('out', out_blocks, out_off)):
            if side not in sides_sel:
                continue
            blocks = np.asarray(blocks, np.int64)
            if len(blocks) == 0:
                fl = np.zeros(0, np.int64)
            elif len(blocks) * 4 < nf:
                uf, cnt = np.unique(fam[blocks], return_counts=True)
                keep = fcount[uf] > 1
                assert np.all(cnt[keep] == fcount[uf[keep]]), f'{side} blocks must hold whole sibling families'
                fl = uf[keep]
            else:
                cnt = np.bincount(fam[blocks], minlength=nf)
                fl = np.flatnonzero((fcount > 1) & (cnt > 0))
                assert np.all(cnt[fl] == fcount[fl]), f'{side} blocks must hold whole sibling families'
            sides[side] = (fl, np.asarray(off, np.int64))
        tabs = {}
        for pair in (self.pair_basis if pairs is None else pairs):
            Rpool, Roff = [], {}
            for side, (fl, off) in sides.items():
                fn = fcount[fl].astype(np.int32)
                fsib = (np.cumsum(fcount[fl]) - fcount[fl]).astype(np.int64)
                soff = off[o[np.concatenate([np.arange(fstart[f_], fstart[f_] + fcount[f_]) for f_ in fl])]] if len(fl) else np.zeros(0, np.int64)
                fR = np.zeros(len(fl), np.int64)
                for i_, f_ in enumerate(fl):
                    sp = tuple(int(z) for z in spf[f_])
                    if sp not in Roff:
                        Roff[sp] = sum(len(r_) for r_ in Rpool); Rpool.append(pb['R'](pair, sp).ravel())
                    fR[i_] = Roff[sp]
                sz = bsize[o[fstart[fl]]]
                nt_ = (sz + self.MIX_CHUNK - 1) // self.MIX_CHUNK
                tf = np.repeat(np.arange(len(fl)), nt_)
                tp = (np.arange(len(tf)) - np.repeat(np.cumsum(nt_) - nt_, nt_)) * self.MIX_CHUNK
                tl = np.minimum(self.MIX_CHUNK, np.repeat(sz, nt_) - tp)
                assert len(fn) == 0 or fn.max() <= 16
                tabs[pair, side] = dict(ntask=len(tf), tf=tf.astype(np.int64), tp=tp.astype(np.int64), tl=tl.astype(np.int64),
                                        fn=fn, fsib=fsib, fR=fR, soff=np.asarray(soff, np.int64))
            Rp = np.concatenate(Rpool) if Rpool else np.zeros(1)
            for side in sides:
                tabs[pair, side]['Rp'] = Rp
        return tabs

    def mix_device(self, tabs):
        """Device copies of mix_tables output (current device)."""
        return {key: dict(ntask=tb['ntask'], **{k_: cp.asarray(v_) for k_, v_ in tb.items() if k_ != 'ntask'}) for key, tb in tabs.items()}

    def mix_run(self, dtabs, pair, v, back):
        """Apply one side of device mixing tables (mix_device) in place on v (GPU)."""
        d = dtabs.get((pair, 'out' if back else 'in'))
        if d is None or not d['ntask']:
            return
        if getattr(self, '_mixk', None) is None:
            T = 'float' if self.fp32 else 'double'
            src = f'typedef {T} VT;\n' + self._MIX
            self._mixk = cp.RawModule(code=src).get_function('mix')
        self._mixk((d['ntask'],), (256,), (d['tf'], d['tp'], d['tl'], d['fn'], d['fsib'], d['fR'], d['soff'], d['Rp'], v, np.int32(back)))

    _MIX = r'''
    extern "C" __global__ void mix(const long long* tf, const long long* tp, const long long* tl, const int* fn, const long long* fsib,
                                   const long long* fR, const long long* soff, const double* Rp, VT* x, int trans) {
        long long t = blockIdx.x; long long f = tf[t], p0 = tp[t], len = tl[t];
        int n = fn[f]; const double* R = Rp + fR[f]; const long long* so = soff + fsib[f];
        double v[16], w[16];
        for (long long p = threadIdx.x; p < len; p += blockDim.x) {
            for (int i = 0; i < n; i++) v[i] = (double)x[so[i] + p0 + p];
            for (int j = 0; j < n; j++) { double s = 0.0; for (int i = 0; i < n; i++) s += (trans ? R[i * n + j] : R[j * n + i]) * v[i]; w[j] = s; }
            for (int j = 0; j < n; j++) x[so[j] + p0 + p] = (VT)w[j];
        }
    }'''

    def _mix(self, pair, v, back):
        """In place: inputs (back = 0) X'_j = sum_i R[j, i] X_i over the siblings of every input family; outputs
        (back = 1) Y_i = sum_j R[j, i] Y'_j over every family."""
        if pair not in self.pair_basis:
            return
        side = 'out' if back else 'in'
        tb = self._mixtab[pair, side]
        if not tb['ntask']:
            return
        if (pair, side) not in self._mixdev:
            if getattr(self, '_mixk', None) is None:
                T = 'float' if self.fp32 else 'double'
                self._mixk = cp.RawModule(code=f'typedef {T} VT;\n' + self._MIX).get_function('mix')
            self._mixdev[pair, side] = {k_: cp.asarray(v_) for k_, v_ in tb.items() if k_ != 'ntask'}
        d = self._mixdev[pair, side]
        self._mixk((tb['ntask'],), (256,), (d['tf'], d['tp'], d['tl'], d['fn'], d['fsib'], d['fR'], d['soff'], d['Rp'], v, np.int32(back)))

    # ------------------------------------------------------------------ plan
    def _plan(self):
        t0 = time.time()
        H, P = self.host, self.P
        lab_of = [lab for lab, _, _ in H.blocks]
        index = H.index
        ptr = _ptr
        es = self.es
        self.calls = []                 # list of (stage1 groups, [stage2 groups ...], Tsize)
        Tmax = 0
        for pair in PAIRS:
            a, b = pair; c = 3 - a - b
            cq = H.coef.get(pair)
            for q in range(P.nk):
                if cq is None or abs(cq[q]) < 1e-14:
                    continue
                for dSa in (-2, 0, 2):
                    # stage 1: one GEMM per input block with a nonzero A block; T laid out block after block
                    tblocks, To = [], 0
                    for bi, lab in enumerate(lab_of):
                        if self.owned is not None and bi not in self.owned:
                            continue
                        (tap, kap), (tc, kc), (tbp, kbp) = lab[a], lab[c], lab[b]
                        ta, ka = tap + dSa, P.add[kap, q]
                        if (ta, tap) not in self.Adev[a]:
                            continue
                        sa, sap = P.kslice[ta][ka], P.kslice[tap][kap]
                        mo, mi = sa.stop - sa.start, sap.stop - sap.start
                        if mo == 0:
                            continue
                        mc = P.kslice[tc][kc].stop - P.kslice[tc][kc].start
                        mb = P.kslice[tbp][kbp].stop - P.kslice[tbp][kbp].start
                        tblocks.append((bi, ta, ka, To, (mo, mc, mb)))
                        To += mo * mc * mb
                    if not tblocks:
                        continue
                    Tmax = max(Tmax, To)
                    s1g = self._split_ld(tblocks, lab_of, pair)
                    # stage 2: for every dSb, GEMM into the output block, alpha = c(q) W.  Several inputs reach one output block
                    # (dSb and the intermediate spin of the input), so the GEMMs are split into colours: within one
                    # grouped call every output block appears at most once (the GEMMs of one call run concurrently).
                    s2all, seen = [], {}
                    for dSb in (-2, 0, 2):
                        for (bi, ta, ka, To_, (mo, mc, mb)) in tblocks:
                            lab = lab_of[bi]
                            (tap, kap), (tc, kc), (tbp, kbp) = lab[a], lab[c], lab[b]
                            tb, kb = tbp + dSb, P.add[kbp, P.neg[q]]
                            if (tb, tbp) not in self.Adev[b]:
                                continue
                            tS = [0, 0, 0]; tS[a], tS[b], tS[c] = ta, tb, tc
                            tSp = [0, 0, 0]; tSp[a], tSp[b], tSp[c] = tap, tbp, tc
                            out = [None, None, None]; out[a] = (ta, ka); out[b] = (tb, kb); out[c] = (tc, kc)
                            ct = None
                            for t12 in S.couplings(*tS, H.tS):
                                bo = index.get(tuple(out) + (t12,))
                                if bo is None:
                                    continue
                                w = S.wcoup(pair, tuple(tS) + (t12,), tuple(tSp) + (lab[3],), H.tS)
                                if abs(w) < 1e-14:
                                    continue
                                if ct is None:
                                    ct = H.cterm(pair, q, kap, kbp)
                                alpha = ct * w
                                sb, sbp = P.kslice[tb][kb], P.kslice[tbp][kbp]
                                mbo = sb.stop - sb.start
                                Bm = self.Adev[b][tb, tbp]
                                # Z^T (mbo x mo mc) = Bsub (mbo x mb) @ T^T (mb x mo mc); Bsub row-major in Bm (ld m(Sb')) -> op T
                                key = (mbo, mo * mc, mb, P.m[tbp], alpha)
                                col = seen.get(bo, 0); seen[bo] = col + 1
                                while len(s2all) <= col:
                                    s2all.append({})
                                g = s2all[col].setdefault(key, ([], [], []))
                                g[0].append(ptr(Bm) + (sb.start * P.m[tbp] + sbp.start) * es)
                                g[1].append(To_)
                                g[2].append(ptr(self.yl) + int(self.boff[bo]) * es)
                    self.calls.append((pair, s1g, s2all))
        self._finalize(Tmax, t0)

    def _prepare(self, groups):
        """Grouped-GEMM call of one stage (device pointer arrays for cuBLAS; the CPU back end overrides this)."""
        if self.fp32:
            return gg.prepare(groups, gg.CUDA_R_32F, gg.CUBLAS_COMPUTE_32F)
        return gg.prepare(groups, gg.CUDA_R_64F)

    def _prepare_packed(self, s2, Tp, es, yl_off=0):
        """Stage-2 call of one colour from its packed record (C += alpha A^T T, A^T from the reduced matrix)."""
        K = s2['keys']; mbo, n, kk, ld = (K[:, i].astype(np.int64) for i in range(4))
        dt, ct = (gg.CUDA_R_32F, gg.CUBLAS_COMPUTE_32F) if self.fp32 else (gg.CUDA_R_64F, gg.CUBLAS_COMPUTE_64F)
        return gg.prepare_arrays(1, 0, mbo, n, kk, ld, kk, mbo, K[:, 4], 1.0, s2['sizes'], np.asarray(s2['A'], np.int64),
                                 np.asarray(s2['B'], np.int64) * es + Tp, np.asarray(s2['C'], np.int64) + yl_off, dt, ct)

    def _step_batch_calls(self, Tmax):
        """Pack consecutive steps of the same pair into Tmax without changing T allocation, merging stage-1 groups and
        re-colouring stage-2 GEMMs across the batch."""
        max_gemms = int(os.environ.get('SU2ED_STEP_BATCH_GEMMS', '250000'))
        batched = []
        i = 0
        nc = len(self.calls)
        while i < nc:
            pair, s1g, s2all = self.calls[i]
            if (not s1g or not s2all or any(s2.get('generic') or not s2.get('packed') for s2 in s2all)):
                batched.append((pair, s1g, s2all))
                i += 1
                continue
            def step_tneed(sg1):
                return max((int(np.asarray(g['C'], np.int64).max()) + int(g['m']) * int(g['n'])) for g in sg1)
            def step_s2cnt(sa2):
                return sum(int(len(s2['A'])) for s2 in sa2)

            t_cur = step_tneed(s1g)
            g_cur = step_s2cnt(s2all)
            batch_idx = [(i, 0)]
            j = i + 1
            while j < nc:
                p2, s1_2, s2_2 = self.calls[j]
                if p2 != pair or not s1_2 or not s2_2 or any(s2.get('generic') or not s2.get('packed') for s2 in s2_2):
                    break
                tn2 = step_tneed(s1_2)
                gn2 = step_s2cnt(s2_2)
                if t_cur + tn2 > Tmax or g_cur + gn2 > max_gemms:
                    break
                batch_idx.append((j, t_cur))
                t_cur += tn2
                g_cur += gn2
                j += 1

            if len(batch_idx) == 1:
                batched.append((pair, s1g, s2all))
                i = j
                continue

            # Merge stage-1 groups by (m, n, k, lda, ldb, ldc, alpha, beta, ta, tb)
            s1_map = {}
            s2_keys_l, s2_sz_l, s2_A_l, s2_B_l, s2_C_l = [], [], [], [], []
            for idx_step, t_off in batch_idx:
                _, sg1, sa2 = self.calls[idx_step]
                for g in sg1:
                    gk = (g['m'], g['n'], g['k'], g['lda'], g['ldb'], g['ldc'], float(g['alpha']), float(g['beta']), g['ta'], g['tb'])
                    ent = s1_map.setdefault(gk, ([], [], []))
                    ent[0].append(np.asarray(g['A'], np.int64))
                    ent[1].append(np.asarray(g['B'], np.int64))
                    ent[2].append(np.asarray(g['C'], np.int64) + t_off)
                for s2 in sa2:
                    if len(s2['A']):
                        s2_keys_l.append(s2['keys'])
                        s2_sz_l.append(s2['sizes'])
                        s2_A_l.append(np.asarray(s2['A'], np.int64))
                        s2_B_l.append(np.asarray(s2['B'], np.int64) + t_off)
                        s2_C_l.append(np.asarray(s2['C'], np.int64))

            merged_s1 = []
            for gk, (As, Bs, Cs) in s1_map.items():
                merged_s1.append(dict(
                    m=gk[0], n=gk[1], k=gk[2], lda=gk[3], ldb=gk[4], ldc=gk[5],
                    alpha=gk[6], beta=gk[7], ta=gk[8], tb=gk[9],
                    A=np.concatenate(As), B=np.concatenate(Bs), C=np.concatenate(Cs),
                ))

            # Expand per-GEMM keys, re-colour by C pointer so no two GEMMs in one colour share a C block
            K_all = np.vstack(s2_keys_l)
            sz_all = np.concatenate(s2_sz_l)
            K_exp = np.repeat(K_all, sz_all, axis=0)
            A_all = np.concatenate(s2_A_l)
            B_all = np.concatenate(s2_B_l)
            C_all = np.concatenate(s2_C_l)

            so = np.argsort(C_all, kind='stable')
            Cs = C_all[so]
            first = np.r_[True, Cs[1:] != Cs[:-1]]
            col_s = np.arange(len(Cs)) - np.maximum.accumulate(np.where(first, np.arange(len(Cs)), 0))
            col = np.empty(len(C_all), np.int64)
            col[so] = col_s
            ncol = int(col.max()) + 1
            merged_s2 = []
            for m_idx in _split_by(col, ncol):
                km = K_exp[m_idx]
                u2, inv2 = UNIQUE_ROWS(km)
                oo2 = np.argsort(inv2, kind='stable')
                merged_s2.append(dict(
                    packed=True, keys=u2, sizes=np.bincount(inv2, minlength=len(u2)),
                    A=A_all[m_idx][oo2], B=B_all[m_idx][oo2], C=C_all[m_idx][oo2],
                ))
            batched.append((pair, merged_s1, merged_s2))
            i = j
        return batched

    def _finalize_kmerge(self, Tmax, t0, Tp, xl_off, yl_off, use_s1_mma, allow_first_beta0):
        """Pack consecutive steps of the same pair into Tmax (using bipartite connected components for Level-B
        Window-1 K-merge when enabled) and build SM90 Stage-2 / optional Stage-1 plans without extra T memory."""
        import su2ed_kernels as SK
        es = self.es
        has_generic = any(s2.get('generic') for _, _, s2all in self.calls for s2 in s2all)
        first_beta0 = (allow_first_beta0 and not has_generic and self.owned is None and xl_off == 0 and yl_off == 0
                       and os.environ.get('SU2ED_FIRST_BETA0', '1') != '0')
        use_cc = os.environ.get('SU2ED_CC_KMERGE', '1') != '0'
        Tcap = max(int(self.T.size), int(Tmax))
        seen_C_by_pair = {}
        self.exe = []
        nmm = [0, 0]

        def emit_s1_c1(s1_map):
            if use_s1_mma and all(gk[6] == 1.0 and gk[7] == 0.0 and gk[8] == 0 and gk[9] == 0 and gk[3] == gk[0] and gk[5] == gk[0] for gk in s1_map):
                s1_m, s1_n, s1_k, s1_lda, s1_ldb, s1_ldc, s1_A, s1_B, s1_C = [], [], [], [], [], [], [], [], []
                c1_m, c1_n, c1_k, c1_sz = [], [], [], []
                for gk, (As, Bs, Cs) in s1_map.items():
                    Aa = np.concatenate(As); cnt = len(Aa)
                    c1_m.append(int(gk[0])); c1_n.append(int(gk[1])); c1_k.append(int(gk[2])); c1_sz.append(int(cnt))
                    s1_m.append(np.full(cnt, gk[0], np.int32)); s1_n.append(np.full(cnt, gk[1], np.int32))
                    s1_k.append(np.full(cnt, gk[2], np.int32)); s1_lda.append(np.full(cnt, gk[3], np.int32))
                    s1_ldb.append(np.full(cnt, gk[4], np.int32)); s1_ldc.append(np.full(cnt, gk[5], np.int32))
                    s1_A.append(Aa); s1_B.append(np.concatenate(Bs)); s1_C.append(np.concatenate(Cs))
                cnt1 = int(sum(len(a) for a in s1_A))
                nmm[0] += cnt1
                s1m = SK.build_stage1_mma_plan(
                    np.concatenate(s1_m), np.concatenate(s1_n), np.concatenate(s1_k),
                    np.concatenate(s1_lda), np.concatenate(s1_ldb), np.concatenate(s1_ldc),
                    np.concatenate(s1_A), np.concatenate(s1_B), np.concatenate(s1_C),
                )
                return dict(G=len(c1_sz), m=c1_m, n=c1_n, k=c1_k, size=c1_sz, count=cnt1, _s1mma=s1m)
            g1 = []
            for gk, (As, Bs, Cs) in s1_map.items():
                Aa = np.concatenate(As); nmm[0] += len(Aa)
                g1.append(dict(m=gk[0], n=gk[1], k=gk[2], lda=gk[3], ldb=gk[4], ldc=gk[5],
                               alpha=gk[6], beta=gk[7], ta=gk[8], tb=gk[9],
                               A=Aa, B=np.concatenate(Bs), C=np.concatenate(Cs)))
            return self._prepare(g1)

        def emit_s2_c2(pair, K_all, sz_all, A_all, B_all, C_all):
            if len(A_all) == 0:
                return []
            K_exp = np.repeat(K_all, sz_all, axis=0)
            cnt2 = int(len(A_all))
            nmm[1] += cnt2
            seen_C = seen_C_by_pair.setdefault(pair, set()) if first_beta0 else None
            km = SK.build_kmerge_plan(
                K_exp[:, 0].astype(np.int32), K_exp[:, 1].astype(np.int32),
                K_exp[:, 2].astype(np.int32), K_exp[:, 3].astype(np.int32),
                K_exp[:, 4], A_all, B_all, C_all,
                seen_C=seen_C, first_beta0=first_beta0,
            )
            return [dict(G=len(sz_all), m=K_all[:, 0].astype(np.int64).tolist(),
                         n=K_all[:, 1].astype(np.int64).tolist(), k=K_all[:, 2].astype(np.int64).tolist(),
                         size=sz_all.astype(np.int64).tolist(), count=cnt2, _kmerge=km)]

        def emit_step_order(pair, start_idx, end_idx):
            def step_tneed(sg1):
                return max((int(np.asarray(g['C'], np.int64).max()) + int(g['m']) * int(g['n'])) for g in sg1)
            idx = start_idx
            while idx < end_idx:
                t_cur = step_tneed(self.calls[idx][1])
                batch_idx = [(idx, 0)]
                k = idx + 1
                while k < end_idx:
                    tn2 = step_tneed(self.calls[k][1])
                    if t_cur + tn2 > Tcap:
                        break
                    batch_idx.append((k, t_cur))
                    t_cur += tn2
                    k += 1
                s1_map = {}
                s2_keys_l, s2_sz_l, s2_A_l, s2_B_l, s2_C_l = [], [], [], [], []
                for idx_step, t_off in batch_idx:
                    _, sg1, sa2 = self.calls[idx_step]
                    for g in sg1:
                        gk = (g['m'], g['n'], g['k'], g['lda'], g['ldb'], g['ldc'], float(g['alpha']), float(g['beta']), g['ta'], g['tb'])
                        ent = s1_map.setdefault(gk, ([], [], []))
                        ent[0].append(np.asarray(g['A'], np.int64) + (xl_off if g['ta'] == 0 else 0))
                        ent[1].append(np.asarray(g['B'], np.int64) + (xl_off if g['ta'] == 1 else 0))
                        ent[2].append((np.asarray(g['C'], np.int64) + t_off) * es + Tp)
                    for s2 in sa2:
                        if len(s2['A']):
                            s2_keys_l.append(s2['keys']); s2_sz_l.append(s2['sizes'])
                            s2_A_l.append(np.asarray(s2['A'], np.int64))
                            s2_B_l.append((np.asarray(s2['B'], np.int64) + t_off) * es + Tp)
                            s2_C_l.append(np.asarray(s2['C'], np.int64) + yl_off)
                c1 = emit_s1_c1(s1_map)
                c2 = emit_s2_c2(pair, np.vstack(s2_keys_l), np.concatenate(s2_sz_l),
                                np.concatenate(s2_A_l), np.concatenate(s2_B_l), np.concatenate(s2_C_l)) if s2_A_l else []
                self.exe.append((pair, c1, c2))
                idx = k

        def emit_cc_run(pair, start_idx, end_idx):
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            # Collect all Stage-1 GEMMs and Stage-2 edges across steps [start_idx, end_idx)
            step_base = np.zeros(end_idx - start_idx + 1, dtype=np.int64)
            s1_gkeys, s1_keys_l, s1_sz_l, s1_A_l, s1_B_l, s1_gkid_l = [], [], [], [], [], []
            gk_to_id = {}
            for si, idx_step in enumerate(range(start_idx, end_idx)):
                _, sg1, _ = self.calls[idx_step]
                max_t = 0
                for g in sg1:
                    gk = (g['m'], g['n'], g['k'], g['lda'], g['ldb'], g['ldc'], float(g['alpha']), float(g['beta']), g['ta'], g['tb'])
                    gkid = gk_to_id.get(gk)
                    if gkid is None:
                        gkid = len(s1_gkeys); gk_to_id[gk] = gkid; s1_gkeys.append(gk)
                    C_off = np.asarray(g['C'], np.int64)
                    sz_g = int(g['m']) * int(g['n'])
                    max_t = max(max_t, int(C_off.max()) + sz_g)
                    cnt = len(C_off)
                    s1_keys_l.append(step_base[si] + C_off)
                    s1_sz_l.append(np.full(cnt, sz_g, np.int64))
                    s1_gkid_l.append(np.full(cnt, gkid, np.int32))
                    s1_A_l.append(np.asarray(g['A'], np.int64) + (xl_off if g['ta'] == 0 else 0))
                    s1_B_l.append(np.asarray(g['B'], np.int64) + (xl_off if g['ta'] == 1 else 0))
                step_base[si + 1] = step_base[si] + max_t

            u_key_all = np.concatenate(s1_keys_l)
            u_ord = np.argsort(u_key_all)
            u_keys = u_key_all[u_ord]
            u_sz = np.concatenate(s1_sz_l)[u_ord]
            u_gkid = np.concatenate(s1_gkid_l)[u_ord]
            u_A = np.concatenate(s1_A_l)[u_ord]
            u_B = np.concatenate(s1_B_l)[u_ord]
            nu = len(u_keys)

            e_key_l, e_K_l, e_A_l, e_C_l = [], [], [], []
            for si, idx_step in enumerate(range(start_idx, end_idx)):
                _, _, sa2 = self.calls[idx_step]
                base_s = step_base[si]
                for s2 in sa2:
                    if len(s2['A']):
                        e_key_l.append(base_s + np.asarray(s2['B'], np.int64))
                        e_K_l.append(np.repeat(s2['keys'], s2['sizes'], axis=0))
                        e_A_l.append(np.asarray(s2['A'], np.int64))
                        e_C_l.append(np.asarray(s2['C'], np.int64) + yl_off)
            if not e_key_l:
                return
            e_key = np.concatenate(e_key_l)
            eu = np.searchsorted(u_keys, e_key)
            assert np.all(u_keys[eu] == e_key)
            e_K = np.vstack(e_K_l)
            e_A = np.concatenate(e_A_l)
            e_C = np.concatenate(e_C_l)

            used = np.zeros(nu, dtype=bool); used[eu] = True
            u_sz_used = np.where(used, u_sz, 0)
            _, ec = np.unique(e_C, return_inverse=True)
            nc_v = int(ec.max()) + 1
            adj = coo_matrix((np.ones(len(eu), dtype=np.int8), (eu, nu + ec)), shape=(nu + nc_v, nu + nc_v))
            ncomp, labels = connected_components(adj, directed=False)
            comp_T = np.bincount(labels[:nu], weights=u_sz_used, minlength=ncomp).astype(np.int64)
            if int(comp_T.max()) > Tcap:
                emit_step_order(pair, start_idx, end_idx)
                return

            comp_slice = np.full(ncomp, -1, dtype=np.int32)
            cur_T, sl_id = 0, 0
            for cid in np.flatnonzero(comp_T > 0).tolist():
                ct = int(comp_T[cid])
                if cur_T + ct > Tcap and cur_T > 0:
                    sl_id += 1; cur_T = ct
                else:
                    cur_T += ct
                comp_slice[cid] = sl_id
            n_slices = sl_id + 1

            u_sl = np.where(used, comp_slice[labels[:nu]], -1)
            e_sl = comp_slice[labels[eu]]
            u_keep = np.flatnonzero(u_sl >= 0)
            u_sl_k = u_sl[u_keep]
            uo = np.argsort(u_sl_k, kind='stable')
            u_sorted = u_keep[uo]
            u_bounds = np.searchsorted(u_sl_k[uo], np.arange(n_slices + 1))

            eo = np.argsort(e_sl, kind='stable')
            e_sl_s = e_sl[eo]
            e_bounds = np.searchsorted(e_sl_s, np.arange(n_slices + 1))

            u_new_off = np.empty(nu, dtype=np.int64)
            for s_i in range(n_slices):
                u_idx = u_sorted[u_bounds[s_i]:u_bounds[s_i + 1]]
                sz_sl = u_sz[u_idx]
                new_off = np.concatenate([[0], np.cumsum(sz_sl[:-1])]) if len(sz_sl) else np.zeros(0, np.int64)
                u_new_off[u_idx] = new_off

                s1_map = {}
                gk_sl = u_gkid[u_idx]
                gko = np.argsort(gk_sl, kind='stable')
                gk_s = gk_sl[gko]
                u_g = u_idx[gko]
                C_g = new_off[gko] * es + Tp
                st_g = np.flatnonzero(np.r_[True, gk_s[1:] != gk_s[:-1]])
                en_g = np.r_[st_g[1:], len(gk_s)]
                for g_i, a0, a1 in zip(gk_s[st_g].tolist(), st_g.tolist(), en_g.tolist()):
                    sel_u = u_g[a0:a1]
                    s1_map[s1_gkeys[g_i]] = ([u_A[sel_u]], [u_B[sel_u]], [C_g[a0:a1]])
                c1 = emit_s1_c1(s1_map)

                e_idx = eo[e_bounds[s_i]:e_bounds[s_i + 1]]
                c2 = []
                if len(e_idx):
                    K_sl = e_K[e_idx]
                    u_k, inv_k = UNIQUE_ROWS(K_sl)
                    oo_k = np.argsort(inv_k, kind='stable')
                    e_ord = e_idx[oo_k]
                    c2 = emit_s2_c2(pair, u_k, np.bincount(inv_k, minlength=len(u_k)),
                                    e_A[e_ord], u_new_off[eu[e_ord]] * es + Tp, e_C[e_ord])
                self.exe.append((pair, c1, c2))

        i = 0
        nc = len(self.calls)
        while i < nc:
            pair, s1g, s2all = self.calls[i]
            if not s1g or any(s2.get('generic') or not s2.get('packed') for s2 in s2all):
                # Fallback for non-packed / generic (orient=True) steps
                g1 = []
                for g in s1g:
                    g = dict(g)
                    g['C'] = np.asarray(g['C'], np.int64) * es + Tp
                    g['A'] = np.asarray(g['A'], np.int64) + (xl_off if g['ta'] == 0 else 0)
                    g['B'] = np.asarray(g['B'], np.int64) + (xl_off if g['ta'] == 1 else 0)
                    g1.append(g); nmm[0] += len(g['A'])
                c2 = []
                for s2 in s2all:
                    if s2.get('generic'):
                        g2 = []
                        for g in s2['groups']:
                            g = dict(g); g['A'] = np.asarray(g['A'], np.int64) * es + Tp
                            g['B'] = np.asarray(g['B'], np.int64); g['C'] = np.asarray(g['C'], np.int64) + yl_off
                            g2.append(g); nmm[1] += len(g['A'])
                        if g2:
                            c2.append(self._prepare(g2))
                    elif s2.get('packed') and len(s2['A']):
                        c2.append(self._prepare_packed(s2, Tp, es, yl_off=yl_off) if yl_off else self._prepare_packed(s2, Tp, es)); nmm[1] += len(s2['A'])
                    else:
                        g2 = []
                        for key, v in s2.items():
                            mbo, n_, kk, ld, alpha = key
                            g2.append(dict(m=mbo, n=n_, k=kk, lda=ld, ldb=kk, ldc=mbo, alpha=alpha, beta=1.0, ta=1, tb=0,
                                           A=np.asarray(v[0], np.int64), B=np.asarray(v[1], np.int64) * es + Tp,
                                           C=np.asarray(v[2], np.int64) + yl_off))
                            nmm[1] += len(v[0])
                        if g2:
                            c2.append(self._prepare(g2))
                if g1:
                    self.exe.append((pair, self._prepare(g1), c2))
                i += 1
                continue

            j = i + 1
            while j < nc:
                p2, s1_2, s2_2 = self.calls[j]
                if p2 != pair or not s1_2 or any(s2.get('generic') or not s2.get('packed') for s2 in s2_2):
                    break
                j += 1

            if use_cc and j - i > 1:
                emit_cc_run(pair, i, j)
            else:
                emit_step_order(pair, i, j)
            i = j

        self.log(f'su2ed plan (kmerge): {len(self.exe)} batched steps, {nmm[0]:,} + {nmm[1]:,} GEMMs, T buffer {Tmax * es / 2**30:.2f} GiB, '
                 f'{time.time() - t0:.1f} s')

    def _finalize(self, Tmax, t0, T=None, xl_off=0, yl_off=0):
        es = self.es
        self.T = self.xp.zeros(max(Tmax, 1), self.vdtype) if T is None else T
        assert self.T.size >= Tmax
        Tp = _ptr(self.T)
        if self.xp is cp and not self.fp32 and os.environ.get('SU2ED_KMERGE_MMA', '1') != '0':
            import su2ed_kernels as SK
            if SK.sm90_available():
                use_s1_mma = os.environ.get('SU2ED_S1_MMA', '1') != '0'
                self._finalize_kmerge(Tmax, t0, Tp, xl_off, yl_off, use_s1_mma, T is None)
                return
        calls = self._step_batch_calls(Tmax) if (self.xp is cp and os.environ.get('SU2ED_STEP_BATCH', '0') != '0') else self.calls
        has_generic = any(s2.get('generic') for _, _, s2all in calls for s2 in s2all)
        first_beta0 = (T is None and not has_generic and self.xp is cp and self.owned is None and xl_off == 0 and yl_off == 0
                       and os.environ.get('SU2ED_FIRST_BETA0', '0') != '0')
        seen_C_by_pair = {}
        # finalize: T offsets -> addresses, device pointer arrays, ctypes group arrays
        self.exe = []
        nmm = [0, 0]
        for pair, s1g, s2all in calls:
            g1 = []
            for g in s1g:
                g = dict(g)
                g['C'] = np.asarray(g['C'], np.int64) * es + Tp
                g['A'] = np.asarray(g['A'], np.int64) + (xl_off if g['ta'] == 0 else 0)
                g['B'] = np.asarray(g['B'], np.int64) + (xl_off if g['ta'] == 1 else 0)
                g1.append(g); nmm[0] += len(g['A'])
            c2 = []
            seen_C = seen_C_by_pair.setdefault(pair, set()) if first_beta0 else None
            for s2 in s2all:                    # one grouped call per colour
                if s2.get('generic'):           # b-first stage 2': operand A is the T scratch
                    g2 = []
                    for g in s2['groups']:
                        g = dict(g); g['A'] = np.asarray(g['A'], np.int64) * es + Tp
                        g['B'] = np.asarray(g['B'], np.int64); g['C'] = np.asarray(g['C'], np.int64) + yl_off
                        g2.append(g); nmm[1] += len(g['A'])
                    if g2:
                        c2.append(self._prepare(g2))
                    continue
                if s2.get('packed'):
                    if len(s2['A']):
                        if first_beta0:
                            C_arr = np.asarray(s2['C'], np.int64) + yl_off
                            is_first = np.array([int(cv) not in seen_C for cv in C_arr], dtype=bool)
                            for cv in C_arr[is_first]:
                                seen_C.add(int(cv))
                            if is_first.all():
                                K_ = s2['keys']; mbo, n_, kk, ld = (K_[:, i].astype(np.int64) for i in range(4))
                                dt, ct = (gg.CUDA_R_32F, gg.CUBLAS_COMPUTE_32F) if self.fp32 else (gg.CUDA_R_64F, gg.CUBLAS_COMPUTE_64F)
                                c2.append(gg.prepare_arrays(1, 0, mbo, n_, kk, ld, kk, mbo, K_[:, 4], 0.0, s2['sizes'],
                                                            np.asarray(s2['A'], np.int64), np.asarray(s2['B'], np.int64) * es + Tp, C_arr, dt, ct))
                            elif not is_first.any():
                                c2.append(self._prepare_packed(s2, Tp, es, yl_off=yl_off))
                            else:
                                K_exp = np.repeat(s2['keys'], s2['sizes'], axis=0)
                                A_arr = np.asarray(s2['A'], np.int64)
                                B_arr = np.asarray(s2['B'], np.int64) * es + Tp
                                dt, ct = (gg.CUDA_R_32F, gg.CUBLAS_COMPUTE_32F) if self.fp32 else (gg.CUDA_R_64F, gg.CUBLAS_COMPUTE_64F)
                                for mask, bval in ((is_first, 0.0), (~is_first, 1.0)):
                                    km = K_exp[mask]
                                    u2, inv2 = UNIQUE_ROWS(km)
                                    oo2 = np.argsort(inv2, kind='stable')
                                    mbo, n_, kk, ld = (u2[:, i].astype(np.int64) for i in range(4))
                                    c2.append(gg.prepare_arrays(1, 0, mbo, n_, kk, ld, kk, mbo, u2[:, 4], bval,
                                                                np.bincount(inv2, minlength=len(u2)),
                                                                A_arr[mask][oo2], B_arr[mask][oo2], C_arr[mask][oo2], dt, ct))
                            nmm[1] += len(s2['A'])
                        else:
                            c2.append(self._prepare_packed(s2, Tp, es, yl_off=yl_off) if yl_off else self._prepare_packed(s2, Tp, es)); nmm[1] += len(s2['A'])
                    continue
                g2 = []
                for key, v in s2.items():
                    mbo, n, kk, ldb, al = key
                    g2.append(dict(m=mbo, n=n, k=kk, lda=ldb, ldb=kk, ldc=mbo, alpha=al, beta=1.0, ta=1, tb=0,
                                   A=np.asarray(v[0], np.int64), B=np.asarray(v[1], np.int64) * es + Tp,
                                   C=np.asarray(v[2], np.int64) + yl_off))
                    nmm[1] += len(v[0])
                if g2:
                    c2.append(self._prepare(g2))
            if g1:
                self.exe.append((pair, self._prepare(g1), c2))
        self.log(f'su2ed plan: {len(self.exe)} (pair, q, dS) steps, {nmm[0]:,} + {nmm[1]:,} GEMMs, T buffer {Tmax * es / 2**30:.2f} GiB, {sum(len(c2) for _, _, c2 in self.exe)} stage-2 calls, '
                 f'{time.time() - t0:.1f} s')

    def _plan_meta(self, meta=None):
        """Build and cache block-level metadata, lookup index and pair-coupled tables once per host model."""
        if meta is not None:
            self._pmeta = meta
            if self.pair_basis and getattr(self, '_pb', None) is None and meta.get('pb') is not None:
                self._pb = meta['pb']
            return meta
        if getattr(self, '_pmeta', None) is not None:
            return self._pmeta
        H, P = self.host, self.P
        tl = list(P.tS); nt = len(tl); nk = P.nk
        assert all(tl[i + 1] - tl[i] == 2 for i in range(nt - 1))
        mtab = np.zeros((nt + 2, nk), np.int64); kst = np.zeros((nt + 2, nk), np.int64)
        for i, t in enumerate(tl):
            for k in range(nk):
                sl = P.kslice[t][k]; mtab[i + 1, k] = sl.stop - sl.start; kst[i + 1, k] = sl.start
        mS = np.zeros(nt + 2, np.int64); mS[1:nt + 1] = [P.m[t] for t in tl]
        tval = np.full(nt + 2, -10**6, np.int64); tval[1:nt + 1] = tl
        t2i = np.full(max(tl) + 1, -1, np.int64)
        for i, t in enumerate(tl):
            t2i[t] = i + 1
        labs = [lab for lab, _, _ in H.blocks]
        T = np.array([[t2i[l[j][0]] for j in range(3)] for l in labs], np.int64)
        Kk = np.array([[l[j][1] for j in range(3)] for l in labs], np.int64)
        T12 = np.array([l[3] for l in labs], np.int64)
        NT, W12 = nt + 2, 4 * P.n + 8
        enc = lambda i0, k0, i1, k1, i2, k2, t12: ((((((i0 * nk + k0) * NT + i1) * nk + k1) * NT + i2) * nk + k2) * W12 + (t12 + 4))
        keys = enc(T[:, 0], Kk[:, 0], T[:, 1], Kk[:, 1], T[:, 2], Kk[:, 2], T12)
        order = np.argsort(keys); skeys = keys[order]

        def lookup(kq):
            pos = np.clip(np.searchsorted(skeys, kq), 0, len(skeys) - 1)
            return np.where(skeys[pos] == kq, order[pos], -1)

        pb = self._pair_families(T, Kk, T12, tval, enc) if getattr(self, 'pair_basis', ()) else None
        self._pmeta = dict(tl=tl, nt=nt, nk=nk, NT=NT, W12=W12, t2i=t2i, mtab=mtab, kst=kst, mS=mS, tval=tval,
                           T=T, Kk=Kk, T12=T12, enc=enc, order=order, skeys=skeys, lookup=lookup,
                           phi=np.asarray(H.phi), d12s=tuple(range(-H.tS, H.tS + 1, 2)), wcache={}, pb=pb)
        return self._pmeta

    def _Aptr(self, pm):
        Aptr = np.zeros((3, pm['NT'], pm['NT']), np.int64)
        t2i = pm['t2i']
        for pa in range(3):
            for (t, tp), arr in self.Adev[pa].items():
                Aptr[pa, t2i[t], t2i[tp]] = _ptr(arr)
        return Aptr

    def _plan_fast(self, pairs=PAIRS, finalize=True):
        """The plan of _plan built with array operations over all blocks at once (same calls, same order of colours).
        pairs: only these bond pairs; finalize=False: leave self.calls unfinalized and return the T size it needs."""
        t0 = time.time()
        H, P = self.host, self.P
        es = self.es
        pm = self._plan_meta()
        tl, nt, nk, NT, W12 = pm['tl'], pm['nt'], pm['nk'], pm['NT'], pm['W12']
        mtab, kst, mS, tval = pm['mtab'], pm['kst'], pm['mS'], pm['tval']
        T, Kk, T12, enc, lookup = pm['T'], pm['Kk'], pm['T12'], pm['enc'], pm['lookup']
        phi, d12s, wcache, pb = pm['phi'], pm['d12s'], pm['wcache'], pm['pb']
        Aptr = self._Aptr(pm)
        sel_all = np.arange(len(T)) if self.owned is None else np.array(sorted(self.owned), np.int64)
        xl, yl = _ptr(self.xl), _ptr(self.yl)
        self.calls = []; Tmax = 0
        skip_q0 = getattr(self, 'q0_diag', False)           # q = 0 applied as a diagonal by the caller (proto.q0_diag)
        oa_tab = getattr(self, 'out_a_ok', None)

        def targets(pair, bl, To, Ko, v0):
            """Outputs of the valid inputs v0 of bl with output labels To, Ko (t12 aside): list of (ix into bl, output block,
            recoupling coefficient).  Storage basis: one entry per allowed output t12.  Pair-coupled basis (pairs in
            self.pair_basis): slot j of the input family to the slots j' of the output family with W'[j', j] != 0, W' = R_o W
            R_i^T (one entry per (dSa, dSb) when W' is diagonal in the pair spin)."""
            t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
            t0i, t1i, t2i = tval[T[bl, 0]], tval[T[bl, 1]], tval[T[bl, 2]]
            out = []
            if pb is not None and pair in self.pair_basis:
                fo = pb['famof'](enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], np.full(len(bl), -4)))
                ix = np.nonzero(v0 & (fo >= 0))[0]
                if len(ix) == 0:
                    return out
                sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t0i[ix], t1i[ix], t2i[ix], pb['slot'][bl[ix]]], 1)
                us, inv = UNIQUE_ROWS(sk)
                cols = [pb['W'](pair, tuple(int(z) for z in r[:3]), tuple(int(z) for z in r[3:6]))[:, int(r[6])] for r in us]
                L = max(int(np.count_nonzero(c_)) for c_ in cols)
                jp = np.full((len(us), max(L, 1)), -1, np.int64); wv = np.zeros((len(us), max(L, 1)))
                for u_, c_ in enumerate(cols):
                    nzj = np.flatnonzero(c_); jp[u_, :len(nzj)] = nzj; wv[u_, :len(nzj)] = c_[nzj]
                for r in range(L):
                    j_ = jp[inv, r]; ok = j_ >= 0
                    if ok.any():
                        ixr = ix[ok]
                        out.append((ixr, pb['sib'][pb['fstart'][fo[ixr]] + j_[ok]], wv[inv, r][ok]))
                return out
            for d12 in d12s:
                t12o = t2o + d12
                v = v0 & (t12o >= np.abs(t0o - t1o)) & (t12o <= t0o + t1o) & (np.abs(t12o - t2o) <= H.tS) & (t12o + t2o >= H.tS)
                if not v.any():
                    continue
                bo = lookup(enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], t12o))
                v &= bo >= 0
                ix = np.nonzero(v)[0]
                if len(ix) == 0:
                    continue
                # recoupling factor: one evaluation per distinct spin combination
                sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t12o[ix], t0i[ix], t1i[ix], t2i[ix], T12[bl[ix]]], 1)
                us, inv = UNIQUE_ROWS(sk)
                wu = np.empty(len(us))
                for jj, row in enumerate(us):
                    kw = (pair,) + tuple(int(v_) for v_ in row)
                    val = wcache.get(kw)
                    if val is None:
                        val = wcache[kw] = S.wcoup(pair, kw[1:5], kw[5:9], H.tS)
                    wu[jj] = val
                w = wu[inv]; nz = np.abs(w) >= 1e-14
                ix, w = ix[nz], w[nz]
                if len(ix):
                    out.append((ix, bo[ix], w))
            return out

        def outs(pair, q, bl, dSa, dSb):
            """Outputs of the input blocks bl for (q, dSa, dSb): (ix into bl, output block, alpha = cterm W, ia, ka, ib, kb)
            with nonzero recoupling coefficient (the same rules as the a-first code below)."""
            a, b = pair; c = 3 - a - b
            iai, kap, ibi, kbp = T[bl, a], Kk[bl, a], T[bl, b], Kk[bl, b]
            ia = iai + dSa; ib = ibi + dSb
            oka = (ia >= 1) & (ia <= nt); okb = (ib >= 1) & (ib <= nt)
            iac, ibc = np.clip(ia, 0, NT - 1), np.clip(ib, 0, NT - 1)
            ka, kb = P.add[kap, q], P.add[kbp, P.neg[q]]
            v0 = oka & okb & (Aptr[a][iac, iai] != 0) & (Aptr[b][ibc, ibi] != 0) & (mtab[iac, ka] > 0) & (mtab[ibc, kb] > 0)
            if oa_tab is not None:
                v0 &= oa_tab[iac, ka]
            To = T[bl].copy(); To[:, a] = iac; To[:, b] = ibc
            Ko = Kk[bl].copy(); Ko[:, a] = ka; Ko[:, b] = kb
            t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
            t0i, t1i, t2i = tval[T[bl, 0]], tval[T[bl, 1]], tval[T[bl, 2]]
            ph = H.coef[pair][q] * np.exp(-1j * (phi[a][ka] - phi[a][kap] + phi[b][kb] - phi[b][kbp]))
            res = []
            for ix, bo_, w in targets(pair, bl, To, Ko, v0):
                assert np.abs(ph[ix].imag).max() < 1e-10 * max(1.0, np.abs(ph[ix]).max())
                res.append((ix, bo_, ph[ix].real * w, iac[ix], ka[ix], ibc[ix], kb[ix]))
            return res

        # orientation: for every (pair, input block, q) the cheaper order of the two factors (counted as the plan
        # executes them, one stage-2 GEMM per output t12); bfirst[pair, q] marks the blocks done part b first
        bfirst = {}
        if getattr(self, 'orient', False) and _tcap_elements(es) == 0:
            self.orient_stats = [0, 0, 0.0, 0.0]
            for pair in pairs:
                a, b = pair; c = 3 - a - b
                cq = H.coef.get(pair)
                for q in range(nk):
                    if cq is None or abs(cq[q]) < 1e-14 or (skip_q0 and q == P.zero):
                        continue
                    bl = sel_all
                    mai, mbi, mc_ = mtab[T[bl, a], Kk[bl, a]], mtab[T[bl, b], Kk[bl, b]], mtab[T[bl, c], Kk[bl, c]]
                    s1a = np.zeros(len(bl)); s1b = np.zeros(len(bl)); s2a = np.zeros(len(bl)); s2b = np.zeros(len(bl))
                    anyA = np.zeros((3, len(bl)), bool); anyB = np.zeros((3, len(bl)), bool)
                    for i_, dSa in enumerate((-1, 0, 1)):
                        for j_, dSb in enumerate((-1, 0, 1)):
                            for ix, bo, al, ia, ka, ib, kb in outs(pair, q, bl, dSa, dSb):
                                mao, mbo = mtab[ia, ka], mtab[ib, kb]
                                np.add.at(s2a, ix, 2.0 * mbo * mbi[ix] * mao * mc_[ix])
                                np.add.at(s2b, ix, 2.0 * mao * mai[ix] * mbo * mc_[ix])
                                anyA[i_, ix] = True; anyB[j_, ix] = True
                    for i_, dSa in enumerate((-1, 0, 1)):
                        ia = np.clip(T[bl, a] + dSa, 0, NT - 1); ka = P.add[Kk[bl, a], q]
                        s1a += np.where(anyA[i_], 2.0 * mtab[ia, ka] * mai * mc_ * mbi, 0.0)
                    for j_, dSb in enumerate((-1, 0, 1)):
                        ib = np.clip(T[bl, b] + dSb, 0, NT - 1); kb = P.add[Kk[bl, b], P.neg[q]]
                        s1b += np.where(anyB[j_], 2.0 * mtab[ib, kb] * mbi * mc_ * mai, 0.0)
                    ca, cb = s1a + s2a, s1b + s2b
                    mk = np.zeros(len(T), bool); mk[bl] = cb < self.orient_ratio * ca
                    bfirst[pair, q] = mk
                    self.orient_stats[0] += int(mk.sum()); self.orient_stats[1] += int((ca > 0).sum())
                    self.orient_stats[2] += float(ca.sum()); self.orient_stats[3] += float(np.where(mk[bl], cb, ca).sum())
        for pair in pairs:
            a, b = pair; c = 3 - a - b
            cq = H.coef.get(pair)
            for q in range(nk):
                if cq is None or abs(cq[q]) < 1e-14 or (skip_q0 and q == P.zero):
                    continue
                for dSa in (-1, 0, 1):
                    bl = sel_all if (pair, q) not in bfirst else sel_all[~bfirst[pair, q][sel_all]]
                    iai = T[bl, a]; ia = iai + dSa; kap = Kk[bl, a]; ka = P.add[kap, q]
                    Ap = Aptr[a][np.clip(ia, 0, NT - 1), iai] * ((ia >= 0) & (ia < NT))
                    mo = mtab[np.clip(ia, 0, NT - 1), ka] * ((ia >= 0) & (ia < NT))
                    keep = (Ap != 0) & (mo > 0)
                    oa = getattr(self, 'out_a_ok', None)       # only outputs whose part-a label is allowed (sub-chunks)
                    if oa is not None:
                        keep &= oa[np.clip(ia, 0, NT - 1), ka]
                    if not keep.any():
                        continue
                    bl, iai, ia, kap, ka, Ap, mo = bl[keep], iai[keep], ia[keep], kap[keep], ka[keep], Ap[keep], mo[keep]
                    ic, kc = T[bl, c], Kk[bl, c]; ibi, kbp = T[bl, b], Kk[bl, b]
                    mi = mtab[iai, kap]; mc = mtab[ic, kc]; mb = mtab[ibi, kbp]
                    sz = mo * mc * mb
                    tcap_el = _tcap_elements(es)
                    if tcap_el > 0 and int(sz.sum()) > tcap_el:
                        sub_id, Toff, sub_tmax, n_sub = _greedy_t_slices(sz, tcap_el)
                        Tmax = max(Tmax, sub_tmax)
                    else:
                        sub_id = np.zeros(len(sz), dtype=np.int64)
                        Toff = np.concatenate([[0], np.cumsum(sz)[:-1]])
                        Tmax = max(Tmax, int(sz.sum()))
                        n_sub = 1
                    # stage 1: T^T (mc mb x mo) = X^T (mc mb x mi) @ Asub^T (mi x mo); groups by (m, n, k, ldb)
                    A1 = xl + (self.boff if getattr(self, 'boff_in', None) is None else self.boff_in)[bl] * es   # inputs may live elsewhere
                    B1 = Ap + (kst[ia, ka] * mS[iai] + kst[iai, kap]) * es
                    s1_subs = []
                    for s_i in range(n_sub):
                        sel_s = np.flatnonzero(sub_id == s_i) if n_sub > 1 else np.arange(len(sz), dtype=np.int64)
                        k1 = np.stack([mc[sel_s] * mb[sel_s], mo[sel_s], mi[sel_s], mS[iai[sel_s]]], 1)
                        u1, inv1 = UNIQUE_ROWS(k1)
                        s1g = []
                        for kk, ix in zip(u1, _split_by(inv1, len(u1))):
                            ixs = sel_s[ix]
                            s1g.append(dict(m=int(kk[0]), n=int(kk[1]), k=int(kk[2]), lda=int(kk[0]), ldb=int(kk[3]), ldc=int(kk[0]), alpha=1.0, beta=0.0,
                                            ta=0, tb=0, A=A1[ixs], B=B1[ixs], C=Toff[ixs]))
                        s1_subs.append(s1g)
                    # stage 2: every dSb and every intermediate spin of the output
                    parts = []
                    for dSb in (-1, 0, 1):
                        ib = ibi + dSb; okb = (ib >= 0) & (ib < NT); ibc = np.clip(ib, 0, NT - 1)
                        kb = P.add[kbp, P.neg[q]]
                        Bp = Aptr[b][ibc, ibi] * okb; mbo = mtab[ibc, kb] * okb
                        v0 = (Bp != 0) & (mbo > 0)
                        if not v0.any():
                            continue
                        To = T[bl].copy(); To[:, a] = ia; To[:, b] = ibc
                        Ko = Kk[bl].copy(); Ko[:, a] = ka; Ko[:, b] = kb
                        t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
                        t0i, t1i, t2i = tval[T[bl, 0]], tval[T[bl, 1]], tval[T[bl, 2]]
                        ph = cq[q] * np.exp(-1j * (phi[a][ka] - phi[a][kap] + phi[b][kb] - phi[b][kbp]))
                        assert np.abs(ph.imag).max() < 1e-10 * max(1.0, np.abs(ph).max())
                        ct = ph.real
                        for ix, bo_, w in targets(pair, bl, To, Ko, v0):
                            parts.append(dict(dsb=dSb, ix=ix, sub=sub_id[ix], bo=bo_, alpha=ct[ix] * w, mbo=mbo[ix], n=mo[ix] * mc[ix], kk=mb[ix],
                                              ld=mS[ibi[ix]], A=Bp[ix] + (kst[ibc[ix], kb[ix]] * mS[ibi[ix]] + kst[ibi[ix], kbp[ix]]) * es,
                                              B=Toff[ix], C=yl + self.boff[bo_] * es, row=ix))
                    if not parts:
                        for s1g in s1_subs:
                            self.calls.append((pair, s1g, []))
                        continue
                    # colours: the k-th appearance of an output block, counted in the order of _plan (dSb, then row, then t12)
                    cat = {key: np.concatenate([p[key] for p in parts]) for key in ('sub', 'bo', 'alpha', 'mbo', 'n', 'kk', 'ld', 'A', 'B', 'C', 'row')}
                    seq = np.concatenate([np.full(len(p['ix']), i) for i, p in enumerate(parts)])
                    dsb = np.concatenate([np.full(len(p['ix']), p['dsb']) for p in parts])
                    o = np.lexsort((seq, cat['row'], dsb, cat['sub']))
                    sub_o = cat['sub'][o]
                    for s_i in range(n_sub):
                        om = o[sub_o == s_i] if n_sub > 1 else o
                        if not len(om):
                            self.calls.append((pair, s1_subs[s_i], []))
                            continue
                        bo_o = cat['bo'][om]
                        so = np.argsort(bo_o, kind='stable'); first = np.r_[True, bo_o[so][1:] != bo_o[so][:-1]]
                        grp_start = np.maximum.accumulate(np.where(first, np.arange(len(so)), 0))
                        col = np.empty(len(om), np.int64); col[so] = np.arange(len(so)) - grp_start
                        s2all = []
                        ncol = int(col.max()) + 1
                        for m in _split_by(col, ncol):                # entries of each colour, in entry order
                            msel = om[m]
                            k2 = np.stack([cat['mbo'][msel], cat['n'][msel], cat['kk'][msel], cat['ld'][msel], cat['alpha'][msel]], 1)
                            u2, inv2 = UNIQUE_ROWS(k2)
                            Am, Bm, Cm = cat['A'][msel], cat['B'][msel], cat['C'][msel]
                            if PACKED:                                # one record per colour: group keys, sizes, pointers by group
                                oo = np.argsort(inv2, kind='stable')
                                s2all.append(dict(packed=True, keys=u2, sizes=np.bincount(inv2, minlength=len(u2)), A=Am[oo], B=Bm[oo], C=Cm[oo]))
                                continue
                            d = {}
                            for kk, ix in zip(u2, _split_by(inv2, len(u2))):
                                d[(int(kk[0]), int(kk[1]), int(kk[2]), int(kk[3]), float(kk[4]))] = (Am[ix], Bm[ix], Cm[ix])
                            s2all.append(d)
                        self.calls.append((pair, s1_subs[s_i], s2all))
                if (pair, q) in bfirst and bfirst[pair, q].any():
                    Tmax = max(Tmax, self._bfirst_steps(pair, q, sel_all[bfirst[pair, q][sel_all]], outs, T, Kk, mtab, kst, mS, Aptr, NT, xl, yl, es))
        if not finalize:
            return Tmax
        self._finalize(Tmax, t0)

    def _plan_fast_partitioned(self, pair, bl_all, chunk_of_b, agI_of_b, agO_tab, boff_in, boff_out, nK, nO, nI,
                               xl_base=None, yl_base=None, meta=None):
        """Single-pass vectorized planner for one layout pair across all (chunk, kO, kI) buckets.
        Produces the exact same (s1g, s2all) per bucket and Tmax as calling _plan_fast per (k, kO, kI)."""
        bl_all = np.asarray(bl_all, np.int64)
        if len(bl_all) == 0:
            return {}, 0
        H, P = self.host, self.P
        es = self.es
        pm = self._plan_meta(meta)
        nt, nk, NT = pm['nt'], pm['nk'], pm['NT']
        mtab, kst, mS, tval = pm['mtab'], pm['kst'], pm['mS'], pm['tval']
        T, Kk, T12, enc, lookup = pm['T'], pm['Kk'], pm['T12'], pm['enc'], pm['lookup']
        phi, d12s, wcache, pb = pm['phi'], pm['d12s'], pm['wcache'], pm['pb']
        Aptr = self._Aptr(pm)
        xl = _ptr(self.xl) if xl_base is None else int(xl_base)
        yl = _ptr(self.yl) if yl_base is None else int(yl_base)
        skip_q0 = getattr(self, 'q0_diag', False)
        a, b = pair; c = 3 - a - b
        cq = H.coef.get(pair)
        if cq is None:
            return {}, 0

        def targets(bl, To, Ko, v0):
            t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
            t0i, t1i, t2i = tval[T[bl, 0]], tval[T[bl, 1]], tval[T[bl, 2]]
            out = []
            if pb is not None and pair in self.pair_basis:
                fo = pb['famof'](enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], np.full(len(bl), -4)))
                ix = np.nonzero(v0 & (fo >= 0))[0]
                if len(ix) == 0:
                    return out
                sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t0i[ix], t1i[ix], t2i[ix], pb['slot'][bl[ix]]], 1)
                us, inv = UNIQUE_ROWS(sk)
                cols = [pb['W'](pair, tuple(int(z) for z in r[:3]), tuple(int(z) for z in r[3:6]))[:, int(r[6])] for r in us]
                L = max(int(np.count_nonzero(c_)) for c_ in cols)
                jp = np.full((len(us), max(L, 1)), -1, np.int64); wv = np.zeros((len(us), max(L, 1)))
                for u_, c_ in enumerate(cols):
                    nzj = np.flatnonzero(c_); jp[u_, :len(nzj)] = nzj; wv[u_, :len(nzj)] = c_[nzj]
                for r in range(L):
                    j_ = jp[inv, r]; ok = j_ >= 0
                    if ok.any():
                        ixr = ix[ok]
                        out.append((ixr, pb['sib'][pb['fstart'][fo[ixr]] + j_[ok]], wv[inv, r][ok]))
                return out
            for d12 in d12s:
                t12o = t2o + d12
                v = v0 & (t12o >= np.abs(t0o - t1o)) & (t12o <= t0o + t1o) & (np.abs(t12o - t2o) <= H.tS) & (t12o + t2o >= H.tS)
                if not v.any():
                    continue
                bo = lookup(enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], t12o))
                v &= bo >= 0
                ix = np.nonzero(v)[0]
                if len(ix) == 0:
                    continue
                sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t12o[ix], t0i[ix], t1i[ix], t2i[ix], T12[bl[ix]]], 1)
                us, inv = UNIQUE_ROWS(sk)
                wu = np.empty(len(us))
                for jj, row in enumerate(us):
                    kw = (pair,) + tuple(int(v_) for v_ in row)
                    val = wcache.get(kw)
                    if val is None:
                        val = wcache[kw] = S.wcoup(pair, kw[1:5], kw[5:9], H.tS)
                    wu[jj] = val
                w = wu[inv]; nz = np.abs(w) >= 1e-14
                ix, w = ix[nz], w[nz]
                if len(ix):
                    out.append((ix, bo[ix], w))
            return out

        calls_by_bid = {}
        Tmax = 0
        for q in range(nk):
            if abs(cq[q]) < 1e-14 or (skip_q0 and q == P.zero):
                continue
            for dSa in (-1, 0, 1):
                iai = T[bl_all, a]; ia = iai + dSa; kap = Kk[bl_all, a]; ka = P.add[kap, q]
                iac = np.clip(ia, 0, NT - 1); ok_ia = (ia >= 0) & (ia < NT)
                Ap = Aptr[a][iac, iai] * ok_ia
                mo = mtab[iac, ka] * ok_ia
                keep = (Ap != 0) & (mo > 0) & (agO_tab[iac, ka] >= 0)
                if not keep.any():
                    continue
                bl = bl_all[keep]; iai = iai[keep]; ia = ia[keep]; iac = iac[keep]
                kap = kap[keep]; ka = ka[keep]; Ap = Ap[keep]; mo = mo[keep]
                bid = (chunk_of_b[bl] * nO + agO_tab[iac, ka]) * nI + agI_of_b[bl]
                perm = np.argsort(bid, kind='stable')
                bid = bid[perm]; bl = bl[perm]; iai = iai[perm]; ia = ia[perm]; iac = iac[perm]
                kap = kap[perm]; ka = ka[perm]; Ap = Ap[perm]; mo = mo[perm]
                is_new = np.r_[True, bid[1:] != bid[:-1]]
                bstart = np.flatnonzero(is_new)
                bend = np.r_[bstart[1:], len(bid)]
                ubid = bid[bstart]
                ic, kc = T[bl, c], Kk[bl, c]; ibi, kbp = T[bl, b], Kk[bl, b]
                mi = mtab[iai, kap]; mc = mtab[ic, kc]; mb = mtab[ibi, kbp]
                sz = mo * mc * mb
                tcap_el = _tcap_elements(es)
                sub_id = np.zeros(len(sz), dtype=np.int64)
                if tcap_el > 0:
                    Toff = np.empty(len(sz), dtype=np.int64)
                    n_sub_by_bid = {}
                    for bi_, s0, s1 in zip(ubid, bstart, bend):
                        bi_i = int(bi_)
                        if int(sz[s0:s1].sum()) > tcap_el:
                            sid_l, toff_l, sub_tmax, n_sub = _greedy_t_slices(sz[s0:s1], tcap_el)
                            sub_id[s0:s1] = sid_l
                            Toff[s0:s1] = toff_l
                            Tmax = max(Tmax, sub_tmax)
                            n_sub_by_bid[bi_i] = n_sub
                        else:
                            sz_l = sz[s0:s1]
                            Toff[s0:s1] = np.concatenate([[0], np.cumsum(sz_l)[:-1]])
                            Tmax = max(Tmax, int(sz_l.sum()))
                            n_sub_by_bid[bi_i] = 1
                else:
                    cs = np.cumsum(sz)
                    base = np.r_[0, cs[bend[:-1] - 1]] if len(bend) > 1 else np.zeros(1, np.int64)
                    Toff = np.r_[0, cs[:-1]] - np.repeat(base, bend - bstart)
                    Tmax = max(Tmax, int((cs[bend - 1] - base).max()))
                    n_sub_by_bid = {int(bi_): 1 for bi_ in ubid}
                A1_all = xl + boff_in[bl] * es
                B1_all = Ap + (kst[iac, ka] * mS[iai] + kst[iai, kap]) * es
                s1_map = {}
                for bi_, s0, s1 in zip(ubid, bstart, bend):
                    bi_i = int(bi_)
                    n_sub = n_sub_by_bid[bi_i]
                    for s_i in range(n_sub):
                        if n_sub > 1:
                            sel_s = s0 + np.flatnonzero(sub_id[s0:s1] == s_i)
                        else:
                            sel_s = np.arange(s0, s1, dtype=np.int64)
                        k1 = np.stack([mc[sel_s] * mb[sel_s], mo[sel_s], mi[sel_s], mS[iai[sel_s]]], 1)
                        u1, inv1 = UNIQUE_ROWS(k1)
                        s1g = []
                        for kk, ix in zip(u1, _split_by(inv1, len(u1))):
                            ixs = sel_s[ix]
                            s1g.append(dict(m=int(kk[0]), n=int(kk[1]), k=int(kk[2]), lda=int(kk[0]), ldb=int(kk[3]), ldc=int(kk[0]),
                                            alpha=1.0, beta=0.0, ta=0, tb=0, A=A1_all[ixs], B=B1_all[ixs], C=Toff[ixs]))
                        s1_map[bi_i, s_i] = s1g
                parts = []
                for dSb in (-1, 0, 1):
                    ib = ibi + dSb; okb = (ib >= 0) & (ib < NT); ibc = np.clip(ib, 0, NT - 1)
                    kb = P.add[kbp, P.neg[q]]
                    Bp = Aptr[b][ibc, ibi] * okb; mbo = mtab[ibc, kb] * okb
                    v0 = (Bp != 0) & (mbo > 0)
                    if not v0.any():
                        continue
                    To = T[bl].copy(); To[:, a] = iac; To[:, b] = ibc
                    Ko = Kk[bl].copy(); Ko[:, a] = ka; Ko[:, b] = kb
                    ph = cq[q] * np.exp(-1j * (phi[a][ka] - phi[a][kap] + phi[b][kb] - phi[b][kbp]))
                    assert np.abs(ph.imag).max() < 1e-10 * max(1.0, np.abs(ph).max())
                    ct = ph.real
                    for ix, bo_, w in targets(bl, To, Ko, v0):
                        parts.append(dict(bid=bid[ix], sub=sub_id[ix], dsb=dSb, ix=ix, bo=bo_, alpha=ct[ix] * w, mbo=mbo[ix],
                                          n=mo[ix] * mc[ix], kk=mb[ix], ld=mS[ibi[ix]],
                                          A=Bp[ix] + (kst[ibc[ix], kb[ix]] * mS[ibi[ix]] + kst[ibi[ix], kbp[ix]]) * es,
                                          B=Toff[ix], C=yl + boff_out[bo_] * es, row=ix))
                if not parts:
                    for bi_ in ubid:
                        bi_i = int(bi_)
                        for s_i in range(n_sub_by_bid[bi_i]):
                            calls_by_bid.setdefault(bi_i, []).append((pair, s1_map[bi_i, s_i], []))
                    continue
                cat = {key: np.concatenate([p[key] for p in parts]) for key in ('bid', 'sub', 'bo', 'alpha', 'mbo', 'n', 'kk', 'ld', 'A', 'B', 'C', 'row')}
                seq = np.concatenate([np.full(len(p['ix']), i) for i, p in enumerate(parts)])
                dsb = np.concatenate([np.full(len(p['ix']), p['dsb']) for p in parts])
                o = np.lexsort((seq, cat['row'], dsb, cat['sub'], cat['bid']))
                b_o = cat['bid'][o]
                s_o = cat['sub'][o]
                new2 = np.r_[True, (b_o[1:] != b_o[:-1]) | (s_o[1:] != s_o[:-1])]
                st2 = np.flatnonzero(new2); en2 = np.r_[st2[1:], len(b_o)]
                s2_map = {}
                for bi_, s_i, p0, p1 in zip(b_o[st2], s_o[st2], st2, en2):
                    oo_b = o[p0:p1]
                    bo_o = cat['bo'][oo_b]
                    so = np.argsort(bo_o, kind='stable'); first = np.r_[True, bo_o[so][1:] != bo_o[so][:-1]]
                    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(so)), 0))
                    col = np.empty(len(oo_b), np.int64); col[so] = np.arange(len(so)) - grp_start
                    s2all = []
                    ncol = int(col.max()) + 1
                    for m in _split_by(col, ncol):
                        msel = oo_b[m]
                        k2 = np.stack([cat['mbo'][msel], cat['n'][msel], cat['kk'][msel], cat['ld'][msel], cat['alpha'][msel]], 1)
                        u2, inv2 = UNIQUE_ROWS(k2)
                        Am, Bm, Cm = cat['A'][msel], cat['B'][msel], cat['C'][msel]
                        if PACKED:
                            oo2 = np.argsort(inv2, kind='stable')
                            s2all.append(dict(packed=True, keys=u2, sizes=np.bincount(inv2, minlength=len(u2)), A=Am[oo2], B=Bm[oo2], C=Cm[oo2]))
                            continue
                        d = {}
                        for kk, ix in zip(u2, _split_by(inv2, len(u2))):
                            d[(int(kk[0]), int(kk[1]), int(kk[2]), int(kk[3]), float(kk[4]))] = (Am[ix], Bm[ix], Cm[ix])
                        s2all.append(d)
                    s2_map[int(bi_), int(s_i)] = s2all
                for bi_ in ubid:
                    bi_i = int(bi_)
                    for s_i in range(n_sub_by_bid[bi_i]):
                        calls_by_bid.setdefault(bi_i, []).append((pair, s1_map[bi_i, s_i], s2_map.get((bi_i, s_i), [])))
        return calls_by_bid, Tmax

    def _bfirst_steps(self, pair, q, bl, outs, T, Kk, mtab, kst, mS, Aptr, NT, xl, yl, es):
        """Steps (pair, q, dSb) for input blocks done part b first, in the same pair layout (a, c, b):
        stage 1': T' (mbo x mai mc) = B (mbo x mbi) X (mbi x mai mc)   [the stage-2 form, beta 0, into T scratch];
        stage 2': C (mc mbo x mao) += alpha T' (mc mbo x mai) A^T (mai x mao)   [the stage-1 form, into the output block].
        Records: stage 1' as ordinary stage-1 groups; stage 2' as {'generic': True, 'groups': [...]} per colour, A = T
        offset.  Returns the T size."""
        P = self.P
        a, b = pair; c = 3 - a - b
        boff_in = self.boff if getattr(self, 'boff_in', None) is None else self.boff_in
        Tneed = 0
        for dSb in (-1, 0, 1):
            per = [outs(pair, q, bl, dSa, dSb) for dSa in (-1, 0, 1)]
            used = np.zeros(len(bl), bool)
            for res in per:
                for ix, *_ in res:
                    used[ix] = True
            if not used.any():
                continue
            u = np.flatnonzero(used); bu = bl[u]
            iai, kap, ibi, kbp = T[bu, a], Kk[bu, a], T[bu, b], Kk[bu, b]
            ib = np.clip(ibi + dSb, 0, NT - 1); kb = P.add[kbp, P.neg[q]]
            mai, mbi, mc = mtab[iai, kap], mtab[ibi, kbp], mtab[T[bu, c], Kk[bu, c]]
            mbo = mtab[ib, kb]
            sz = mbo * mai * mc; Toff = np.concatenate([[0], np.cumsum(sz)[:-1]]); Tneed = max(Tneed, int(sz.sum()))
            pos = np.full(len(bl), -1, np.int64); pos[u] = np.arange(len(u))
            # stage 1': ta = 1 on the row-major reduced matrix of part b (ld = its row length mS[ibi])
            A1 = Aptr[b][ib, ibi] + (kst[ib, kb] * mS[ibi] + kst[ibi, kbp]) * es
            B1 = xl + boff_in[bu] * es
            k1 = np.stack([mbo, mai * mc, mbi, mS[ibi]], 1)
            u1, inv1 = UNIQUE_ROWS(k1)
            s1g = []
            for kk, ixg in zip(u1, _split_by(inv1, len(u1))):
                s1g.append(dict(m=int(kk[0]), n=int(kk[1]), k=int(kk[2]), lda=int(kk[3]), ldb=int(kk[2]), ldc=int(kk[0]), alpha=1.0,
                                beta=0.0, ta=1, tb=0, A=A1[ixg], B=B1[ixg], C=Toff[ixg]))
            # stage 2': per (dSa, t12) output; colours = k-th appearance of an output block in this step
            ent = []
            for res in per:
                for ix, bo, al, ia, ka, ibo, kbo in res:
                    r = pos[ix]
                    mao = mtab[ia, ka]; mcr = mc[r]; mbor = mbo[r]
                    ent.append(dict(bo=bo, m=mcr * mbor, n=mao, k=mai[r], lda=mcr * mbor, ldb=mS[iai[r]], al=al,
                                    A=Toff[r], B=Aptr[a][ia, iai[r]] + (kst[ia, ka] * mS[iai[r]] + kst[iai[r], kap[r]]) * es,
                                    C=yl + self.boff[bo] * es))
            cat = {k_: np.concatenate([e[k_] for e in ent]) for k_ in ent[0]}
            so = np.argsort(cat['bo'], kind='stable'); bo_s = cat['bo'][so]
            first = np.r_[True, bo_s[1:] != bo_s[:-1]]
            col = np.empty(len(so), np.int64)
            col[so] = np.arange(len(so)) - np.maximum.accumulate(np.where(first, np.arange(len(so)), 0))
            s2all = []
            for msel in _split_by(col, int(col.max()) + 1):
                key = np.stack([cat['m'][msel], cat['n'][msel], cat['k'][msel], cat['lda'][msel], cat['ldb'][msel], cat['al'][msel]], 1)
                u2, inv2 = UNIQUE_ROWS(key)
                groups = []
                for kk, ixg in zip(u2, _split_by(inv2, len(u2))):
                    ixg = msel[ixg]
                    groups.append(dict(m=int(kk[0]), n=int(kk[1]), k=int(kk[2]), lda=int(kk[3]), ldb=int(kk[4]), ldc=int(kk[0]),
                                       alpha=float(kk[5]), beta=1.0, ta=0, tb=0, A=cat['A'][ixg], B=cat['B'][ixg], C=cat['C'][ixg]))
                s2all.append(dict(generic=True, groups=groups))
            self.calls.append((pair, s1g, s2all))
        return Tneed

    def _split_ld(self, tblocks, lab_of, pair):
        """Stage-1 groups keyed by (m, n, k, ld of the A block)."""
        H, P = self.host, self.P
        a, b = pair; c = 3 - a - b
        groups = {}
        es = self.es
        for (bi, ta, ka, To, (mo, mc, mb)) in tblocks:
            lab = lab_of[bi]
            (tap, kap) = lab[a]
            sap = P.kslice[tap][kap]; sa = P.kslice[ta][ka]
            mi = sap.stop - sap.start
            key = (mc * mb, mo, mi, P.m[tap])
            g = groups.setdefault(key, ([], [], []))
            g[0].append(_ptr(self.xl) + int(self.boff[bi]) * es)
            g[1].append(_ptr(self.Adev[a][ta, tap]) + (sa.start * P.m[tap] + sap.start) * es)
            g[2].append(To)
        # T^T (mc mb x mo) = X^T (mc mb x mi) [ld mc mb] @ Asub^T (mi x mo) [col-major view of row-major Asub: ld m(S')]
        return [dict(m=k[0], n=k[1], k=k[2], lda=k[0], ldb=k[3], ldc=k[0], alpha=1.0, beta=0.0, ta=0, tb=0, A=v[0], B=v[1], C=v[2])
                for k, v in groups.items()]

    # ------------------------------------------------------------------ product
    def matvec(self, x, y=None, hooks=None):
        """y = H x.  hooks = (fill_input(pair, xl), take_output(pair, yl)) replace the relayouts into and out of the pair
        layouts (point-group sectors expand into / fold from them; x and y are then unused)."""
        if hooks is None:
            if y is None:
                y = cp.zeros_like(x)
            else:
                y.fill(0)
        cur = None
        for pair, c1, c2 in self.exe:
            if pair != cur:
                if cur is not None:
                    self._mix(cur, self.yl, 1)
                    hooks[1](cur, self.yl) if hooks else self._relayout(self.yl, y, cur, 1)
                hooks[0](pair, self.xl) if hooks else self._relayout(x, self.xl, pair, 0)
                self._mix(pair, self.xl, 0)
                self.yl.fill(0)
                cur = pair
            gg.run(c1)
            for c in c2:
                gg.run(c)
        if cur is not None:
            self._mix(cur, self.yl, 1)
            hooks[1](cur, self.yl) if hooks else self._relayout(self.yl, y, cur, 1)
        if hooks is None and getattr(self, 'q0_diag', False):
            self._diag_add(x, y)
        return y

    _DIAG = r'''
    extern "C" __global__ void diag_add(const VT* x, VT* y, const long long* boff, const int* dims, const int* cblk,
                                        const long long* cstart, const double* d, int chunk) {
        int b = cblk[blockIdx.x]; long long o = boff[b], s0 = cstart[blockIdx.x];
        long long n = (long long)dims[3 * b] * dims[3 * b + 1] * dims[3 * b + 2];
        double v = d[b];
        for (long long i = s0 + threadIdx.x; i < s0 + chunk && i < n; i += blockDim.x)
            y[o + i] = (VT)((double)y[o + i] + v * (double)x[o + i]);
    }'''

    def _diag_add(self, x, y):
        """y += d_b x on every block (q = 0 terms, host.q0_diag), canonical layout."""
        if self.h_cblk is None:
            self._init_relayout()
        if getattr(self, '_dk', None) is None:
            d = self.host.q0_diag(); assert d is not None
            T = 'float' if self.fp32 else 'double'
            self._dd = cp.asarray(d); self._dk = cp.RawModule(code=f'typedef {T} VT;\n' + self._DIAG).get_function('diag_add')
        self._dk((len(self.d_cblk),), (256,), (x, y, self.d_boff, self.d_dims, self.d_cblk, self.d_cstart, self._dd, np.int32(self.chunk)))

    def lanczos(self, tol=1e-12, maxit=400, seed=7, nev=1):
        """Lowest nev Ritz values (no vectors kept)."""
        rng = np.random.default_rng(seed)
        v = cp.asarray(rng.standard_normal(self.dim), dtype=self.vdtype)
        v /= float(cp.linalg.norm(v.astype(cp.float64))) if self.fp32 else float(cp.linalg.norm(v))
        vp = cp.zeros_like(v); w = cp.zeros_like(v)
        al, be = [], []
        b = 0.0; last = None; t0 = time.time()
        for it in range(maxit):
            self.matvec(v, w)
            a = float(cp.dot(v.astype(cp.float64), w.astype(cp.float64))) if self.fp32 else float(cp.dot(v, w))
            w -= a * v
            if b:
                w -= b * vp
            al.append(a)
            b = float(cp.linalg.norm(w.astype(cp.float64))) if self.fp32 else float(cp.linalg.norm(w))
            be.append(b)
            if it >= nev + 2:
                T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
                ev = np.linalg.eigvalsh(T)[:nev]
                if last is not None and np.abs(ev - last).max() < tol:
                    return ev, it + 1, time.time() - t0
                last = ev
            vp, v = v, vp
            v[...] = w / b
        T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
        return np.linalg.eigvalsh(T)[:nev], maxit, time.time() - t0
