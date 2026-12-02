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

_RELAYOUT = r'''
typedef double T;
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
        if (back) dst[o + i] += src[o + j]; else dst[o + j] = src[o + i];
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
    if A.shape[0] == 0:
        return A[:0], np.zeros(0, np.int64)
    K = A.view(np.int64) if A.dtype == np.float64 else A.astype(np.int64, copy=False)
    o = np.lexsort(K.T[::-1])
    Ks = K[o]
    new = np.empty(len(o), bool); new[0] = True
    new[1:] = (Ks[1:] != Ks[:-1]).any(axis=1)
    inv = np.empty(len(o), np.int64); inv[o] = np.cumsum(new) - 1
    return A[o[new]], inv


UNIQUE_ROWS = _unique_rows                  # replaceable (tests compare against np.unique)
PACKED = True                               # stage-2 colours as packed records (False: one dict entry per group)


def _split_by(inv, n):
    """Index arrays of the entries of each group 0..n-1 (inv: group of every entry), in entry order: one stable sort
    instead of one scan of all entries per group."""
    o = np.argsort(inv, kind='stable')
    return np.split(o, np.cumsum(np.bincount(inv, minlength=n))[:-1])


class SU2GPU:
    xp = cp                             # array module of the vectors and plan buffers (NumPy in the CPU back end)

    def __init__(self, A1, A2, K=None, J=1.0, log=print, build=True, Stot=0, part=None, owned=None, host=None, plan='fast', alloc=True):
        t0 = time.time()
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
                    dev[id(v)] = self.xp.asarray(np.ascontiguousarray(v), dtype=np.float64)
                self.Adev[pa][key] = dev[id(v)]
        nb = len(H.blocks)
        self.boff = np.array([o for _, _, o in H.blocks], np.int64)
        self.bdims = np.array([sh for _, sh, _ in H.blocks], np.int32)
        chunk = 4096
        cb, cs = [], []
        for b, (_, sh, _) in enumerate(H.blocks):
            n = sh[0] * sh[1] * sh[2]
            for s0 in range(0, n, chunk):
                cb.append(b); cs.append(s0)
        self.chunk = chunk
        self.h_cblk, self.h_cstart = np.array(cb, np.int32), np.array(cs, np.int64)
        if self.xp is cp:
            self.d_boff, self.d_dims = cp.asarray(self.boff), cp.asarray(self.bdims.ravel())
            self.d_cblk, self.d_cstart = cp.asarray(self.h_cblk), cp.asarray(self.h_cstart)
            self._k = cp.RawModule(code=_RELAYOUT).get_function('relayout')
        self.log(f'su2ed: kagome {self.N}, S = {Stot}, K = {P.ks[H.K]}, blocks {nb}, dim {self.dim:,} ({self.dim * 8 / 2**30:.2f} GiB per vector); '
                 f'part: n = {P.n}, m(S) = {dict(P.m)}; host set-up {time.time() - t0:.1f} s')
        if alloc:                                         # alloc=False: the caller (su2ed_dist) sets xl, yl and boff
            self.xl = self.xp.zeros(self.dim, np.float64)      # pair layout of x
            self.yl = self.xp.zeros(self.dim, np.float64)      # pair layout of the product
        if build:
            self._plan_fast() if plan == 'fast' else self._plan()

    # ------------------------------------------------------------------ layouts
    def _relayout(self, src, dst, pair, back):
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

    # ------------------------------------------------------------------ plan
    def _plan(self):
        t0 = time.time()
        H, P = self.host, self.P
        lab_of = [lab for lab, _, _ in H.blocks]
        index = H.index
        ptr = _ptr
        es = 8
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
        return gg.prepare(groups, gg.CUDA_R_64F)

    def _prepare_packed(self, s2, Tp, es):
        """Stage-2 call of one colour from its packed record (C += alpha A^T T, A^T from the reduced matrix)."""
        K = s2['keys']; mbo, n, kk, ld = (K[:, i].astype(np.int64) for i in range(4))
        return gg.prepare_arrays(1, 0, mbo, n, kk, ld, kk, mbo, K[:, 4], 1.0, s2['sizes'], np.asarray(s2['A'], np.int64),
                                 np.asarray(s2['B'], np.int64) * es + Tp, np.asarray(s2['C'], np.int64), gg.CUDA_R_64F)

    def _finalize(self, Tmax, t0, T=None):
        es = 8
        self.T = self.xp.zeros(max(Tmax, 1), np.float64) if T is None else T
        assert self.T.size >= Tmax
        Tp = _ptr(self.T)
        # finalize: T offsets -> addresses, device pointer arrays, ctypes group arrays
        self.exe = []
        nmm = [0, 0]
        for pair, s1g, s2all in self.calls:
            g1 = []
            for g in s1g:
                g['C'] = np.asarray(g['C'], np.int64) * es + Tp
                g['A'] = np.asarray(g['A'], np.int64); g['B'] = np.asarray(g['B'], np.int64)
                g1.append(g); nmm[0] += len(g['A'])
            c2 = []
            for s2 in s2all:                    # one grouped call per colour
                if s2.get('packed'):
                    if len(s2['A']):
                        c2.append(self._prepare_packed(s2, Tp, es)); nmm[1] += len(s2['A'])
                    continue
                g2 = []
                for key, v in s2.items():
                    mbo, n, kk, ldb, al = key
                    g2.append(dict(m=mbo, n=n, k=kk, lda=ldb, ldb=kk, ldc=mbo, alpha=al, beta=1.0, ta=1, tb=0,
                                   A=np.asarray(v[0], np.int64), B=np.asarray(v[1], np.int64) * es + Tp,
                                   C=np.asarray(v[2], np.int64)))
                    nmm[1] += len(v[0])
                if g2:
                    c2.append(self._prepare(g2))
            if g1:
                self.exe.append((pair, self._prepare(g1), c2))
        self.log(f'su2ed plan: {len(self.exe)} (pair, q, dS) steps, {nmm[0]:,} + {nmm[1]:,} GEMMs, T buffer {Tmax * 8 / 2**30:.2f} GiB, {sum(len(c2) for _, _, c2 in self.exe)} stage-2 calls, '
                 f'{time.time() - t0:.1f} s')

    def _plan_fast(self, pairs=PAIRS, finalize=True):
        """The plan of _plan built with array operations over all blocks at once (same calls, same order of colours).
        pairs: only these bond pairs; finalize=False: leave self.calls unfinalized and return the T size it needs."""
        t0 = time.time()
        H, P = self.host, self.P
        es = 8
        tl = list(P.tS); nt = len(tl); nk = P.nk
        assert all(tl[i + 1] - tl[i] == 2 for i in range(nt - 1))
        # spin index i+1 (0 and nt+1 are padding: every table there is zero)
        mtab = np.zeros((nt + 2, nk), np.int64); kst = np.zeros((nt + 2, nk), np.int64)
        for i, t in enumerate(tl):
            for k in range(nk):
                sl = P.kslice[t][k]; mtab[i + 1, k] = sl.stop - sl.start; kst[i + 1, k] = sl.start
        mS = np.zeros(nt + 2, np.int64); mS[1:nt + 1] = [P.m[t] for t in tl]
        tval = np.full(nt + 2, -10**6, np.int64); tval[1:nt + 1] = tl
        Aptr = np.zeros((3, nt + 2, nt + 2), np.int64)              # per part
        for pa in range(3):
            for (t, tp), arr in self.Adev[pa].items():
                Aptr[pa, tl.index(t) + 1, tl.index(tp) + 1] = _ptr(arr)
        labs = [lab for lab, _, _ in H.blocks]
        T = np.array([[tl.index(l[j][0]) + 1 for j in range(3)] for l in labs], np.int64)
        Kk = np.array([[l[j][1] for j in range(3)] for l in labs], np.int64)
        T12 = np.array([l[3] for l in labs], np.int64)
        NT, W12 = nt + 2, 4 * P.n + 8
        enc = lambda i0, k0, i1, k1, i2, k2, t12: ((((((i0 * nk + k0) * NT + i1) * nk + k1) * NT + i2) * nk + k2) * W12 + (t12 + 4))
        keys = enc(T[:, 0], Kk[:, 0], T[:, 1], Kk[:, 1], T[:, 2], Kk[:, 2], T12)
        order = np.argsort(keys); skeys = keys[order]
        def lookup(kq):
            pos = np.clip(np.searchsorted(skeys, kq), 0, len(skeys) - 1)
            return np.where(skeys[pos] == kq, order[pos], -1)
        sel_all = np.arange(len(labs)) if self.owned is None else np.array(sorted(self.owned), np.int64)
        phi = np.asarray(H.phi); xl, yl = _ptr(self.xl), _ptr(self.yl)
        # change of the output intermediate spin relative to the output third spin: all of -2S..2S (step 2); the triangle
        # filters below keep the allowed ones.  (-2, 0, 2) alone covered only S <= 1.
        d12s = tuple(range(-H.tS, H.tS + 1, 2))
        wcache = {}
        self.calls = []; Tmax = 0
        for pair in pairs:
            a, b = pair; c = 3 - a - b
            cq = H.coef.get(pair)
            for q in range(nk):
                if cq is None or abs(cq[q]) < 1e-14:
                    continue
                for dSa in (-1, 0, 1):
                    bl = sel_all
                    iai = T[bl, a]; ia = iai + dSa; kap = Kk[bl, a]; ka = P.add[kap, q]
                    Ap = Aptr[a][np.clip(ia, 0, NT - 1), iai] * ((ia >= 0) & (ia < NT))
                    mo = mtab[np.clip(ia, 0, NT - 1), ka] * ((ia >= 0) & (ia < NT))
                    keep = (Ap != 0) & (mo > 0)
                    if not keep.any():
                        continue
                    bl, iai, ia, kap, ka, Ap, mo = bl[keep], iai[keep], ia[keep], kap[keep], ka[keep], Ap[keep], mo[keep]
                    ic, kc = T[bl, c], Kk[bl, c]; ibi, kbp = T[bl, b], Kk[bl, b]
                    mi = mtab[iai, kap]; mc = mtab[ic, kc]; mb = mtab[ibi, kbp]
                    sz = mo * mc * mb; Toff = np.concatenate([[0], np.cumsum(sz)[:-1]]); Tmax = max(Tmax, int(sz.sum()))
                    # stage 1: T^T (mc mb x mo) = X^T (mc mb x mi) @ Asub^T (mi x mo); groups by (m, n, k, ldb)
                    k1 = np.stack([mc * mb, mo, mi, mS[iai]], 1)
                    u1, inv1 = UNIQUE_ROWS(k1)
                    A1 = xl + (self.boff if getattr(self, 'boff_in', None) is None else self.boff_in)[bl] * es   # inputs may live elsewhere
                    B1 = Ap + (kst[ia, ka] * mS[iai] + kst[iai, kap]) * es
                    s1g = []
                    for gi, (kk, ix) in enumerate(zip(u1, _split_by(inv1, len(u1)))):
                        s1g.append(dict(m=int(kk[0]), n=int(kk[1]), k=int(kk[2]), lda=int(kk[0]), ldb=int(kk[3]), ldc=int(kk[0]), alpha=1.0, beta=0.0,
                                        ta=0, tb=0, A=A1[ix], B=B1[ix], C=Toff[ix]))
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
                            w = wu[inv]
                            nz = np.abs(w) >= 1e-14
                            ix, w = ix[nz], w[nz]
                            if len(ix) == 0:
                                continue
                            parts.append(dict(dsb=dSb, ix=ix, bo=bo[ix], alpha=ct[ix] * w, mbo=mbo[ix], n=mo[ix] * mc[ix], kk=mb[ix],
                                              ld=mS[ibi[ix]], A=Bp[ix] + (kst[ibc[ix], kb[ix]] * mS[ibi[ix]] + kst[ibi[ix], kbp[ix]]) * es,
                                              B=Toff[ix], C=yl + self.boff[bo[ix]] * es, row=ix))
                    if not parts:
                        self.calls.append((pair, s1g, [])); continue
                    # colours: the k-th appearance of an output block, counted in the order of _plan (dSb, then row, then t12)
                    cat = {key: np.concatenate([p[key] for p in parts]) for key in ('bo', 'alpha', 'mbo', 'n', 'kk', 'ld', 'A', 'B', 'C', 'row')}
                    seq = np.concatenate([np.full(len(p['ix']), i) for i, p in enumerate(parts)])
                    dsb = np.concatenate([np.full(len(p['ix']), p['dsb']) for p in parts])
                    o = np.lexsort((seq, cat['row'], dsb))
                    bo_o = cat['bo'][o]
                    so = np.argsort(bo_o, kind='stable'); first = np.r_[True, bo_o[so][1:] != bo_o[so][:-1]]
                    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(so)), 0))
                    col_s = np.arange(len(so)) - grp_start
                    col = np.empty(len(o), np.int64); col[o[so]] = col_s
                    s2all = []
                    ncol = int(col.max()) + 1
                    for m in _split_by(col, ncol):                # entries of each colour, in entry order
                        k2 = np.stack([cat['mbo'][m], cat['n'][m], cat['kk'][m], cat['ld'][m], cat['alpha'][m]], 1)
                        u2, inv2 = UNIQUE_ROWS(k2)
                        Am, Bm, Cm = cat['A'][m], cat['B'][m], cat['C'][m]
                        if PACKED:                                # one record per colour: group keys, sizes, pointers by group
                            oo = np.argsort(inv2, kind='stable')
                            s2all.append(dict(packed=True, keys=u2, sizes=np.bincount(inv2, minlength=len(u2)), A=Am[oo], B=Bm[oo], C=Cm[oo]))
                            continue
                        d = {}
                        for kk, ix in zip(u2, _split_by(inv2, len(u2))):
                            d[(int(kk[0]), int(kk[1]), int(kk[2]), int(kk[3]), float(kk[4]))] = (Am[ix], Bm[ix], Cm[ix])
                        s2all.append(d)
                    self.calls.append((pair, s1g, s2all))
        if not finalize:
            return Tmax
        self._finalize(Tmax, t0)

    def _split_ld(self, tblocks, lab_of, pair):
        """Stage-1 groups keyed by (m, n, k, ld of the A block)."""
        H, P = self.host, self.P
        a, b = pair; c = 3 - a - b
        groups = {}
        es = 8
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
                    hooks[1](cur, self.yl) if hooks else self._relayout(self.yl, y, cur, 1)
                hooks[0](pair, self.xl) if hooks else self._relayout(x, self.xl, pair, 0)
                self.yl.fill(0)
                cur = pair
            gg.run(c1)
            for c in c2:
                gg.run(c)
        if cur is not None:
            hooks[1](cur, self.yl) if hooks else self._relayout(self.yl, y, cur, 1)
        return y

    def lanczos(self, tol=1e-12, maxit=400, seed=7, nev=1):
        """Lowest nev Ritz values (no vectors kept)."""
        rng = np.random.default_rng(seed)
        v = cp.asarray(rng.standard_normal(self.dim))
        v /= cp.linalg.norm(v)
        vp = cp.zeros_like(v); w = cp.zeros_like(v)
        al, be = [], []
        b = 0.0; last = None; t0 = time.time()
        for it in range(maxit):
            self.matvec(v, w)
            a = float(cp.dot(v, w))
            w -= a * v
            if b:
                w -= b * vp
            al.append(a)
            b = float(cp.linalg.norm(w))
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
