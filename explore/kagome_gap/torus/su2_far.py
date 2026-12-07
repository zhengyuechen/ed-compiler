#!/usr/bin/env python3
"""Couplings two layers apart in the (j, k) layer DMRG (total spin and momentum on every bond), needed for tori in fold
order.  stage 6.  explore/dmrg/su2_dmrg.py, su2_layer.py, su2_gpu.py are used as they
are (subclasses only).

How.  The term list of the bond between layers b-1 and b gets, besides its near terms (X on b-1, Y on b),
    'arr'  the far terms (b-2, b): X sits two layers back and ARRIVES at layer b -- X = {} here, Y on layer b;
    'dep'  the far terms (b-1, b+1): X on layer b-1 DEPARTS over layer b -- Y = {} here.
With these lists the reference engine does almost everything unchanged: an arriving term couples the left block to the layer
with the same coefficient w_left as a near term, a departing term couples the layer to the right block with w_right, and the
block Hamiltonians HL, HR pick both up.  Three additions:
  1. growth to the right over layer r: the operator X of a far term (r-1, r+1), known on the left multiplets a, is carried to
     the new multiplets a' = (a s):   O'(a2' <- a1') = t_a(ja1, js, j1, ja2, j2) A[a2, s, a2']^T O(a2 <- a1) A[a1, s, a1'];
  2. growth to the left over layer r: the operator Y of (r-1, r+1) on the right multiplets b, carried to b' = (s b) with t_b;
  3. the centre at layer r: the term passes the layer,
         out[a2, s, b2] += cf w_through(ja, js, jb, ja2, jb2) O_L(a2 <- a) C[a, s, b] O_R(b2 <- b)^T.
t_a, t_b, w_through are computed from explicit Clebsch-Gordan tables like the coefficients of su2_dmrg / su2_layer.

    su2_far.py check          12-site torus (2,0),(0,2): S = 0 and 1 at K = 0, 1 against exact diagonalisation
    su2_far.py run c L t D S2 K [sweeps=9] [extra=n] [gpu=1] [out=file.json]"""
import sys, os, math, time, json
from functools import lru_cache
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, '..', '..', 'dmrg'), os.path.join(HERE, '..', '..', '..')):
    sys.path.insert(0, p)
import numpy as np
import edc.dmrg.layer as ed
import big_layers
big_layers.enable(ed, 12)
import su2_dmrg as sd
import su2_gemm
su2_gemm.install(sd)                                                    # BLAS chains instead of einsum inside su2_dmrg
from su2_dmrg import cpl, tri, _reduce
from su2_layer import unit, coupled, cg, LayerSU2
import scipy.sparse as sp


@lru_cache(None)
def t_a(ta1, ts, t1, ta2, t2):
    """<((a2 s) j2) || U(a2 <- a1) || ((a1 s) j1)>: a unit rank-1 operator on the FIRST member of (a s)."""
    if not (tri(ta1, ts, t1) and tri(ta2, ts, t2) and tri(t1, 2, t2) and tri(ta1, 2, ta2)):
        return 0.0
    U = unit(ta2, ta1); A1 = cpl(ta1, ts, t1); A2 = cpl(ta2, ts, t2)
    return _reduce([np.einsum('bsM,ba,asm->Mm', A2, U[iq], A1) for iq in range(3)], t1, t2)


@lru_cache(None)
def t_b(ts, tb1, t1, tb2, t2):
    """<((s b2) j2) || U(b2 <- b1) || ((s b1) j1)>: a unit rank-1 operator on the SECOND member of (s b)."""
    if not (tri(ts, tb1, t1) and tri(ts, tb2, t2) and tri(t1, 2, t2) and tri(tb1, 2, tb2)):
        return 0.0
    U = unit(tb2, tb1); A1 = cpl(ts, tb1, t1); A2 = cpl(ts, tb2, t2)
    return _reduce([np.einsum('sbM,bc,scm->Mm', A2, U[iq], A1) for iq in range(3)], t1, t2)


@lru_cache(None)
def w_through(tja, tjs, tjb, tjap, tjbp):
    """<((ja' js) jb', jb') 0| U(ja' ja) . U(jb' jb) |((ja js) jb, jb) 0>: a term on the left block and the right block."""
    if tjap < 0 or tjbp < 0:
        return 0.0
    A, B = unit(tjap, tja), unit(tjbp, tjb); v = coupled(tja, tjs, tjb); w = coupled(tjap, tjs, tjbp)
    if not (np.any(v) and np.any(w)):
        return 0.0
    return float(sum((-1)**q*np.einsum('abr,xa,zr,xbz->', v, A[q+1], B[-q+1], w) for q in (-1, 0, 1)))


class LayerFast(LayerSU2):
    """LayerSU2 with reduced() as matrix products (V1^T O V0 per pair of labels): the per-element loop of the reference
    takes too long for layers of 12 spins."""
    def reduced(self, op):
        d = self.kd.S; O = sp.csr_matrix((op[2], (op[0], op[1])), shape=(d, d)); out = {}
        if not hasattr(self, '_V'):
            self._V = {}
        def V(q, tm):
            if (q, tm) not in self._V:
                self._V[(q, tm)] = np.array([self.vec[(a, tm)] for a in self.by[q]]).T
            return self._V[(q, tm)]
        for q1 in self.by:
            for q0 in self.by:
                if abs(q1[0] - q0[0]) > 2 or (q1[0] == 0 and q0[0] == 0):
                    continue
                tm = min(q1[0], q0[0]); c0 = cg(q0[0], tm, 2, 0, q1[0], tm)
                if abs(c0) < 1e-12:
                    continue
                M = (V(q1, tm).T @ (O @ V(q0, tm)))/c0
                if np.abs(M).max() > 1e-11:
                    out[(q1, q0)] = M
        return out


class SU2ModelFar(sd.SU2Model):
    def __init__(self, lat):
        self.lat = lat; self.ab = ab = ed.Model(lat); self.n = n = ab.n; self.c = lat.c
        kinds = [LayerFast(kd) for kd in ab.kinds]; self.lay = [kinds[s] for s in ab.site_kind]
        self.sectors = [{q: len(ix) for q, ix in L.by.items()} for L in self.lay]
        far = {}                                                        # l -> [(cf, dk, X on layer l, Y on layer l+2)]
        for l in range(n - 2):
            if ab.far_kind[l] >= 0:
                fk = ab.fkinds[ab.far_kind[l]]
                far[l] = [(float(fk.cf[t]), int(fk.dk[t]), self.lay[l].reduced(fk.X[t]), self.lay[l+2].reduced(fk.Y[t])) for t in range(fk.NT) if fk.dm[t] == 0]
        self.terms = []; self.meta = []
        for l in range(n - 1):                                          # the bond between layers l and l+1
            bk = ab.bkinds[ab.bond_kind[l]] if lat.inter[l] else None; T = []; Mt = []
            if bk is not None:
                for t in range(bk.NT):
                    if bk.dm[t] == 0:
                        T.append((float(bk.cf[t]), int(bk.dk[t]), self.lay[l].reduced(bk.X[t]), self.lay[l+1].reduced(bk.Y[t]))); Mt.append(('near', l, t))
            for tt, (cf, dk, X, Y) in enumerate(far.get(l - 1, [])):    # (l-1, l+1): X two layers back, arrives at layer l+1
                T.append((cf, dk, {}, Y)); Mt.append(('arr', l - 1, tt))
            for tt, (cf, dk, X, Y) in enumerate(far.get(l, [])):        # (l, l+2): X on layer l, departs over layer l+1
                T.append((cf, dk, X, {})); Mt.append(('dep', l, tt))
            self.terms.append(T); self.meta.append(Mt)
        self.where = [{mt: i for i, mt in enumerate(Mt)} for Mt in self.meta]
        self.Hs = [L.Hred for L in self.lay]
        self.by_src = lambda red: {q0: [(q1, M) for (q1, qq), M in red.items() if qq == q0] for q0 in {qq for _, qq in red}}
        # far terms that pass layer r: (cf, index in the list of bond r (as 'dep'), index in the list of bond r+1 (as 'arr'))
        self.through = [[] for _ in range(n)]
        for r in range(1, n - 1):
            for tt, (cf, dk, X, Y) in enumerate(far.get(r - 1, [])):
                self.through[r].append((cf, self.where[r-1][('dep', r - 1, tt)], self.where[r][('arr', r - 1, tt)]))


class FarMixin:
    """The three additions for far terms, on top of sd.SU2DMRG or a GPU subclass of it."""
    def _through_part(self, r, C, out):
        for cf, tl, tr in self.m.through[r]:
            OL = self.OLsrc[r][tl]; OR = self.ORsrc[r+1][tr]
            for (la, q, lb), x in C.items():
                for la2, Ol in OL.get(la, ()):
                    for lb2, Or in OR.get(lb, ()):
                        k2 = (la2, q, lb2)
                        if k2 in out:
                            w = w_through(la[0], q[0], lb[0], la2[0], lb2[0])
                            if w:
                                a, s, b = x.shape
                                out[k2] += (cf*w)*((Ol @ x.reshape(a, s*b)).reshape(-1, b) @ Or.T).reshape(Ol.shape[0], s, Or.shape[0])

    def heff(self, r, C):
        out = super().heff(r, C); self._through_part(r, C, out); return out

    def _grow_left(self, r):
        super()._grow_left(r); m = self.m
        if r >= self.n - 1:
            return
        A = self.T[r]; OL = self.OL[r+1]
        for i, (kind, l, tt) in enumerate(m.meta[r]):
            if kind != 'arr':
                continue
            src = self.OL[r][m.where[r-1][('dep', l, tt)]]; O = {}       # X of (r-1, r+1) on the multiplets of bond r
            for (la2, la1), Om in src.items():
                for (la, q, L1), x1 in A.items():
                    if la != la1:
                        continue
                    for L2 in self.labels[r+1]:
                        k2 = (la2, q, L2)
                        if k2 in A:
                            w = t_a(la1[0], q[0], L1[0], la2[0], L2[0])
                            if w:
                                x2 = A[k2]; a1, s, b1 = x1.shape
                                M = w*(x2.reshape(-1, x2.shape[2]).T @ (Om @ x1.reshape(a1, s*b1)).reshape(-1, b1))
                                O[(L2, L1)] = O.get((L2, L1), 0) + M
            OL[i] = O
        self.OLsrc[r+1] = [self._src(O) for O in OL]

    def _grow_right(self, r):
        super()._grow_right(r); m = self.m
        if r <= 0:
            return
        B = self.T[r]; OR = self.OR[r]
        for i, (kind, l, tt) in enumerate(m.meta[r-1]):
            if kind != 'dep':
                continue
            src = self.OR[r+1][m.where[r][('arr', l, tt)]]; O = {}       # Y of (r-1, r+1) on the multiplets of bond r+1
            for (lb2, lb1), Om in src.items():
                for (L1, q, lb), x1 in B.items():
                    if lb != lb1:
                        continue
                    for L2 in self.labels[r]:
                        k2 = (L2, q, lb2)
                        if k2 in B:
                            w = t_b(q[0], lb1[0], L1[0], lb2[0], L2[0])
                            if w:
                                x2 = B[k2]; a1, s, b1 = x1.shape
                                M = w*(x2.reshape(x2.shape[0], -1) @ (x1.reshape(a1*s, b1) @ Om.T).reshape(a1, -1).T)
                                O[(L2, L1)] = O.get((L2, L1), 0) + M
            OR[i] = O
        self.ORsrc[r] = [self._src(O) for O in OR]


class SU2Far(FarMixin, sd.SU2DMRG):
    version = 'su2-far-host'

    def _grow_left(self, r):
        t0 = time.perf_counter(); super()._grow_left(r); self.t_env = getattr(self, 't_env', 0.0) + time.perf_counter() - t0

    def _grow_right(self, r):
        t0 = time.perf_counter(); super()._grow_right(r); self.t_env = getattr(self, 't_env', 0.0) + time.perf_counter() - t0


def gpu_class(env=False):
    """env=True: environments grown on the device (su2_gpu.SU2GPU1, grow_left_dev / grow_right_dev); the far parts are added
    on the host by FarMixin after them, as in the host engine.  The (j, k) GPU engine (su2_gpu.SU2GPU: layer solves on the device, moves and environments on the host) with the far
    terms: the left and right parts come from the term lists; the through term is added on the device block by block.
    FAR_ENV=dev (default; env=True engine): the far operators of the environment growth (FarMixin._grow_left/_grow_right, kept
    as the host reference, FAR_ENV=host) are carried on the device, one GEMM per (term, L2, L1) over the stacked blocks
    (48-site torus, D = 4000, one closing sweep: environments 80 -> 14 s, sweep 247 -> 187 s, energies equal to 8e-15; a test run).
    FAR_THROUGH=stacked (default): the through term as two stacked GEMM layers like the near terms, Y = U_lb1 (cf O_R^T) per
    (term, lb1, lb2), a weighted gather of Y into M-layout stacks S_la2, then out_la2 += [O_L ...] S_la2, with Y and S in the
    near-term scratch SR and SL (zeroed where needed); 2.1 instead of 4.6 TFLOP per product on the largest layers at D = 4000; closing sweep 171.2 -> 134.2 s, pool peak 64.9 -> 52.0 GiB, energies equal to 8e-15.
    FAR_THROUGH=slab or ulayout: the earlier paths, per multiplet slab of the M layout or per item in the U layout (~24 TF/s).
    far_dev_check.py compares all of them with the host references."""
    import su2_gpu as sg
    cp = sg.cp
    if sg.EMULATE and not hasattr(cp, 'get_default_memory_pool'):
        class _EmulatedPool:
            def total_bytes(self):
                return 0
            def free_all_blocks(self):
                pass
        cp.get_default_memory_pool = lambda: _EmulatedPool()

    import ctypes

    def _cublas():
        cp.cuda.device.get_cublas_handle(); names = ['libcublas.so.12', 'libcublas.so.13', 'libcublas.so']
        try:
            names = [l.split()[-1] for l in open('/proc/self/maps') if 'libcublas.so' in l and 'Lt' not in l][:1] + names
        except OSError:
            pass
        for nm in names:
            try:
                L_ = ctypes.CDLL(nm); f_ = L_.cublasDgemmGroupedBatched
            except (OSError, AttributeError):
                continue
            f_.argtypes = [ctypes.c_void_p]*14 + [ctypes.c_int, ctypes.c_void_p]; f_.restype = ctypes.c_int
            return L_
        raise RuntimeError('cublasDgemmGroupedBatched not found')

    class Grouped:
        """C (m x n) = A (m x k) B (k x n), row-major, given by pointers and row strides; problems sorted so that each group
        has one shape and one set of strides (one problem may also form its own group)."""
        LIB = None

        def __init__(self, P, beta=0):
            P = np.asarray(P, dtype=np.int64).reshape(-1, 9); P = P[(P[:, 6] > 0) & (P[:, 7] > 0) & (P[:, 8] > 0)]; self.n = len(P)
            self.ng = 0
            if not self.n:
                return
            Grouped.LIB = Grouped.LIB or _cublas()
            key = P[:, [6, 7, 8, 1, 3, 5]]; o = np.lexsort(key.T[::-1]); P = P[o]; key = key[o]
            cut = np.concatenate([[True], np.any(key[1:] != key[:-1], axis=1)]); first = np.nonzero(cut)[0]; gs = np.diff(np.concatenate([first, [self.n]]))
            G = P[first]; i32 = lambda a: np.ascontiguousarray(a, dtype=np.int32); self.ng = len(gs)
            self.h = dict(ta=np.zeros(self.ng, np.int32), tb=np.zeros(self.ng, np.int32), m=i32(G[:, 7]), nn=i32(G[:, 6]), k=i32(G[:, 8]), lda=i32(G[:, 3]), ldb=i32(G[:, 1]),
                          ldc=i32(G[:, 5]), al=np.ones(self.ng), be=np.full(self.ng, beta, dtype=np.float64), gs=i32(gs))
            self.Ap = cp.asarray(P[:, 2].astype(np.uint64)); self.Bp = cp.asarray(P[:, 0].astype(np.uint64)); self.Cp = cp.asarray(P[:, 4].astype(np.uint64))

        def __call__(self):
            if not self.n:
                return
            h = self.h; Pp = lambda a: ctypes.c_void_p(a.ctypes.data)
            st = Grouped.LIB.cublasDgemmGroupedBatched(ctypes.c_void_p(cp.cuda.device.get_cublas_handle()), Pp(h['ta']), Pp(h['tb']), Pp(h['m']), Pp(h['nn']), Pp(h['k']), Pp(h['al']),
                                                      ctypes.c_void_p(self.Ap.data.ptr), Pp(h['lda']), ctypes.c_void_p(self.Bp.data.ptr), Pp(h['ldb']), Pp(h['be']),
                                                      ctypes.c_void_p(self.Cp.data.ptr), Pp(h['ldc']), self.ng, Pp(h['gs']))
            if st != 0:
                raise RuntimeError(f'cublasDgemmGroupedBatched returned {st}')

    class ProductFar(sg.Product):
        """The through term in three batched steps (FAR_BATCHED, default): (A) T_g[rows (a2, s), cols of item i] = O_L,i C_i[:, slab s] for every
        item i of output block g and every multiplet s of the layer (one grouped call, every product writes its own region);
        (B) R_g = T_g (D2 s x K_g) . W_g (K_g x B2), W_g = [w_i O_R,i^T stacked], one product per output block (one grouped call);
        (C) R_g added into the output block by a block-gather plan of su2_gpu (each output block exactly once, one wave).
        FAR_BATCHED=0: the earlier loop over items, one product pair per item (kept as the reference)."""
        batched = os.environ.get('FAR_BATCHED', '1') == '1'

        def __init__(self, eng, r, prof=None, parts=('left', 'right')):
            if type(self).batched and os.environ.get('FAR_THROUGH', 'stacked') == 'stacked':
                self.zero_scratch = True                               # SL / SR hold the stacked Y and S between near-term uses
            super().__init__(eng, r, prof, parts); L = self.lay; ns = eng.m.sectors[r]; Dl, Dr = eng.D[r], eng.D[r+1]; self.thr = []
            self.batched = type(self).batched                          # fixed per product (the class default can change later)
            if self.batched and os.environ.get('FAR_THROUGH', 'stacked') == 'stacked':
                self._init_stacked(eng, r)
                return
            groups = {}
            for cf, tl, tr in eng.m.through[r]:
                OL = eng.OLsrc[r][tl]; OR = eng.ORsrc[r+1][tr]
                for (la, q, lb) in L.keys:
                    for la2, Ol in OL.get(la, ()):
                        for lb2, Or in OR.get(lb, ()):
                            if (la2, q, lb2) in L.coff:
                                w = w_through(la[0], q[0], lb[0], la2[0], lb2[0])
                                if w:
                                    groups.setdefault((la2, q, lb2), []).append((la, lb, cf*w, Ol, Or))
            if not self.batched:
                for (la2, q, lb2), items in groups.items():
                    for la, lb, w, Ol, Or in items:
                        self.thr.append((L.Moff[la], Dl[la], L.C[la], L.coff[(la, q, lb)], ns[q], Dr[lb], L.Moff[la2], Dl[la2], L.C[la2], L.coff[(la2, q, lb2)], Dr[lb2], w,
                                         cp.asarray(np.ascontiguousarray(Ol)), cp.asarray(np.ascontiguousarray(Or.T))))
                return
            self.nthr = len(groups)
            if not groups:
                return
            if os.environ.get('FAR_THROUGH', 'stacked') == 'ulayout':
                self.ulayout = True
                # empty blocks contribute nothing; they must not reach the grouped calls, which drop problems with a zero
                # dimension: the Z rows of an item with B1 = 0 would then stay unwritten (cp.empty) and be read by step B
                groups = {g: [it for it in items if Dl[it[0]] and Dr[it[1]]] for g, items in groups.items() if Dl[g[0]] and ns[g[1]] and Dr[g[2]]}
                groups = {g: items for g, items in groups.items() if items}
                if not groups:
                    self.nthr = 0; self.ulayout = False
                    return
                budget = max(1, int(float(os.environ.get('FAR_TB_GIB', '2'))*2**30/8))
                chunks, chunk, size = [], [], 0
                for g, items in groups.items():
                    n = sum(Dl[la] for la, _, _, _, _ in items)*ns[g[1]]*Dr[g[2]]
                    if n > budget:
                        raise ValueError(f'FAR_TB_GIB too small for through output block: {n*8} bytes')
                    if chunk and size+n > budget:
                        chunks.append(chunk); chunk, size = [], 0
                    chunk.append((g, items, size)); size += n
                if chunk:
                    chunks.append(chunk)
                self.Z = cp.empty(max(1, max(o+sum(Dl[la] for la, _, _, _, _ in it)*ns[g[1]]*Dr[g[2]] for ch in chunks for g, it, o in ch)))
                nr = sum(Dl[g[0]]*ns[g[1]]*Dr[g[2]] for g in groups)
                self.Rb = cp.zeros(max(1, nr)); self.plan = sg.Plan(); one = np.ones((1, 1))
                self.keep = []; self.ops = []; self.gA = []; self.gB = []; ro = 0
                for ch in chunks:
                    PA, PB, ops = [], [], []
                    for g, items, zo in ch:
                        la2, q, lb2 = g; s = ns[q]; B2 = Dr[lb2]; D2 = Dl[la2]
                        gl = cp.asarray(np.ascontiguousarray(np.hstack([Ol for _, _, _, Ol, _ in items])))
                        self.keep.append(gl); K = gl.shape[1]; off = 0
                        for la, lb, w, Ol, Or in items:
                            D1, B1 = Dl[la], Dr[lb]
                            W = cp.asarray(np.ascontiguousarray(w*Or.T)); self.keep.append(W)
                            uo = L.Uoff[lb] + L.roff[(la, q, lb)]*B1
                            ops.append((uo, D1, s, B1, B2, W, zo+off*s*B2))
                            if not sg.EMULATE:
                                PA.append((self.U.data.ptr+8*uo, B1, W.data.ptr, B2, self.Z.data.ptr+8*(zo+off*s*B2), B2, D1*s, B2, B1))
                            off += D1
                        ops.append((gl, zo, K, s*B2, ro, D2))
                        if not sg.EMULATE:
                            PB.append((gl.data.ptr, K, self.Z.data.ptr+8*zo, s*B2, self.Rb.data.ptr+8*ro, s*B2, D2, s*B2, K))
                        self.plan.add(L.Moff[la2]+L.coff[g], L.C[la2], 0, ro, s*B2, 0, D2, s*B2, one)
                        ro += D2*s*B2
                    self.ops.append(ops)
                    if not sg.EMULATE:
                        self.gA.append(Grouped(PA)); self.gB.append(Grouped(PB))
                self.plan.upload(); self.nchunks = len(chunks)
                counts = (sum(len(it) for it in groups.values()), len(groups))
                if sg.EMULATE:
                    keys_a, keys_b, slab_a, slab_b = set(), set(), set(), set()
                    for g, items in groups.items():
                        la2, q, lb2 = g; s, B2, D2 = ns[q], Dr[lb2], Dl[la2]
                        ku = sum(Dl[la] for la, _, _, _, _ in items)
                        ks = sum(Dr[lb] for _, lb, _, _, _ in items)
                        keys_b.add((D2, s*B2, ku, ku, s*B2, s*B2))
                        slab_b.add((D2*s, B2, ks, ks, B2, B2))
                        for la, lb, _, _, _ in items:
                            D1, B1 = Dl[la], Dr[lb]
                            keys_a.add((D1*s, B2, B1, B1, B2, B2))
                            slab_a.add((D2, B1, D1, D1, L.C[la], s*ks))
                    ng = (len(keys_a), len(keys_b)) if len(chunks) == 1 else ('unavailable', 'unavailable')
                else:
                    ng = (sum(x.ng for x in self.gA), sum(x.ng for x in self.gB))
                print(f'far through layer {r}: ulayout problems {counts}, groups {ng}, chunks {len(chunks)}', flush=True)
                if sg.EMULATE:
                    slab_problems = sum(ns[g[1]]*len(items) for g, items in groups.items())
                    print(f'  slab problems {(slab_problems, len(groups))}, estimated groups {(len(slab_a), len(slab_b))}; cuBLAS not executed', flush=True)
                return
            # sizes and offsets of T_g, W_g, R_g
            toff, woff, roff = {}, {}, {}; nt = nw = nr = 0
            for g, items in groups.items():
                la2, q, lb2 = g; s = ns[q]; K = sum(Dr[lb] for _, lb, _, _, _ in items)
                toff[g] = nt; nt += Dl[la2]*s*K; woff[g] = nw; nw += K*Dr[lb2]; roff[g] = nr; nr += Dl[la2]*s*Dr[lb2]
            Wh = np.zeros(max(1, nw))
            for g, items in groups.items():
                c = 0; B2 = Dr[g[2]]
                for la, lb, w, Ol, Or in items:
                    B1 = Dr[lb]; Wh[woff[g] + c*B2: woff[g] + (c + B1)*B2] = (w*Or.T).ravel(); c += B1
            # T_g in chunks of output blocks that share one buffer of at most FAR_TB_GIB (default 2 GiB; one chunk when everything fits,
            # which is the earlier single call): the chunks run one after the other on one stream, and every chunk writes all of its
            # T_g (beta 0) before reading it, so no clearing is needed (Tb was 7.5 GiB at 2000 multiplets on 48 sites)
            budget = max(1, int(float(os.environ.get('FAR_TB_GIB', '2'))*2**30/8)); chunks = [[]]; cn = 0; tsz = {}
            for g, items in groups.items():
                tsz[g] = Dl[g[0]]*ns[g[1]]*sum(Dr[lb] for _, lb, _, _, _ in items)
                if chunks[-1] and cn + tsz[g] > budget:
                    chunks.append([]); cn = 0
                toff[g] = cn; cn += tsz[g]; chunks[-1].append(g)
            ntmax = max(sum(tsz[g] for g in ch) for ch in chunks)
            self.Tb = cp.zeros(max(1, ntmax)); self.Wd = cp.asarray(Wh); self.Rb = cp.zeros(max(1, nr)); self.Mx = cp.empty(self.n)
            uniq = {}                                                  # one device copy per distinct O_L (items share them)
            for items in groups.values():
                for it in items:
                    if id(it[3]) not in uniq:
                        uniq[id(it[3])] = cp.asarray(np.ascontiguousarray(it[3]))
            self.Ols = list(uniq.values())                             # kept alive for the pointers
            d = 8; tb, rb, wb, xb = self.Tb.data.ptr, self.Rb.data.ptr, self.Wd.data.ptr, self.Mx.data.ptr; self.plan = sg.Plan(); one = np.ones((1, 1))
            self.gA, self.gB = [], []
            for ch in chunks:
                PA, PB = [], []
                for g in ch:
                    items = groups[g]; la2, q, lb2 = g; s = ns[q]; D2 = Dl[la2]; B2 = Dr[lb2]; K = sum(Dr[lb] for _, lb, _, _, _ in items); c = 0
                    for la, lb, w, Ol, Or in items:
                        D1, B1, C1 = Dl[la], Dr[lb], L.C[la]; ob = L.Moff[la] + L.coff[(la, q, lb)]; olp = uniq[id(Ol)].data.ptr
                        for si in range(s):                               # T_g[(a2, si), c:c+B1] = O_L (D2 x D1) . C[:, slab si] (D1 x B1)
                            PA.append((olp, D1, xb + d*(ob + si*B1), C1, tb + d*(toff[g] + si*K + c), s*K, D2, B1, D1))
                        c += B1
                    PB.append((tb + d*toff[g], K, wb + d*woff[g], B2, rb + d*roff[g], B2, D2*s, B2, K))
                    self.plan.add(L.Moff[la2] + L.coff[g], L.C[la2], 0, roff[g], s*B2, 0, D2, s*B2, one)
                self.gA.append(Grouped(PA)); self.gB.append(Grouped(PB))
            self.nchunks = len(chunks); self.plan.upload()
            print(f'far through layer {r}: slab problems {(sum(x.n for x in self.gA), sum(x.n for x in self.gB))}, groups {(sum(x.ng for x in self.gA), sum(x.ng for x in self.gB))}, chunks {len(chunks)}', flush=True)

        def _init_stacked(self, eng, r):
            L = self.lay; Dl, Dr = eng.D[r], eng.D[r+1]; ns = eng.m.sectors[r]
            # Build only blocks that have at least one nonzero recoupling contribution.
            terms = []
            for cf, tl, tr in eng.m.through[r]:
                OL, OR = eng.OLsrc[r][tl], eng.ORsrc[r+1][tr]
                right = {(lb1, lb2): O for lb1 in L.R for lb2, O in OR.get(lb1, ()) if Dr.get(lb2, 0)}
                blocks = {}; used = set()
                for la1 in L.L:
                    for la2, Ol in OL.get(la1, ()):
                        if la2 not in L.C or not Dl[la2]:
                            continue
                        moves = []
                        for q, lb2 in L.cols[la2]:
                            for lb1 in L.R:
                                if (lb1, lb2) not in right or (la1, q, lb1) not in L.roff:
                                    continue
                                w = w_through(la1[0], q[0], lb1[0], la2[0], lb2[0])
                                if w:
                                    moves.append((q, lb1, lb2, w)); used.add((lb1, lb2))
                        if moves:
                            blocks.setdefault(la2, []).append((la1, Ol, moves))
                if blocks:
                    ys = sum(L.Rr[b1]*Dr[b2] for b1, b2 in used)
                    ss = sum(sum(Dl[a1] for a1, _, _ in bl)*L.C[a2] for a2, bl in blocks.items())
                    terms.append((cf, right, blocks, used, ys, ss))
            # A term is indivisible. A too-large term gets a dedicated pair of buffers.
            chunks = []; cur = []; ny = nz = 0
            for term in terms:
                y, z = term[4:]
                if cur and (ny+y > self.SR.size or nz+z > self.SL.size):
                    chunks.append(cur); cur = []; ny = nz = 0
                cur.append(term); ny += y; nz += z
            if cur:
                chunks.append(cur)
            self.stacked = []; flops_y = flops_s = nY = nG = nmoves = nzero = 0; peakY = peakS = 0; dedicated = 0
            for chunk in chunks:
                ny = sum(t[4] for t in chunk); nz = sum(t[5] for t in chunk)
                peakY = max(peakY, ny); peakS = max(peakS, nz)
                fallback = ny > self.SR.size or nz > self.SL.size
                Y = cp.empty(max(1, ny)) if fallback else self.SR
                S = cp.empty(max(1, nz)) if fallback else self.SL
                dedicated += int(fallback); plan = sg.Plan(); yop = []; lop = []; keep = []; py = []; pl = []
                yoff = {}; off = 0
                for ti, (cf, right, blocks, used, _, _) in enumerate(chunk):
                    for b1, b2 in sorted(used):
                        B1, B2, R = Dr[b1], Dr[b2], L.Rr[b1]
                        W = cp.asarray(np.ascontiguousarray(cf*right[b1, b2].T)); keep.append(W)
                        yoff[ti, b1, b2] = off; uo = L.Uoff[b1]
                        yop.append((uo, R, B1, B2, W, off))
                        if not sg.EMULATE:
                            py.append((self.U.data.ptr+8*uo, B1, W.data.ptr, B2, Y.data.ptr+8*off, B2, R, B2, B1))
                        off += R*B2; flops_y += 2*R*B1*B2; nY += 1
                off = 0
                for la2 in L.L:
                    rows = [(ti, la1, Ol, moves) for ti, (_, _, blocks, _, _, _) in enumerate(chunk)
                            for la1, Ol, moves in blocks.get(la2, ())]
                    if not rows:
                        continue
                    C, D2 = L.C[la2], Dl[la2]; K = sum(Dl[a1] for _, a1, _, _ in rows)
                    GL = cp.asarray(np.ascontiguousarray(np.hstack([Ol for _, _, Ol, _ in rows]))); keep.append(GL)
                    ro = 0
                    for ti, la1, Ol, moves in rows:
                        D1 = Dl[la1]; cov = set()
                        for q, b1, b2, w in moves:
                            B2 = Dr[b2]; width = ns[q]*B2
                            dst = off + ro*C + L.coff[la2, q, b2]
                            src = yoff[ti, b1, b2] + L.roff[la1, q, b1]*B2
                            plan.add(dst, C, 0, src, width, 0, D1, width, np.array([[w]])); nmoves += 1; cov.add((q, b2))
                        for q, b2 in L.cols[la2]:                       # S lives in scratch: blocks no move covers are written 0
                            if (q, b2) not in cov:
                                plan.add_zero(off + ro*C + L.coff[la2, q, b2], C, D1, ns[q]*Dr[b2]); nzero += 1
                        ro += D1
                    lop.append((GL, off, K, C, L.Moff[la2], D2))
                    if not sg.EMULATE:
                        pl.append((GL.data.ptr, K, S.data.ptr+8*off, C, self.out.data.ptr+8*L.Moff[la2], C, D2, C, K))
                    off += K*C; flops_s += 2*D2*K*C; nG += 1
                assert off == nz
                plan.upload()
                self.stacked.append((Y, S, nz, plan, yop, lop, keep, None if sg.EMULATE else Grouped(py), None if sg.EMULATE else Grouped(pl, beta=1)))
            print(f'far through layer {r}: stacked problems {(nY, nG)}, gathers {nmoves}, zero blocks {nzero}, groups {len(chunks)}, flops {(flops_y, flops_s)}, peak Y/S bytes {(8*peakY, 8*peakS)}, SR/SL bytes {(8*self.SR.size, 8*self.SL.size)}, dedicated groups {dedicated}', flush=True)

        def _apply_stacked(self, out):
            for Y, S, size, plan, yop, lop, keep, gy, gl in self.stacked:
                if sg.EMULATE:
                    for uo, R, B1, B2, W, off in yop:
                        Y[off:off+R*B2] = (self.U[uo:uo+R*B1].reshape(R, B1) @ W).ravel()
                else:
                    gy()
                plan.run(Y, S, False)                               # also writes 0 to the blocks no move covers
                if sg.EMULATE:
                    for GL, off, K, C, oo, D2 in lop:
                        out[oo:oo+D2*C].reshape(D2, C)[:] += GL @ S[off:off+K*C].reshape(K, C)
                else:
                    gl()

        def apply(self, x):
            out = super().apply(x)                                     # sl / sr write every block of SL / SR (zero_scratch)
            if hasattr(self, 'stacked'):
                self._apply_stacked(out)
                return out
            if getattr(self, 'ulayout', False):
                if sg.EMULATE:
                    for ops in self.ops:
                        for op in ops:
                            if len(op) == 7:
                                uo, D1, s, B1, B2, W, zo = op
                                self.Z[zo:zo+D1*s*B2] = (self.U[uo:uo+D1*s*B1].reshape(D1*s, B1) @ W).ravel()
                            else:
                                gl, zo, K, width, ro, D2 = op
                                self.Rb[ro:ro+D2*width] = (gl @ self.Z[zo:zo+K*width].reshape(K, width)).ravel()
                else:
                    for gA, gB in zip(self.gA, self.gB):
                        gA(); gB()
                self.plan.run(self.Rb, out, True)
                return out
            if self.batched:
                if getattr(self, 'nthr', 0):
                    self.Mx[...] = x
                    for gA, gB in zip(self.gA, self.gB):
                        gA(); gB()
                    self.plan.run(self.Rb, out, True)
                return out
            for (o1, D1, C1, c1, s, B1, o2, D2, C2, c2, B2, w, Ol, OrT) in self.thr:
                blk = x[o1:o1 + D1*C1].reshape(D1, C1)[:, c1:c1 + s*B1]
                y = ((Ol @ blk).reshape(D2*s, B1) @ OrT).reshape(D2, s*B2)
                out[o2:o2 + D2*C2].reshape(D2, C2)[:, c2:c2 + s*B2] += w*y
            return out

    class SU2FarGPU(FarMixin, sg.SU2GPU):
        version = 'su2-far-solve'

        def _grow_left(self, r):
            t0 = time.perf_counter(); super()._grow_left(r); self.t_env = getattr(self, 't_env', 0.0) + time.perf_counter() - t0

        def _grow_right(self, r):
            t0 = time.perf_counter(); super()._grow_right(r); self.t_env = getattr(self, 't_env', 0.0) + time.perf_counter() - t0

        def solve(self, r, tol=1e-6, maxit=40):
            saved = sg.Product; sg.Product = ProductFar
            try:
                return sg.SU2GPU.solve(self, r, tol, maxit)
            finally:
                sg.Product = saved

    class SU2FarGPU1(FarMixin, sg.SU2GPU1):
        version = ('su2-far-' + (os.environ.get('FAR_THROUGH', 'stacked') if os.environ.get('FAR_BATCHED', '1') == '1' else 'loop')
                   + ('+hostenv' if os.environ.get('FAR_ENV', 'dev') == 'host' else ''))   # was su2-far-gpu-v1-env (renamed 2026-11-28)

        def _far_grow_dev(self, r, left):
            """Carry far operators across the canonical tensor, retaining host keys."""
            m = self.m
            if (left and r >= self.n - 1) or (not left and r <= 0):
                return
            layout = sg.Layout(self, r)
            tensor = cp.asarray(layout.to_M(self, self.T[r]))
            A = {}
            for (la, q, lb), host in self.T[r].items():
                d, s, b = host.shape
                start = layout.Moff[la]
                A[(la, q, lb)] = tensor[start:start+d*layout.C[la]].reshape(d, layout.C[la])[:, layout.coff[(la, q, lb)]:layout.coff[(la, q, lb)]+s*b].reshape(d, s, b)
            meta = m.meta[r if left else r-1]
            dest = self.OL[r+1] if left else self.OR[r]
            for i, (kind, l, tt) in enumerate(meta):
                if kind != ('arr' if left else 'dep'):
                    continue
                src = (self.OL[r][m.where[r-1][('dep', l, tt)]] if left else
                       self.OR[r+1][m.where[r][('arr', l, tt)]])
                groups = {}
                for (old2, old1), Om in src.items():
                    Od = cp.asarray(np.ascontiguousarray(Om))
                    for (la, q, lb), x1 in A.items():
                        if (la if left else lb) != old1:
                            continue
                        Y0 = None                                       # O A_1 (left) or A_1 O^T (right): the same for every L2
                        for L2 in self.labels[r+1 if left else r]:
                            k2 = (old2, q, L2) if left else (L2, q, old2)
                            if k2 not in A:
                                continue
                            L1 = lb if left else la
                            w = (t_a(old1[0], q[0], L1[0], old2[0], L2[0]) if left else
                                 t_b(q[0], old1[0], L1[0], old2[0], L2[0]))
                            if not w:
                                continue
                            x2 = A[k2]; a1, s, b1 = x1.shape
                            if Y0 is None:
                                Y0 = ((Od @ x1.reshape(a1, s*b1)).reshape(-1, b1) if left else
                                      (x1.reshape(a1*s, b1) @ Od.T).reshape(a1, -1).T)
                            X = x2.reshape(-1, x2.shape[2]).T if left else x2.reshape(x2.shape[0], -1)
                            groups.setdefault((L2, L1), []).append((X, w*Y0))
                dest[i] = {key: cp.asnumpy(cp.concatenate([x for x, _ in pairs], axis=1) @
                                           cp.concatenate([y for _, y in pairs], axis=0))
                           for key, pairs in groups.items()}
            if left:
                self.OLsrc[r+1] = [self._src(O) for O in dest]
            else:
                self.ORsrc[r] = [self._src(O) for O in dest]

        def _product_class(self, r, batched):
            ProductFar.batched = batched
            try:
                return ProductFar(self, r, {})
            finally:
                ProductFar.batched = os.environ.get('FAR_BATCHED', '1') == '1'

        def solve(self, r, tol=1e-6, maxit=40):
            """The Lanczos of su2_gpu (all Krylov vectors, full re-orthogonalisation) when maxit vectors fit in SU2_KRYLOV_GIB
            (default 8 GiB), otherwise the two-vector Lanczos of the ED engine (edc.hubbard.sym.lanczos, Paige form): a first pass
            for the coefficients and the stop, a replay of the same products for the Ritz vector (memory 4 vectors; twice the
            products; no re-orthogonalisation).  40 vectors were 13 GiB at 2000 multiplets on 48 sites."""
            lay = sg.Layout(self, r); n = lay.n; m = min(maxit, n)
            if m*n*8 <= float(os.environ.get('SU2_KRYLOV_GIB', '8'))*2**30:
                saved = sg.Product; sg.Product = ProductFar
                try:
                    return sg.SU2GPU.solve(self, r, tol, maxit)
                finally:
                    sg.Product = saved
                    if os.environ.get('SU2_FREE_POOL', '1') == '1':       # give cached blocks back after every solve: sizes change
                        cp.get_default_memory_pool().free_all_blocks()   # from layer to layer and the cache fragments (OOM at 3000)
            t00 = time.perf_counter(); H = ProductFar(self, r, self.prof); L = H.lay
            v0 = cp.asarray(L.to_M(self, self.T[r])); v0 /= cp.linalg.norm(v0)
            if self.noise > 0:
                xi = cp.asarray(self.rng.standard_normal(n)); v0 = v0 + (self.noise/float(cp.linalg.norm(xi)))*xi; v0 /= cp.linalg.norm(v0)

            def step(v, vp, bp):
                w = H.apply(v).copy(); self.stats['products'] += 1; a = float(v @ w); w -= a*v
                if vp is not None:
                    w -= bp*vp
                return a, w
            al, be = [], []; v, vp, bp = v0, None, 0.0; E = None; y = np.array([1.0])
            for it in range(m):
                a, w = step(v, vp, bp); al.append(a); b = float(cp.linalg.norm(w))
                ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
                if b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or it + 1 == m:
                    break
                be.append(b); vp, v, bp = v, w/b, b
            x = float(y[0])*v0; v, vp, bp = v0, None, 0.0                # replay: the same products, accumulating sum_k y_k v_k
            for k in range(1, len(y)):
                a, w = step(v, vp, bp); vp, v, bp = v, w/be[k-1], be[k-1]; x += float(y[k])*v
            x /= cp.linalg.norm(x); self.T[r] = L.from_M(self, cp.asnumpy(x))
            self.peak = max(self.peak, cp.get_default_memory_pool().total_bytes()); self.stats['two_vector_solves'] = self.stats.get('two_vector_solves', 0) + 1
            del H; self.stats['t_solve'] += time.perf_counter() - t00
            if os.environ.get('SU2_FREE_POOL', '1') == '1':
                cp.get_default_memory_pool().free_all_blocks()
            return E

        def _grow_left(self, r):
            t0 = time.perf_counter()
            if os.environ.get('FAR_ENV', 'dev') == 'host' or not hasattr(self, 'prof'):
                super()._grow_left(r)
            else:
                sg.SU2GPU1._grow_left(self, r); self._far_grow_dev(r, True)
            self.t_env = getattr(self, 't_env', 0.0) + time.perf_counter() - t0

        def _grow_right(self, r):
            t0 = time.perf_counter()
            if os.environ.get('FAR_ENV', 'dev') == 'host' or not hasattr(self, 'prof'):
                super()._grow_right(r)
            else:
                sg.SU2GPU1._grow_right(self, r); self._far_grow_dev(r, False)
            self.t_env = getattr(self, 't_env', 0.0) + time.perf_counter() - t0
    return SU2FarGPU1 if env else SU2FarGPU


def run(lat, D, S2, K, sweeps=9, extra=0, gpu=False, seed=0, log=print, tol=3e-5, gpu_env=False):
    t0 = time.perf_counter(); model = SU2ModelFar(lat); tm = time.perf_counter() - t0
    cls = gpu_class(gpu_env) if gpu else SU2Far; eng = cls(model, S2, K, seed=seed); alphas = list(sd.ALPHAS)[:sweeps] + [0.0]*max(0, sweeps - len(sd.ALPHAS)); rows = []
    sched = [(max(min(D, 64), D//4), 1e-2, tol, 1e-2), (max(min(D, 64), D//2), 1e-2, tol, 1e-2)] + [(D, al, tol if al > 0 else tol/30, 0.0) for al in alphas] + [(D, 0.0, 1e-6, 0.0)]*extra
    log(f'{lat.name}: S = {S2/2:g}, K = {K}, D = {D} multiplets, engine {cls.version}; model {tm:.1f} s; layer multiplets {[len(L.mult) for L in model.lay]}')
    for sw, (Dw, al, tl, noise) in enumerate(sched):
        ts = time.perf_counter(); E = eng.sweep(Dw, al, tl, noise); te = time.perf_counter()
        rows.append(dict(sweep=sw + 1, D=Dw, expansion=al, E=E, seconds=te - ts, multiplets=max(eng.bond_multiplets()), states=max(eng.bond_states()), discarded=eng.stats['truncation']))
        log(f'  sweep {sw+1:2d} D={Dw:5d} exp={al:.0e}: E = {E:.10f} | {te-ts:7.2f} s | largest bond {rows[-1]["multiplets"]} multiplets = {rows[-1]["states"]} states | discarded {rows[-1]["discarded"]:.1e}')
    return E, eng, rows, tm


if __name__ == '__main__':
    from torus_layers import kagome_torus
    if sys.argv[1] == 'check':
        gpu = len(sys.argv) > 2 and sys.argv[2] in ('gpu', 'gpuenv'); genv = len(sys.argv) > 2 and sys.argv[2] == 'gpuenv'; lat = kagome_torus(2, 2, ed=ed); worst = 0.0
        for (S2, K), ex in {(0, 0): -5.444875216972, (0, 1): -5.165293465443, (2, 0): -5.062206850847, (2, 1): -5.062206850847}.items():
            E, eng, rows, _ = run(lat, 64, S2, K, gpu=gpu, gpu_env=genv, log=lambda s: None); worst = max(worst, abs(E - ex))
            print(f'12 sites, S = {S2//2}, K = {K}: {E:.12f}, exact {ex:.12f}, difference {E-ex:+.1e}', flush=True)
        assert worst < 1e-8; print('ok'); sys.exit()
    if sys.argv[1] == 'pcheck':                                        # su2_far.py pcheck c L t S2 K D: device product (batched and loop) against the host heff, every layer
        c, L, t, S2, K, D = (int(v) for v in sys.argv[2:8]); lat = kagome_torus(c, L, t, ed=ed); model = SU2ModelFar(lat); cls = gpu_class(True)
        eng = cls(model, S2, K, seed=1)
        for Dw in (max(16, D//4), D//2, D):
            eng.sweep(Dw, 1e-2, 3e-5, 1e-2)
        import su2_gpu as sg_; cp_ = sg_.cp; worst = 0.0; rng = np.random.default_rng(2)
        for r in range(eng.n):
            C = {k: rng.standard_normal(x.shape) for k, x in eng.T[r].items()}
            out = {k: np.zeros_like(x) for k, x in C.items()}; sd.SU2DMRG._left_part(eng, r, C, out); sd.SU2DMRG._right_part(eng, r, C, out); FarMixin._through_part(eng, r, C, out)
            res = []
            for bt in (True, False):
                P = eng._product_class(r, bt)
                xv = cp_.asarray(P.lay.to_M(eng, C)); y = cp_.asnumpy(P.apply(xv)); yref = P.lay.to_M(eng, out)
                res.append(float(np.abs(y - yref).max()/np.abs(yref).max()))
            worst = max(worst, *res); print(f'layer {r}: through items {len(eng.m.through[r])} terms; batched {res[0]:.1e}, loop {res[1]:.1e} (relative to the host heff)', flush=True)
            if r < eng.n - 1:
                eng.move_right(r, D, 0.0)                               # the left environments of the next layer are made on the way
        assert worst < 1e-12; print('ok'); sys.exit()
    if sys.argv[1] == 'ladder':                                         # su2_far.py ladder c L t S2 K out.json Ds=300:600 [close=12] [tol=1e-5] [gpu=1] [seed=0]
        c, L, t, S2, K = (int(v) for v in sys.argv[2:7]); out = sys.argv[7]; kw = dict(a.split('=') for a in sys.argv[8:]); log = lambda s: print(s, flush=True)
        Ds = [int(x) for x in kw['Ds'].split(':')]; close = int(kw.get('close', 12)); tolE = float(kw.get('tol', 1e-5)); gpu = kw.get('gpu', '0') == '1'
        lat = kagome_torus(c, L, t, ed=ed); t0 = time.perf_counter(); model = SU2ModelFar(lat); tm = time.perf_counter() - t0
        cls = gpu_class(kw.get('gpu_env', '0') == '1') if gpu else SU2Far; eng = cls(model, S2, K, seed=int(kw.get('seed', 0)))
        res = dict(lattice=lat.name, N=lat.N, S2=S2, K=K, engine=cls.version, model_seconds=tm, steps=[])
        log(f'{lat.name}: S = {S2/2:g}, K = {K}, multiplets {Ds}, engine {cls.version}; model {tm:.1f} s')
        if 'load' in kw:                                                # continue from a state saved by ladder ... save= (centre on layer 0)
            import pickle
            S_ = pickle.load(open(kw['load'], 'rb')); assert (S_['c'], S_['L'], S_['t'], S_['S2'], S_['K']) == (c, L, t, S2, K), 'the saved state is for another torus or sector'
            eng.T = S_['T']; eng.D = [dict(d_) for d_ in S_['Dims']]; eng.labels = S_['labels']
            for r_ in range(eng.n - 1, 0, -1):
                eng._grow_right(r_)
            res['loaded'] = dict(file=kw['load'], D=S_['D'], E=S_['E']); log(f'continued from {kw["load"]} (D {S_["D"]}, E {S_["E"]:.8f})')
        else:
            for Dw in (max(min(Ds[0], 64), Ds[0]//4), max(min(Ds[0], 64), Ds[0]//2)):
                eng.sweep(Dw, 1e-2, 3e-5, 1e-2)
        for D in Ds:                                                    # four expansion sweeps, then closing sweeps at the same D until the energy stops
            rows = []
            te0 = getattr(eng, 't_env', 0.0); tw0 = time.perf_counter(); st0 = dict(eng.stats)
            for al in (1e-2, 1e-3, 1e-4, 1e-5):
                ts = time.perf_counter(); E = eng.sweep(D, al, 3e-5, 0.0); rows.append(dict(alpha=al, E=E, seconds=time.perf_counter() - ts, discarded=eng.stats['truncation']))
            for k in range(close):
                ts = time.perf_counter(); E = eng.sweep(D, 0.0, 1e-6, 0.0); rows.append(dict(alpha=0.0, E=E, seconds=time.perf_counter() - ts, discarded=eng.stats['truncation']))
                if abs(rows[-1]['E'] - rows[-2]['E']) < tolE:
                    break
            cl = [r_ for r_ in rows if r_['alpha'] == 0.0]
            step = dict(D=D, multiplets=max(eng.bond_multiplets()), states=max(eng.bond_states()), E_after_expansion=rows[3]['E'], E=min(r_['E'] for r_ in cl), gain_of_closing=cl[-1]['E'] - rows[3]['E'],
                        last_change=rows[-1]['E'] - rows[-2]['E'], closing=len(cl), seconds_per_closing_sweep=float(np.mean([r_['seconds'] for r_ in cl])), discarded_last_expansion=rows[3]['discarded'],
                        elapsed=time.perf_counter() - t0, sweeps=rows, seconds_this_D=time.perf_counter() - tw0, env_seconds_this_D=getattr(eng, 't_env', 0.0) - te0,
                        peak_pool_GiB=getattr(eng, 'peak', 0)/2**30, two_vector_solves=eng.stats.get('two_vector_solves', 0), solve_seconds_this_D=eng.stats.get('t_solve', 0.0) - st0.get('t_solve', 0.0), move_seconds_this_D=eng.stats.get('t_move', 0.0) - st0.get('t_move', 0.0), profile=dict(getattr(eng, 'prof', {})))
            res['steps'].append(step); json.dump(res, open(out, 'w'), indent=1)
            if 'save' in kw:                                            # the state at this D: block tensors, bond labels and sizes (host), for overlaps
                import pickle
                Tm = [{k: np.asarray(v) for k, v in T_.items()} if T_ is not None else None for T_ in eng.T]
                pickle.dump(dict(lattice=lat.name, c=c, L=L, t=t, S2=S2, K=K, D=D, E=step['E'], T=Tm, Dims=eng.D, labels=eng.labels), open(kw['save'].replace('.pkl', f'_D{D}.pkl'), 'wb'), protocol=4)
            if step['profile']:
                log('  profile so far: ' + ', '.join(f'{k} {v:.1f} s' for k, v in sorted(step['profile'].items(), key=lambda kv: -kv[1])))
            log(f'D {D} ({step["states"]} states): after expansion {step["E_after_expansion"]:.8f} | after {step["closing"]} closing sweeps {step["E"]:.8f} (gain {step["gain_of_closing"]:+.2e}, last change {step["last_change"]:+.1e}) | '
                f'{step["seconds_per_closing_sweep"]:.1f} s per closing sweep | this D {step["seconds_this_D"]:.0f} s (solves {step["solve_seconds_this_D"]:.0f}, moves {step["move_seconds_this_D"]:.0f}, environments {step["env_seconds_this_D"]:.0f}) | pool peak {step["peak_pool_GiB"]:.1f} GiB | discarded {step["discarded_last_expansion"]:.1e} | elapsed {step["elapsed"]:.0f} s')
        sys.exit()
    c, L, t, D, S2, K = (int(v) for v in sys.argv[2:8]); kw = dict(a.split('=') for a in sys.argv[8:])
    lat = kagome_torus(c, L, t, ed=ed); t0 = time.perf_counter()
    E, eng, rows, tm = run(lat, D, S2, K, sweeps=int(kw.get('sweeps', 9)), extra=int(kw.get('extra', 0)), gpu=kw.get('gpu', '0') == '1', seed=int(kw.get('seed', 0)), log=lambda s: print(s, flush=True))
    res = dict(lattice=lat.name, N=lat.N, S2=S2, K=K, D=D, E=E, engine=type(eng).version, model_seconds=tm, seconds=time.perf_counter() - t0, rows=rows)
    if 'out' in kw:
        json.dump(res, open(kw['out'], 'w'), indent=1)
    print(f'E = {E:.10f}, {res["seconds"]:.0f} s')
