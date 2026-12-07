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
import sys, os, time, threading, json, concurrent.futures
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

def _add_src(fp32):
    T = 'float' if fp32 else 'double'
    op = 'b[i] = (VT)((double)b[i] + (double)a[i]);' if fp32 else 'b[i] += a[i];'
    return f'typedef {T} VT;\n' + r'''
typedef long long i64;
extern "C" __global__ void seg_add(const i64* __restrict__ dst_off, const i64* __restrict__ src_off,
                                   const i64* __restrict__ len, const VT* __restrict__ src, VT* __restrict__ dst) {
    i64 s = blockIdx.x, n = len[s];
    const VT* __restrict__ a = src + src_off[s];
    VT* __restrict__ b = dst + dst_off[s];
    #pragma unroll 4
    for (i64 i = threadIdx.x; i < n; i += blockDim.x) {
        ''' + op + r'''
    }
}
'''

_DOT_F32_F64 = r'''
extern "C" __global__ void dot_f32_f64(long long n, const float* __restrict__ a, const float* __restrict__ b, double* __restrict__ out) {
    __shared__ double sdata[256];
    double s = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        s += (double)a[i] * (double)b[i];
    sdata[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) sdata[threadIdx.x] += sdata[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sdata[0];
}
'''


def _dev_arrays(d):
    return {k: cp.asarray(np.ascontiguousarray(v)) for k, v in d.items()}


def _fingerprint(H, B):
    """Hash of the block dimensions and of every table that fixes the meaning of the stored coordinates."""
    import hashlib
    h = hashlib.sha256()
    h.update(np.asarray([sh for _, sh, _ in H.blocks], np.int64).tobytes())
    for parts in (H.Apart if getattr(H, 'Apart', None) is not None else []):
        for key in sorted(parts):
            h.update(repr(key).encode()); h.update(np.ascontiguousarray(parts[key]).tobytes())
    for name in ('Rpool', 'ofac', 'oscale', 'dtab', 'dR', 'dchi', 'dsig', 'pinv', 'psgn', 'oblkb', 'optr'):
        h.update(name.encode()); h.update(np.ascontiguousarray(getattr(B, name)).tobytes())
    return int.from_bytes(h.digest()[:7], 'little')


def _tasks(orbs, dims, task_entries=1 << 15):
    if len(orbs) == 0:
        z = np.zeros(0, np.int64)
        return z, z, z
    nes = np.prod(dims[orbs], axis=1)
    nt = (nes + task_entries - 1) // task_entries
    t_orb = np.repeat(np.arange(len(orbs), dtype=np.int64), nt)
    starts = np.repeat(np.cumsum(nt) - nt, nt)
    t_lo = (np.arange(len(t_orb), dtype=np.int64) - starts) * task_entries
    t_hi = np.minimum(np.repeat(nes, nt), t_lo + task_entries)
    return t_orb, t_lo, t_hi


def _arena_layout(sz, Tmax, es, overlap):
    """256-byte-aligned workspace arena offsets and total bytes for sequential or overlapped product."""
    a256 = lambda n: ((int(n) + 255) // 256) * 256
    S = {k: a256(max(sz[k], 1) * es) for k in ('yl', 'xl', 'pack', 'pbuf', 'recv')}
    S['T'] = a256(max(Tmax, 1) * es)
    if not overlap:
        off = dict(yl=0, xl=S['yl'], pack=S['yl'] + S['xl'], T=S['yl'] + S['xl'],
                   recv=0, pbuf=max(S['yl'], S['recv']))
        total = max(S['yl'] + S['xl'] + max(S['pack'], S['T']), max(S['yl'], S['recv']) + S['pbuf'])
        return total, off
    S['xst'] = S['xl']
    base_c = S['yl'] + S['xl'] + S['T']
    off = dict(yl=0, xl=S['yl'], T=S['yl'] + S['xl'],
               pbuf=base_c, recv=base_c + S['pbuf'],
               pack=base_c, xst=base_c + S['pack'])
    total = base_c + max(S['pbuf'] + S['recv'], S['pack'] + S['xst'])
    return total, off


def _balance_2d(keys, flops, sizes, nbins, w_size=0.35):
    """Deterministic 2D LPT greedy + local-search balancer for (FLOPs, output size)."""
    keys = list(keys)
    n = len(keys)
    if nbins <= 1 or n == 0:
        return {k: 0 for k in keys}
    fl = np.asarray(flops, dtype=np.float64)
    sz = np.asarray(sizes, dtype=np.float64)
    f_tot = float(fl.sum())
    if f_tot <= 0.0:
        return DI.greedy({k: int(round(s)) for k, s in zip(keys, sz)}, nbins)[0]
    s_tot = float(sz.sum())
    fn = fl / (f_tot / nbins)
    sn = (sz / (s_tot / nbins)) if s_tot > 0.0 else np.zeros(n, dtype=np.float64)

    order = sorted(range(n), key=lambda i: (-(fn[i] + w_size * sn[i]), -fn[i], -sn[i], keys[i]))
    assign = [0] * n
    lf = np.zeros(nbins, dtype=np.float64)
    ls = np.zeros(nbins, dtype=np.float64)
    for i in order:
        fi, si = fn[i], sn[i]
        cost = (2.0 * lf + fi) * fi + w_size * (2.0 * ls + si) * si
        b = int(np.argmin(cost))
        assign[i] = b
        lf[b] += fi
        ls[b] += si

    def obj(lf_a, ls_a):
        return (float(lf_a.max()) + w_size * max(0.0, float(ls_a.max()) - 1.05)
                + 0.05 * (float(np.dot(lf_a, lf_a)) + w_size * float(np.dot(ls_a, ls_a))))

    cur_obj = obj(lf, ls)
    for _ in range(200):
        improved = False
        for i in order:
            b0 = assign[i]
            fi, si = fn[i], sn[i]
            lf[b0] -= fi; ls[b0] -= si
            best_b = b0; best_o = cur_obj
            for b1 in range(nbins):
                if b1 == b0:
                    continue
                lf[b1] += fi; ls[b1] += si
                o1 = obj(lf, ls)
                if o1 < best_o - 1e-9:
                    best_o = o1; best_b = b1
                lf[b1] -= fi; ls[b1] -= si
            assign[i] = best_b
            lf[best_b] += fi; ls[best_b] += si
            if best_b != b0:
                cur_obj = best_o; improved = True
        for p0 in range(n):
            i = order[p0]
            bi = assign[i]; fi, si = fn[i], sn[i]
            for p1 in range(p0 + 1, n):
                j = order[p1]
                bj = assign[j]
                if bi == bj:
                    continue
                fj, sj = fn[j], sn[j]
                lf[bi] += fj - fi; ls[bi] += sj - si
                lf[bj] += fi - fj; ls[bj] += si - sj
                o2 = obj(lf, ls)
                if o2 < cur_obj - 1e-9:
                    assign[i] = bj; assign[j] = bi
                    bi = bj; cur_obj = o2; improved = True
                else:
                    lf[bi] += fi - fj; ls[bi] += si - sj
                    lf[bj] += fj - fi; ls[bj] += sj - si
        if not improved:
            break
    return {keys[i]: assign[i] for i in range(n)}


def _rep_block_flops(A1, A2, K, Stot, H, B, on12, pairb, q0, fp32):
    """Exact stage-1 + stage-2 FLOPs per representative block for each layout c in {0, 1, 2}."""
    import su2ed_cpu as C
    nb = len(H.blocks)
    blk_flops = [np.zeros(nb, dtype=np.float64) for _ in range(3)]
    bl_rep = np.sort(np.concatenate([B.oblkb[o, :on12[o]] for o in range(B.norb)])) if B.norb else np.zeros(0, np.int64)
    if len(bl_rep) == 0:
        return blk_flops
    eng = C.SU2CPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=pairb, fp32=fp32)
    pm = eng._plan_meta()
    nt, nk, NT = pm['nt'], pm['nk'], pm['NT']
    mtab, mS, tval = pm['mtab'], pm['mS'], pm['tval']
    T, Kk, T12, enc, lookup = pm['T'], pm['Kk'], pm['T12'], pm['enc'], pm['lookup']
    d12s, wcache, pb = pm['d12s'], pm['wcache'], pm['pb']
    Aptr = eng._Aptr(pm)
    UR = G.UNIQUE_ROWS

    for c in range(3):
        pair = DI.SPECTATOR_PAIR[c]
        a, b = pair
        cq = H.coef.get(pair)
        if cq is None:
            continue
        fl_rep = np.zeros(len(bl_rep), dtype=np.float64)
        for q in range(nk):
            if abs(cq[q]) < 1e-14 or (q0 and q == H.part.zero):
                continue
            for dSa in (-1, 0, 1):
                iai = T[bl_rep, a]; ia = iai + dSa; kap = Kk[bl_rep, a]; ka = H.part.add[kap, q]
                iac = np.clip(ia, 0, NT - 1); ok_ia = (ia >= 0) & (ia < NT)
                Ap = Aptr[a][iac, iai] * ok_ia; mo = mtab[iac, ka] * ok_ia
                keep = (Ap != 0) & (mo > 0)
                if not keep.any():
                    continue
                ixk = np.flatnonzero(keep); bl = bl_rep[ixk]
                ic, kc = T[bl, c], Kk[bl, c]; ibi, kbp = T[bl, b], Kk[bl, b]
                mi = mtab[iai[ixk], kap[ixk]]; mc = mtab[ic, kc]; mb = mtab[ibi, kbp]; mok = mo[ixk]
                np.add.at(fl_rep, ixk, 2.0 * (mc * mb) * mok * mi)
                for dSb in (-1, 0, 1):
                    ib = ibi + dSb; okb = (ib >= 0) & (ib < NT); ibc = np.clip(ib, 0, NT - 1)
                    kb = H.part.add[kbp, H.part.neg[q]]
                    Bp = Aptr[b][ibc, ibi] * okb; mbo = mtab[ibc, kb] * okb
                    v0 = (Bp != 0) & (mbo > 0)
                    if not v0.any():
                        continue
                    To = T[bl].copy(); To[:, a] = iac[ixk]; To[:, b] = ibc
                    Ko = Kk[bl].copy(); Ko[:, a] = ka[ixk]; Ko[:, b] = kb
                    t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
                    t0i, t1i, t2i = tval[T[bl, 0]], tval[T[bl, 1]], tval[T[bl, 2]]
                    if pb is not None and pair in pairb:
                        fo = pb['famof'](enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], np.full(len(bl), -4)))
                        ix = np.nonzero(v0 & (fo >= 0))[0]
                        if len(ix):
                            sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t0i[ix], t1i[ix], t2i[ix], pb['slot'][bl[ix]]], 1)
                            us, inv = UR(sk)
                            cnts = np.array([int(np.count_nonzero(pb['W'](pair, tuple(int(z) for z in r[:3]), tuple(int(z) for z in r[3:6]))[:, int(r[6])])) for r in us], dtype=np.float64)
                            np.add.at(fl_rep, ixk[ix], 2.0 * mbo[ix] * (mok[ix] * mc[ix]) * mb[ix] * cnts[inv])
                    else:
                        for d12 in d12s:
                            t12o = t2o + d12
                            v = v0 & (t12o >= np.abs(t0o - t1o)) & (t12o <= t0o + t1o) & (np.abs(t12o - t2o) <= H.tS) & (t12o + t2o >= H.tS)
                            if not v.any():
                                continue
                            bo = lookup(enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], t12o))
                            v &= bo >= 0; ix = np.nonzero(v)[0]
                            if not len(ix):
                                continue
                            sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t12o[ix], t0i[ix], t1i[ix], t2i[ix], T12[bl[ix]]], 1)
                            us, inv = UR(sk)
                            wu = np.empty(len(us))
                            for jj, row in enumerate(us):
                                kw = (pair,) + tuple(int(v_) for v_ in row)
                                val = wcache.get(kw)
                                if val is None:
                                    val = wcache[kw] = S.wcoup(pair, kw[1:5], kw[5:9], H.tS)
                                wu[jj] = val
                            nz = np.abs(wu[inv]) >= 1e-14
                            ixn = ix[nz]
                            if len(ixn):
                                np.add.at(fl_rep, ixk[ixn], 2.0 * mbo[ixn] * (mok[ixn] * mc[ixn]) * mb[ixn])
        blk_flops[c][bl_rep] = fl_rep
    return blk_flops


class SU2DistSym:
    def __init__(self, A1, A2, K, Stot, irrep, devices=(0, 1), chunks=1, ops=None, log=print, threads=True, part=None, AB=None,
                 dry=False, osplit=1, isplit=1, q0=None, orient=None, pairb=None, link=None, mine=None, overlap=None, group=None,
                 host=None, B=None, fp32=None):
        """dry=True: layouts and per-card plan sizes only (no GPU; the plans are built by the CPU back end with host
        pointers), for memory budgets before a run (self.budget).
        osplit, isplit: the part-a labels (a = first part of the layout's pair) of the outputs / inputs split into that many
        groups inside each chunk: the stage-1 product T has the part-a label of its output, so an output group needs only
        its own stage-1 GEMMs (no recomputation); the chunk output, T and the partial sums shrink by osplit, the chunk input
        by isplit (inputs are sent osplit times).
        link, mine: several processes (e.g. one per node), connected by an edc.link.Link (two ranks).  Every process builds
        the same layouts for all P cards; it allocates and computes only the cards in mine (devices[g] = local device of
        card g), and the transfers between its cards and the peer's go through link.exchange (NCCL between nodes).
        group: an edc.link.CardGroup over all P cards (several cards per process): the transfers to and from the peer's
        cards go through group.exchange instead (one NCCL group per step); link still carries the dots and checks.
        overlap: pipelined product (default; SU2ED_OVERLAP=0 for the sequential one): the transfers of one step (inputs
        of the next GEMM step, partial sums of the previous output group) run while the GEMMs of the current step run;
        one more buffer per card (the size of the chunk input) receives the next step's inputs."""
        t0 = time.time()
        self.q0 = os.environ.get('SU2ED_Q0', '1') != '0' if q0 is None else q0   # q = 0 as a per-orbit diagonal on the home pieces (default on; SU2ED_Q0=0 off)
        # cost-chosen factor order; with output groups (osplit > 1) a b-first T' would be formed once per group, so off there
        self.orient = (os.environ.get('SU2ED_ORIENT', '0') != '0' if orient is None else orient) and int(osplit) == 1
        # pair-coupled bases of the pairs (0, 2), (1, 2): inputs mixed after the transfer into the chunk input, outputs
        # mixed back before the fold (per card and chunk; whole sibling families stay on one card and chunk)
        if pairb is None:
            pairb = os.environ.get('SU2ED_PAIRB_DIST', '1') != '0'   # default on (2 H100, 36d M S=1 2x2x2: 0.272 -> 0.190 s)
        self.pairb = ((0, 2), (1, 2)) if pairb is True else (tuple(pairb) if pairb else ())
        self.devices = list(devices); P = self.P = len(self.devices)
        self.link = link
        self.fp32 = (os.environ.get('SU2ED_FP32', '0') != '0') if fp32 is None else bool(fp32)
        self.vdtype = np.float32 if self.fp32 else np.float64
        self.es = 4 if self.fp32 else 8
        self.overlap = os.environ.get('SU2ED_OVERLAP', '1') != '0' if overlap is None else bool(overlap)
        self.use_arena = os.environ.get('SU2ED_ARENA', '1') != '0'
        self.mine = set(range(P)) if mine is None else set(int(g) for g in mine)
        self.group = group
        if link is not None and group is None:
            assert len(self.mine) == 1, 'one card per process with a bare link (several cards need a CardGroup)'
        if host is not None and B is not None:
            H = self.host = host
            self.little = list(ops) if ops is not None else PGm.PointGroup(H, log=lambda *x: None).little
            self.B = B
        else:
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
        if self.q0:
            assert B.dorb is not None, 'q = 0 coefficients of the three pairs differ'
        if link is not None:                                   # all processes must use the same adapted bases
            self.fingerprint = _fingerprint(H, B)
            f0 = int(link.bcast(np.int64(self.fingerprint), root=0))
            if f0 != self.fingerprint:
                raise RuntimeError(f'adapted bases differ between processes ({f0} vs {self.fingerprint}); '
                                   'set the same BLAS threading on all nodes')
        self.N, self.dim = H.N, H.dim
        labs = [lab for lab, _, _ in H.blocks]
        dims = np.array([sh for _, sh, _ in H.blocks], np.int64)
        sizes = dims.prod(1); nb = len(labs)
        no = B.norb; n12max = B.n12max
        odims = B.odims.reshape(no, 3); on12 = B.on12
        osize = on12 * odims.prod(1)                          # stored numbers per orbit
        orb_of_block = np.full(nb, -1, np.int64)
        valid_ob = B.oblkb >= 0
        oi_ob, _ = np.nonzero(valid_ob)
        orb_of_block[B.oblkb[valid_ob]] = oi_ob
        dorb = np.repeat(np.arange(no), np.diff(B.optr))       # orbit of every descriptor
        t_host = time.time() - t0
        # ---- layouts and chunks of su2ed_dist (owners by part-c label), home card of every orbit (greedy by size)
        Pp_ = H.part; tl_ = list(Pp_.tS); nk_ = Pp_.nk
        t2i_ = np.full(max(tl_) + 1, -1, np.int64)
        for i_, t_ in enumerate(tl_):
            t2i_[t_] = i_
        T_b = np.array([[t2i_[l[j][0]] for j in range(3)] for l in labs], np.int64)
        K_b = np.array([[l[j][1] for j in range(3)] for l in labs], np.int64)
        own, chunk_of = {}, {}
        nK = self.nchunks = max(1, int(chunks))
        balance_mode = os.environ.get('SU2ED_BALANCE', 'flop')
        blk_flops = _rep_block_flops(A1, A2, K, Stot, H, B, on12, self.pairb, self.q0, self.fp32) if balance_mode == 'flop' else None
        for c in range(3):
            lk = T_b[:, c] * nk_ + K_b[:, c]
            uk, inv = np.unique(lk, return_inverse=True)
            wsum = np.bincount(inv, weights=sizes)
            lab_keys = [(tl_[int(k_) // nk_], int(k_) % nk_) for k_ in uk]
            wt = {lk_: int(round(w_)) for lk_, w_ in zip(lab_keys, wsum)}
            if blk_flops is not None:
                fsum = np.bincount(inv, weights=blk_flops[c])
                ft = {lk_: float(f_) for lk_, f_ in zip(lab_keys, fsum)}
                o_ = _balance_2d(lab_keys, fsum, wsum, P)
            else:
                o_, _ = DI.greedy(wt, P)
                ft = None
            o_arr = np.zeros(len(tl_) * nk_, np.int64)
            for (t_, k_), h_ in o_.items():
                o_arr[t2i_[t_] * nk_ + k_] = h_
            own[c] = o_arr[lk]
            if os.environ.get('SYMDIST_OWN') is not None:     # diagnosis: every block computed on one card
                own[c][:] = int(os.environ['SYMDIST_OWN'])
            ch = {}
            for h in range(P):
                h_keys = [lk_ for lk_ in lab_keys if o_[lk_] == h]
                if blk_flops is not None:
                    oh = _balance_2d(h_keys, [ft[lk_] for lk_ in h_keys], [wt[lk_] for lk_ in h_keys], nK)
                    ck_fl = [sum(ft[lk_] for lk_ in h_keys if oh[lk_] == ck_) for ck_ in range(nK)]
                    ck_ord = sorted(range(nK), key=lambda ck_: (-ck_fl[ck_], ck_))
                    ck_remap = {old_ck: new_ck for new_ck, old_ck in enumerate(ck_ord)}
                    oh = {lk_: ck_remap[ck_] for lk_, ck_ in oh.items()}
                else:
                    oh, _ = DI.greedy({l_: w for l_, w in wt.items() if o_[l_] == h}, nK)
                ch.update(oh)
            c_arr = np.zeros(len(tl_) * nk_, np.int64)
            for (t_, k_), ck_ in ch.items():
                c_arr[t2i_[t_] * nk_ + k_] = ck_
            chunk_of[c] = c_arr[lk]
        self.own, self.chunk_of = own, chunk_of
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
        # ---- part-a label groups of every layout (outputs into osplit, inputs into isplit groups)
        nO = self.nosplit = max(1, int(osplit)); nI = self.nisplit = max(1, int(isplit))
        agO, agI, self.agO_lab = {}, {}, {}
        for c in range(3):
            a = DI.SPECTATOR_PAIR[c][0]
            lk = T_b[:, a] * nk_ + K_b[:, a]
            uk, inv = np.unique(lk, return_inverse=True)
            wsum = np.bincount(inv, weights=sizes)
            wt = {(tl_[int(k_) // nk_], int(k_) % nk_): int(round(w_)) for k_, w_ in zip(uk, wsum)}
            gO, _ = DI.greedy(wt, nO); gI, _ = DI.greedy(wt, nI)
            o_arr = np.zeros(len(tl_) * nk_, np.int64); i_arr = np.zeros(len(tl_) * nk_, np.int64)
            for (t_, k_), grp_ in gO.items():
                o_arr[t2i_[t_] * nk_ + k_] = grp_
            for (t_, k_), grp_ in gI.items():
                i_arr[t2i_[t_] * nk_ + k_] = grp_
            agO[c] = o_arr[lk]; agI[c] = i_arr[lk]
            self.agO_lab[c] = gO
        self.agO, self.agI = agO, agI
        # ---- inputs per (c, chunk, input group) and outputs per (c, chunk, output group)
        self.lin, self.lout = {}, {}
        self.in_off = [np.zeros(nb, np.int64) for _ in range(3)]
        self.out_off = [np.zeros(nb, np.int64) for _ in range(3)]
        # every segment (the numbers one card sends to another) starts on a multiple of A elements: NCCL moves 16-byte
        # aligned buffers ~2.8x faster between nodes (8-byte offsets on both sides: 6.9 GB/s, aligned: 19 GB/s)
        A = int(os.environ['SU2ED_SEG_ALIGN']) if 'SU2ED_SEG_ALIGN' in os.environ else (256 // self.es)
        rup = (lambda n: -(-n // A) * A) if A > 1 else (lambda n: n)
        self.seg_align = A
        rep_b = B.oblkb[:, 0]
        rep_owner = {c: own[c][rep_b] for c in range(3)}          # owner of each orbit's rep block in layout c
        rep_chunk = {c: chunk_of[c][rep_b] for c in range(3)}
        rep_agI = {c: agI[c][rep_b] for c in range(3)}
        mx = dict(xl=1, yl=1, pack=1, pbuf=1, recv=1)
        b0_d = B.dsrcb[:, 0]
        nd_tot = len(dorb)
        one_off = odims.prod(1)
        for c in range(3):
            in_off_c = self.in_off[c]; out_off_c = self.out_off[c]
            # 1. pre-partition all orbits for in_orbs and pack in one lexsort each
            rc_c, ri_c, ro_c = rep_chunk[c], rep_agI[c], rep_owner[c]
            ord_in = np.lexsort((np.arange(no), home, ro_c, ri_c, rc_c))
            key_in = (rc_c[ord_in] * nI + ri_c[ord_in]) * P + ro_c[ord_in]
            new_in = np.r_[True, key_in[1:] != key_in[:-1]] if no else np.zeros(0, bool)
            st_in = np.flatnonzero(new_in); en_in = np.r_[st_in[1:], no]
            in_buckets = {int(k_): ord_in[s0:s1] for k_, s0, s1 in zip(key_in[st_in], st_in, en_in)}

            ord_pk = np.lexsort((np.arange(no), ro_c, home, ri_c, rc_c))
            key_pk = (rc_c[ord_pk] * nI + ri_c[ord_pk]) * P + home[ord_pk]
            new_pk = np.r_[True, key_pk[1:] != key_pk[:-1]] if no else np.zeros(0, bool)
            st_pk = np.flatnonzero(new_pk); en_pk = np.r_[st_pk[1:], no]
            pk_buckets = {int(k_): ord_pk[s0:s1] for k_, s0, s1 in zip(key_pk[st_pk], st_pk, en_pk)}

            for k in range(nK):
                for kI in range(nI):
                    L = dict(in_orbs=[], in_off=[in_off_c] * P, in_seg={}, pack=[], pack_seg={})
                    base_ki = (k * nI + kI) * P
                    for h in range(P):
                        orbs = in_buckets.get(base_ki + h, np.zeros(0, np.int64))
                        o_ = 0; segs = {}
                        for o in orbs:
                            hg = int(home[o])
                            if hg not in segs:
                                o_ = rup(o_); segs[hg] = [o_, 0]
                            ne_ = int(one_off[o]); n12_ = int(on12[o])
                            in_off_c[B.oblkb[o, :n12_]] = o_ + np.arange(n12_, dtype=np.int64) * ne_
                            o_ += n12_ * ne_; segs[hg][1] = o_ - segs[hg][0]
                        L['in_orbs'].append(orbs); mx['xl'] = max(mx['xl'], o_)
                        for g in range(P):
                            L['in_seg'][g, h] = tuple(segs.get(g, (0, 0)))
                    for g in range(P):
                        ho = pk_buckets.get(base_ki + g, np.zeros(0, np.int64))
                        poff = np.full((len(ho), n12max), -1, np.int64) if len(ho) else np.zeros(0, np.int64)
                        o_ = 0; segs = {}
                        for idx_o, o in enumerate(ho):
                            h = int(ro_c[o])
                            if h not in segs:
                                o_ = rup(o_); segs[h] = [o_, 0]
                            ne_ = int(one_off[o]); n12_ = int(on12[o])
                            poff[idx_o, :n12_] = o_ + np.arange(n12_, dtype=np.int64) * ne_
                            o_ += n12_ * ne_; segs[h][1] = o_ - segs[h][0]
                        mx['pack'] = max(mx['pack'], o_)
                        for h in range(P):
                            L['pack_seg'][g, h] = tuple(segs.get(h, (0, 0)))
                            assert L['pack_seg'][g, h][1] == L['in_seg'][g, h][1]
                        t_o, t_l, t_h = _tasks(ho, odims)
                        L['pack'].append(dict(t_orb=t_o, t_lo=t_l, t_hi=t_h, odims=odims[ho].reshape(-1), on12=on12[ho],
                                              ovoff=self.hoff[ho], ofac=B.ofac[ho],
                                              oblk=poff.reshape(-1), n=len(t_o)))
                    self.lin[c, k, kI] = L

            # 2. pre-partition all output blocks and descriptors for fold in one lexsort each
            ord_ob = np.lexsort((np.arange(nb), own[c], agO[c], chunk_of[c]))
            key_ob = (chunk_of[c][ord_ob] * nO + agO[c][ord_ob]) * P + own[c][ord_ob]
            new_ob = np.r_[True, key_ob[1:] != key_ob[:-1]] if nb else np.zeros(0, bool)
            st_ob = np.flatnonzero(new_ob); en_ob = np.r_[st_ob[1:], nb]
            ob_buckets = {int(k_): ord_ob[s0:s1] for k_, s0, s1 in zip(key_ob[st_ob], st_ob, en_ob)}

            ck_d, ag_d, ow_d = chunk_of[c][b0_d], agO[c][b0_d], own[c][b0_d]
            ord_d = np.lexsort((np.arange(nd_tot), dorb, home[dorb], ow_d, ag_d, ck_d))
            key_d = (ck_d[ord_d] * nO + ag_d[ord_d]) * P + ow_d[ord_d]
            new_d = np.r_[True, key_d[1:] != key_d[:-1]] if nd_tot else np.zeros(0, bool)
            st_d = np.flatnonzero(new_d); en_d = np.r_[st_d[1:], nd_tot]
            d_buckets = {int(k_): ord_d[s0:s1] for k_, s0, s1 in zip(key_d[st_d], st_d, en_d)}

            for k in range(nK):
                for kO in range(nO):
                    L = dict(out_blocks=[], out_off=[out_off_c] * P, fold=[], pf_seg={}, recv=[], recv_seg={})
                    base_ko = (k * nO + kO) * P
                    for h in range(P):
                        ob = ob_buckets.get(base_ko + h, np.zeros(0, np.int64))
                        if len(ob):
                            out_off_c[ob] = np.concatenate([[0], np.cumsum(sizes[ob])[:-1]])
                        L['out_blocks'].append(ob); mx['yl'] = max(mx['yl'], int(sizes[ob].sum()))
                        dsel = d_buckets.get(base_ko + h, np.zeros(0, np.int64))
                        if len(dsel):
                            do_ = dorb[dsel]
                            first_o = np.r_[True, do_[1:] != do_[:-1]]
                            st_o = np.flatnonzero(first_o)
                            torbs = do_[st_o]
                            optr = np.r_[st_o, len(dsel)].astype(np.int64)
                        else:
                            torbs = np.zeros(0, np.int64)
                            optr = np.zeros(1, np.int64)
                        slot_arr = np.empty(len(torbs), np.int64); p_ = 0; psegs = {}
                        for idx_o, o in enumerate(torbs):
                            hg = int(home[o])
                            if hg not in psegs:
                                p_ = rup(p_); psegs[hg] = [p_, 0]
                            slot_arr[idx_o] = p_; p_ += int(osize[o])
                            psegs[hg][1] = p_ - psegs[hg][0]
                        mx['pbuf'] = max(mx['pbuf'], p_)
                        for g in range(P):
                            L['pf_seg'][h, g] = tuple(psegs.get(g, (0, 0)))
                        dsrc = np.where(B.dsrcb[dsel] >= 0, out_off_c[np.maximum(B.dsrcb[dsel], 0)], -1)
                        t_o, t_l, t_h = _tasks(torbs, odims)
                        L['fold'].append(dict(t_orb=t_o, t_lo=t_l, t_hi=t_h, optr=optr, odims=odims[torbs].reshape(-1),
                                              on12=on12[torbs], ovoff=slot_arr,
                                              oscale=B.oscale[torbs], dsig=B.dsig.reshape(-1, 3)[dsel].reshape(-1).astype(np.int32),
                                              dtab=B.dtab.reshape(-1, 3)[dsel].reshape(-1), dsrc=dsrc.reshape(-1), dR=B.dR[dsel],
                                              dchi=B.dchi[dsel], n=len(t_o), orbs=torbs))
                    for g in range(P):
                        r_ = 0
                        for h in range(P):
                            if h == g:
                                L['recv_seg'][h, g] = (0, 0)
                                continue
                            pn = L['pf_seg'][h, g][1]
                            if pn:
                                r_ = rup(r_)
                            L['recv_seg'][h, g] = (r_, pn); r_ += pn
                        mx['recv'] = max(mx['recv'], r_)
                        L['recv'].append(None)
                    self.lout[c, k, kO] = L
        t_lay0 = time.time()
        self._fold_orbs(B, osize, dorb)
        t_lay1 = time.time()
        self.card_sizes = self._card_sizes(sizes, osize)       # elements per card: the allocation and the budget use this
        self.mx_old = mx                                        # the earlier allocation: every card got these five maxima
        self.desc_bytes = self._desc_bytes(B)                  # bytes per card of tables and descriptor arrays on the device
        self.t_host_ = t_host
        self.t_layouts_ = t_lay0 - t0 - t_host
        self.t_fold_orbs_ = t_lay1 - t_lay0
        if dry:
            self._dry_budget(A1, A2, K, Stot, H, B, osize, nK, t0, log)
            return
        # ---- per card: buffers, kernels, plans
        self.cards = []
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(self.mine)) if len(self.mine) > 1 else None
        pool = cp.get_default_memory_pool()
        arena_mode = self.use_arena and not self.orient
        for g, d in enumerate(self.devices):
            if g not in self.mine:
                self.cards.append(None); continue
            with cp.cuda.Device(d):
                sz = self.card_sizes[g]
                m0 = pool.used_bytes()
                cd = dict(dev=d, stream=cp.cuda.Stream(non_blocking=True),
                          p2p_streams=[cp.cuda.Stream(non_blocking=True) for _ in range(P)],
                          add=cp.RawModule(code=_add_src(self.fp32)).get_function('seg_add'))
                if self.fp32:
                    cd['dotk'] = cp.RawModule(code=_DOT_F32_F64).get_function('dot_f32_f64')
                    cd['dot_buf'] = cp.empty(1024, dtype=cp.float64)
                if not arena_mode:
                    cd.update(xl=cp.zeros(max(sz['xl'], 1), dtype=self.vdtype), yl=cp.zeros(max(sz['yl'], 1), dtype=self.vdtype),
                              pack=cp.zeros(max(sz['pack'], 1), dtype=self.vdtype), pbuf=cp.zeros(max(sz['pbuf'], 1), dtype=self.vdtype),
                              recv=cp.zeros(max(sz['recv'], 1), dtype=self.vdtype))
                    if self.overlap:
                        cd['xst'] = cp.zeros(max(sz['xl'], 1), dtype=self.vdtype)  # the next step's chunk input arrives here
                m1 = pool.used_bytes()
                SF._CUK = None                                  # kernels are per device: compile in this context
                cd['kf'], cd['ke'], cd['kd'] = SF._cuk(fp32=self.fp32)
                if self.q0:                                     # per-orbit diagonal on this card's home orbits
                    ho = self.home_orbs[g]; t_o, t_l, t_h = _tasks(ho, odims)
                    cd['diag'] = (len(t_o), _dev_arrays(dict(t_orb=t_o, t_lo=t_l, t_hi=t_h, odims=odims[ho].reshape(-1),
                                                             on12=on12[ho], ovoff=self.hoff[ho], dorb=B.dorb[ho])))
                cd['tab'] = _dev_arrays(dict(pinv=B.pinv, psgn=B.psgn, Rpool=B.Rpool))
                cd['pack_d'] = {ck: _dev_arrays({kk: v for kk, v in self.lin[ck]['pack'][g].items() if kk != 'n'}) for ck in self.lin}
                cd['fold_d'] = {ck: _dev_arrays({kk: v for kk, v in self.lout[ck]['fold'][g].items() if kk not in ('n', 'orbs')}) for ck in self.lout}
                cd['recv_d'] = {ck: [tuple(cp.asarray(np.asarray(a, np.int64)) for a in t) for t in self.lout[ck]['recv'][g]] for ck in self.lout}
                m2 = pool.used_bytes()
                cd['measured'] = dict(buffers=m1 - m0, descriptors=m2 - m1, m2=m2)
                self.cards.append(cd)
        SF._CUK = None
        locdev = [self.devices[g] for g in sorted(self.mine)]
        for a in locdev:
            with cp.cuda.Device(a):
                for b in locdev:
                    if a != b:
                        try:
                            cp.cuda.runtime.deviceEnablePeerAccess(b)
                        except cp.cuda.runtime.CUDARuntimeError:
                            pass
        t1 = time.time()
        self.plan_seconds = [0.0] * P
        base_eng = G.SU2GPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=self.pairb, fp32=self.fp32)
        shared_meta = base_eng._plan_meta()
        out_tabs = [self._out_ok_tab(c) for c in range(3)]

        def build(g):
            cd = self.cards[g]
            with cp.cuda.Device(cd['dev']):
                ts = time.time()
                eng = G.SU2GPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=self.pairb, fp32=self.fp32)
                eng._plan_meta(shared_meta)
                eng.q0_diag, eng.orient = self.q0, self.orient
                calls, Tmax = {}, 0
                cd['mixi'], cd['mixo'] = {}, {}
                if not self.orient:
                    xl_b = 0 if arena_mode else int(cd['xl'].data.ptr)
                    yl_b = 0 if arena_mode else int(cd['yl'].data.ptr)
                    for c in DI.ORDER:
                        pr = DI.SPECTATOR_PAIR[c]
                        bl_list = [B.oblkb[o, :on12[o]] for k in range(nK) for kI in range(nI)
                                   for o in self.lin[c, k, kI]['in_orbs'][g]]
                        bl_all = np.sort(np.concatenate(bl_list)) if bl_list else np.zeros(0, np.int64)
                        if len(bl_all):
                            calls_c, Tc = eng._plan_fast_partitioned(
                                pr, bl_all, self.chunk_of[c], self.agI[c], out_tabs[c],
                                self.in_off[c], self.out_off[c], nK, nO, nI,
                                xl_base=xl_b, yl_base=yl_b, meta=shared_meta)
                            Tmax = max(Tmax, Tc)
                            for bid, cl_ in calls_c.items():
                                k_, rem = divmod(bid, nO * nI)
                                kO_, kI_ = divmod(rem, nI)
                                calls[c, k_, kO_, kI_] = cl_
                        if self.pairb and pr in self.pairb:
                            for k in range(nK):
                                for kI in range(nI):
                                    orbs_i = self.lin[c, k, kI]['in_orbs'][g]
                                    if len(orbs_i):
                                        in_b = np.sort(np.concatenate([B.oblkb[o, :on12[o]] for o in orbs_i]))
                                        tabs = eng.mix_tables(in_b, self.in_off[c], np.zeros(0, np.int64), self.out_off[c],
                                                              pairs=(pr,), sides_sel=('in',))
                                        cd['mixi'][c, k, kI] = eng.mix_device({(pr, 'in'): tabs[pr, 'in']})
                                for kO in range(nO):
                                    ob = self.lout[c, k, kO]['out_blocks'][g]
                                    if len(ob):
                                        tabs = eng.mix_tables(np.zeros(0, np.int64), self.in_off[c], ob, self.out_off[c],
                                                              pairs=(pr,), sides_sel=('out',))
                                        cd['mixo'][c, k, kO] = eng.mix_device({(pr, 'out'): tabs[pr, 'out']})
                else:
                    eng.xl, eng.yl = cd['xl'], cd['yl']
                    for key in self._keys():
                        c, k, kO, kI = key
                        Li, Lo = self.lin[c, k, kI], self.lout[c, k, kO]
                        orbs_i = Li['in_orbs'][g]
                        owned = set(int(b) for o in orbs_i for b in B.oblkb[o, :on12[o]])
                        eng.owned, eng.boff_in, eng.boff, eng.out_a_ok = owned, Li['in_off'][g], Lo['out_off'][g], self._out_ok(c, kO)
                        if not owned:
                            calls[key] = []; continue
                        Tmax = max(Tmax, eng._plan_fast(pairs=(DI.SPECTATOR_PAIR[c],), finalize=False))
                        calls[key] = eng.calls
                        if self.pairb and DI.SPECTATOR_PAIR[c] in self.pairb:
                            pr = DI.SPECTATOR_PAIR[c]
                            if (c, k, kI) not in cd['mixi']:
                                tabs_i = eng.mix_tables(sorted(owned), Li['in_off'][g], np.zeros(0, np.int64), Lo['out_off'][g],
                                                        pairs=(pr,), sides_sel=('in',))
                                cd['mixi'][c, k, kI] = eng.mix_device({(pr, 'in'): tabs_i[pr, 'in']})
                            if (c, k, kO) not in cd['mixo']:
                                tabs_o = eng.mix_tables(np.zeros(0, np.int64), Li['in_off'][g], Lo['out_blocks'][g], Lo['out_off'][g],
                                                        pairs=(pr,), sides_sel=('out',))
                                cd['mixo'][c, k, kO] = eng.mix_device({(pr, 'out'): tabs_o[pr, 'out']})
                if arena_mode:
                    sz = self.card_sizes[g]
                    ab, off = _arena_layout(sz, Tmax, self.es, self.overlap)
                    cd['arena'] = cp.empty(ab, dtype=cp.uint8)
                    names = ('yl', 'xl', 'T', 'pack', 'pbuf', 'recv') + (('xst',) if self.overlap else ())
                    for nm in names:
                        n_el = max(Tmax, 1) if nm == 'T' else max(sz['xl' if nm == 'xst' else nm], 1)
                        cd[nm] = cp.ndarray((n_el,), dtype=self.vdtype, memptr=cd['arena'].data + off[nm])
                    cd['measured']['buffers'] = ab
                    T = cd['T']
                    xl_off, yl_off = int(cd['xl'].data.ptr), int(cd['yl'].data.ptr)
                else:
                    T = cp.zeros(max(Tmax, 1), dtype=self.vdtype)
                    xl_off = yl_off = 0
                eng.xl, eng.yl = cd['xl'], cd['yl']
                cd['exe'] = {}
                for key, cl_ in calls.items():
                    eng.calls = cl_
                    eng._finalize(Tmax, ts, T=T, xl_off=xl_off, yl_off=yl_off)
                    cd['exe'][key] = eng.exe
                cd['T'], cd['eng'] = T, eng
                cp.cuda.Device().synchronize()
                self.plan_seconds[g] = time.time() - ts

        if threads:
            th = [threading.Thread(target=build, args=(g,)) for g in sorted(self.mine)]
            [t.start() for t in th]; [t.join() for t in th]
        else:
            for g in sorted(self.mine):
                build(g)
        # keys with GEMMs on some card (a global decision: every process makes the same transfers)
        keys = list(self._keys())
        act = np.array([any(cd['exe'].get(key) for cd in self.cards if cd is not None) for key in keys], np.int64)
        if link is not None:
            act = np.asarray(link.allreduce(act))
        self.active = {key: bool(v) for key, v in zip(keys, act)}
        self.setup = dict(host=round(t_host, 1), layouts=round(t1 - t0 - t_host, 1), plans_wall=round(time.time() - t1, 1))
        self.memory = []
        for g, cd in enumerate(self.cards):
            if cd is None:
                self.memory.append(None); continue
            with cp.cuda.Device(cd['dev']):
                used = pool.used_bytes(); free, tot = cp.cuda.runtime.memGetInfo()
                me = cd['measured']
                buf_b = cd['arena'].nbytes if 'arena' in cd else 0
                me.update(plans=used - me.pop('m2') - (0 if 'arena' in cd else cd['T'].nbytes) - buf_b,
                          T=cd['T'].nbytes, arena=buf_b, pool_used=used, pool_total=pool.total_bytes(),
                          device_used=tot - free)
                sz = self.card_sizes[g]
                self.memory.append(dict(home_piece=self.home_n[g] * self.es, xl=cd['xl'].nbytes, yl=cd['yl'].nbytes, pack=cd['pack'].nbytes,
                                        pbuf=cd['pbuf'].nbytes, recv=cd['recv'].nbytes, T=cd['T'].nbytes, pool=used,
                                        xst=cd['xst'].nbytes if self.overlap else 0,
                                        arena=buf_b if 'arena' in cd else None,
                                        predicted_buffers=buf_b if 'arena' in cd else self.es * (sum(max(sz[k], 1) for k in ('xl', 'yl', 'pack', 'pbuf', 'recv'))
                                                               + (max(sz['xl'], 1) if self.overlap else 0)),
                                        predicted_descriptors=self.desc_bytes[g], measured=dict(me),
                                        old_allocation_buffers=self.es * sum(self.mx_old.values())))
        self.n = B.n
        log(f'su2ed distsym: kagome {self.N}, S = {Stot}, irrep {irrep} of {len(self.little)} ops, stored {B.n:,} '
            f'(momentum sector {self.dim:,}), {P} cards, {nK} chunks x {nO} output x {nI} input groups, fp32={self.fp32}, home pieces {[round(n * self.es / 1e9, 2) for n in self.home_n]} GB, '
            f'set-up {self.setup}')

    def _card_sizes(self, sizes, osize):
        """Elements of every buffer of every card (the largest (chunk, group) of that card), and the used length of the
        chunk output per (c, chunk, output group) and card (for the zero fill)."""
        out = []
        self.yl_used = {ck: [int(sizes[L['out_blocks'][g]].sum()) for g in range(self.P)] for ck, L in self.lout.items()}
        self.xl_used = {ck: [max([o + n for (s_, d_), (o, n) in L['in_seg'].items() if d_ == g and n] or [0]) for g in range(self.P)]
                        for ck, L in self.lin.items()}
        end = lambda segs, keep: max([o_ + n for key, (o_, n) in segs.items() if n and keep(key)] or [0])
        for g in range(self.P):                                 # extents (segments start on aligned offsets)
            out.append(dict(
                xl=max(end(L['in_seg'], lambda kk: kk[1] == g) for L in self.lin.values()),
                yl=max(u[g] for u in self.yl_used.values()),
                pack=max(end(L['pack_seg'], lambda kk: kk[0] == g) for L in self.lin.values()),
                pbuf=max(end(L['pf_seg'], lambda kk: kk[0] == g) for L in self.lout.values()),
                recv=max(end(L['recv_seg'], lambda kk: kk[1] == g) for L in self.lout.values())))
            assert out[-1]['xl'] >= max(int(sum(int(osize[o]) for o in L['in_orbs'][g])) for L in self.lin.values())
        return out

    def _desc_bytes(self, B):
        """Device bytes per card of the tables (pinv, psgn, R) and of all pack, fold and receive descriptor arrays."""
        tab = B.pinv.nbytes + B.psgn.nbytes + B.Rpool.nbytes
        out = []
        for g in range(self.P):
            n = tab
            for L in self.lin.values():
                n += sum(np.asarray(v).nbytes for k, v in L['pack'][g].items() if k != 'n')
            for L in self.lout.values():
                n += sum(np.asarray(v).nbytes for k, v in L['fold'][g].items() if k not in ('n', 'orbs'))
                n += sum(8 * len(a) for t in L['recv'][g] for a in t)
            out.append(int(n))
        return out

    def _out_ok_tab(self, c):
        """Integer table (padded spin index, momentum) -> output part-a group kO for layout c."""
        P_ = self.host.part; tl = list(P_.tS)
        t2i = {t: i + 1 for i, t in enumerate(tl)}
        oa = np.full((len(tl) + 2, P_.nk), -1, np.int64)
        for (t, k), grp in self.agO_lab[c].items():
            oa[t2i[t], k] = grp
        return oa

    def _out_ok(self, c, kO):
        """Allowed output part-a labels of group kO as a table over (padded spin index, momentum), for the plan."""
        P_ = self.host.part; tl = list(P_.tS)
        oa = np.zeros((len(tl) + 2, P_.nk), bool)
        for (t, k), grp in self.agO_lab[c].items():
            if grp == kO:
                oa[tl.index(t) + 1, k] = True
        return oa

    def _keys(self):
        for c in DI.ORDER:
            for k in range(self.nchunks):
                for kO in range(self.nosplit):
                    for kI in range(self.nisplit):
                        yield c, k, kO, kI

    def _dry_budget(self, A1, A2, K, Stot, H, B, osize, nK, t0, log):
        """Per-card bytes of every buffer of a run, the stage buffer T and the GEMM count of the plan."""
        import su2ed_cpu as C
        P = self.P; nO, nI = self.nosplit, self.nisplit
        on12 = B.on12; es = self.es
        eng = C.SU2CPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=self.pairb, fp32=self.fp32)
        eng.xl = eng.yl = np.zeros(1, self.vdtype)
        eng.q0_diag, eng.orient = self.q0, self.orient
        shared_meta = eng._plan_meta()
        out_tabs = [self._out_ok_tab(c) for c in range(3)]
        per = []
        for g in range(P):
            sz = self.card_sizes[g]                             # the same table the GPU allocation uses
            xl, yl, pk, pb, rv = (max(sz[k], 1) for k in ('xl', 'yl', 'pack', 'pbuf', 'recv'))
            eng_g = C.SU2CPU(A1, A2, K=K, Stot=Stot, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=self.pairb, fp32=self.fp32)
            eng_g.xl = eng_g.yl = np.zeros(1, self.vdtype)
            eng_g.q0_diag, eng_g.orient = self.q0, self.orient
            eng_g._plan_meta(shared_meta)
            Tmax, ngemm, ts = 0, 0, time.time()
            if not self.orient:
                for c in DI.ORDER:
                    bl_list = [B.oblkb[o, :on12[o]] for k in range(nK) for kI in range(nI)
                               for o in self.lin[c, k, kI]['in_orbs'][g]]
                    bl_all = np.sort(np.concatenate(bl_list)) if bl_list else np.zeros(0, np.int64)
                    if not len(bl_all):
                        continue
                    calls_c, Tc = eng_g._plan_fast_partitioned(
                        DI.SPECTATOR_PAIR[c], bl_all, self.chunk_of[c], self.agI[c], out_tabs[c],
                        self.in_off[c], self.out_off[c], nK, nO, nI, meta=shared_meta)
                    Tmax = max(Tmax, Tc)
                    for cl_ in calls_c.values():
                        for _, s1g, s2all in cl_:
                            ngemm += sum(len(gr['A']) for gr in s1g)
                            for col in s2all:
                                ngemm += len(col['A']) if col.get('packed') else sum(len(v[0]) for v in col.values())
            else:
                for c, k, kO, kI in self._keys():
                    Li, Lo = self.lin[c, k, kI], self.lout[c, k, kO]
                    owned = set(int(b) for o in Li['in_orbs'][g] for b in B.oblkb[o, :on12[o]])
                    if not owned:
                        continue
                    eng_g.owned, eng_g.boff_in, eng_g.boff, eng_g.out_a_ok = owned, Li['in_off'][g], Lo['out_off'][g], self._out_ok(c, kO)
                    Tmax = max(Tmax, eng_g._plan_fast(pairs=(DI.SPECTATOR_PAIR[c],), finalize=False))
                    for _, s1g, s2all in eng_g.calls:
                        ngemm += sum(len(gr['A']) for gr in s1g)
                        for col in s2all:
                            ngemm += len(col['A']) if col.get('packed') else sum(len(v[0]) for v in col.values())
            aseq, _ = _arena_layout(sz, Tmax, es, False)
            aov, _ = _arena_layout(sz, Tmax, es, True)
            per.append(dict(home_piece=self.home_n[g] * es, xl=xl * es, yl=yl * es, pack=pk * es, pbuf=pb * es, recv=rv * es, T=max(Tmax, 1) * es,
                            xst=xl * es if self.overlap else 0,
                            arena_seq=aseq, arena_overlap=aov,
                            descriptors=self.desc_bytes[g], gemms=ngemm, plan_pointer_bytes_est=ngemm * 3 * 8,
                            plan_seconds=round(time.time() - ts, 1)))
            log(f'dry budget card {g}: {per[-1]}')
        self.budget = per
        self.n = B.n
        self.setup = dict(host=round(self.t_host_, 1), layouts=round(self.t_layouts_, 1),
                          fold_orbs=round(self.t_fold_orbs_, 1), dry_plan=round(sum(b['plan_seconds'] for b in per), 1),
                          total=round(time.time() - t0, 1))

    def _fold_orbs(self, B, osize, dorb):
        """Receive tables: for every (c, k), home g and source card h, the (dst offset in the piece, src offset in recv,
        length) of each orbit.  One add launch per source card: an orbit can get partial sums from several cards, and
        within one launch every orbit appears once (no two thread blocks add into the same numbers)."""
        for L in self.lout.values():
            by_h = []
            for h in range(self.P):
                f = L['fold'][h]
                orbs = f['orbs']
                if len(orbs):
                    ha = self.home[orbs]
                    chg = np.flatnonzero(ha[1:] != ha[:-1]) + 1
                    st = np.r_[0, chg]; en = np.r_[chg, len(orbs)]
                    mp = {int(ha[s]): (int(s), int(e)) for s, e in zip(st, en)}
                else:
                    mp = {}
                by_h.append((f, mp))
            for g in range(self.P):
                per_h = []
                for h in range(self.P):
                    pn = L['pf_seg'][h, g][1]
                    f, mp = by_h[h]
                    if pn and g in mp:
                        po = L['pf_seg'][h, g][0]
                        s, e = mp[g]
                        os_ = f['orbs'][s:e]
                        dst = self.hoff[os_]
                        src = f['ovoff'][s:e] if h == g else (L['recv_seg'][h, g][0] - po + f['ovoff'][s:e])
                        ln = osize[os_]
                        if len(ln) > 1:
                            brk = (dst[:-1] + ln[:-1] != dst[1:]) | (src[:-1] + ln[:-1] != src[1:])
                            st_ = np.flatnonzero(np.r_[True, brk])
                            dst = dst[st_]; src = src[st_]
                            ln = np.add.reduceat(ln, st_)
                        ADD_CHUNK = 1 << 15
                        nt = (ln + ADD_CHUNK - 1) // ADD_CHUNK
                        rep = np.repeat(np.arange(len(ln), dtype=np.int64), nt)
                        starts = np.repeat(np.cumsum(nt) - nt, nt)
                        off = (np.arange(len(rep), dtype=np.int64) - starts) * ADD_CHUNK
                        c_dst = dst[rep] + off
                        c_src = src[rep] + off
                        c_ln = np.minimum(ln[rep] - off, ADD_CHUNK)
                    else:
                        z0 = np.zeros(0, np.int64)
                        c_dst = c_src = c_ln = z0
                    per_h.append((c_dst, c_src, c_ln))
                L['recv'][g] = per_h

    # ------------------------------------------------------------------ vectors
    def _loc(self):
        """(card, its record) of this process's cards"""
        return [(g, cd) for g, cd in enumerate(self.cards) if cd is not None]

    def empty(self):
        out = []
        for g, cd in enumerate(self.cards):
            if cd is None:
                out.append(None); continue
            with cp.cuda.Device(cd['dev']):
                out.append(cp.zeros(max(self.home_n[g], 1), dtype=self.vdtype))
        return out

    def scatter(self, v):
        """home pieces of a whole stored vector (su2ed_symfast order)"""
        out = self.empty()
        for g, cd in self._loc():
            idx = np.concatenate([np.arange(self.B.ovoff[o], self.B.ovoff[o] + self.B.on12[o] * int(np.prod(self.B.odims.reshape(-1, 3)[o])))
                                  for o in self.home_orbs[g]]) if len(self.home_orbs[g]) else np.zeros(0, np.int64)
            with cp.cuda.Device(cd['dev']):
                out[g][:len(idx)] = cp.asarray(v[idx], dtype=self.vdtype)
        return out

    def gather(self, vs):
        """the whole stored vector on every process (with a link: the peer's pieces come through it)"""
        v = np.zeros(self.B.n, dtype=self.vdtype)
        pieces = {g: cp.asnumpy(vs[g][:self.home_n[g]]) for g, cd in self._loc()}
        if self.link is not None:
            mine = np.concatenate([pieces[g] for g in sorted(pieces)]) if pieces else np.zeros(0, dtype=self.vdtype)
            with cp.cuda.Device(self.cards[min(self.mine)]['dev']):
                other = cp.asnumpy(self.link.sendrecv(cp.asarray(mine), tag=41))
            o_ = 0
            for g in range(self.P):
                if g not in self.mine:
                    pieces[g] = other[o_:o_ + self.home_n[g]]; o_ += self.home_n[g]
        for g in range(self.P):
            idx = np.concatenate([np.arange(self.B.ovoff[o], self.B.ovoff[o] + self.B.on12[o] * int(np.prod(self.B.odims.reshape(-1, 3)[o])))
                                  for o in self.home_orbs[g]]) if len(self.home_orbs[g]) else np.zeros(0, np.int64)
            v[idx] = pieces[g][:len(idx)]
        return v

    def dot(self, a, b):
        tot = 0.0
        for g, cd in self._loc():
            with cp.cuda.Device(cd['dev']):
                n = self.home_n[g]
                if not n:
                    continue
                if self.fp32:
                    nb = min(1024, max(1, (n + 255) // 256))
                    cd['dotk']((nb,), (256,), (np.int64(n), a[g], b[g], cd['dot_buf']))
                    tot += float(cd['dot_buf'][:nb].sum())
                else:
                    tot += float(cublas.dot(a[g][:n], b[g][:n]))
        return float(self.link.allreduce(tot)) if self.link is not None else tot

    # ------------------------------------------------------------------ product
    def _sync(self):
        for g, cd in self._loc():
            with cp.cuda.Device(cd['dev']):
                cp.cuda.Device().synchronize()

    def _par(self, f):
        loc = [g for g, _ in self._loc()]
        if len(loc) == 1:
            return f(loc[0])
        if self._pool is not None:
            futs = [self._pool.submit(f, g) for g in loc]
            for fut in futs:
                fut.result()
        else:
            th = [threading.Thread(target=f, args=(g,)) for g in loc]
            [t.start() for t in th]; [t.join() for t in th]

    def _local_moves(self, seg_src, seg_dst, src, dst, items):
        """Peer copies (card g -> card h) of the segments of buffer src into buffer dst between this process's cards, on
        per-peer receiving streams in shift order; the segments to and from the peer process are appended to items as
        (g, h, slice, sent by this process)."""
        P = self.P
        for shift in range(P):
            for h in range(P):
                g = (h + shift) % P
                so, n = seg_src[g, h]; do, dn = seg_dst[g, h]
                if not n or not dn:
                    continue
                cg, ch = self.cards[g], self.cards[h]
                if cg is not None and ch is not None:
                    st = ch['p2p_streams'][g]
                    with cp.cuda.Device(ch['dev']):
                        if g == h:
                            cp.cuda.runtime.memcpyAsync(ch[dst].data.ptr + do * self.es, cg[src].data.ptr + so * self.es,
                                                        n * self.es, cp.cuda.runtime.memcpyDeviceToDevice, st.ptr)
                        else:
                            cp.cuda.runtime.memcpyPeerAsync(ch[dst].data.ptr + do * self.es, ch['dev'], cg[src].data.ptr + so * self.es,
                                                            cg['dev'], n * self.es, st.ptr)
                elif cg is not None:
                    items.append((g, h, cg[src][so:so + n], True))
                elif ch is not None:
                    items.append((g, h, ch[dst][do:do + n], False))

    def _exchange(self, items):
        """One exchange with the peer process (CardGroup or link); returns (seconds, bytes this process sent)."""
        if not items and self.link is None:
            return 0.0, 0
        t = time.time()
        if self.group is not None:
            self.group.exchange([(g, h, a) for g, h, a, _ in items])
        else:
            self.link.exchange([a for _, _, a, snd in items if snd], [a for _, _, a, snd in items if not snd])
        return time.time() - t, sum(int(a.nbytes) for _, _, a, snd in items if snd)

    def _sync_side(self):
        for g, cd in self._loc():
            cd['stream'].synchronize()
            for st in cd['p2p_streams']:
                st.synchronize()

    def _move(self, seg_src, seg_dst, src, dst):
        """Copy the segments (card g -> card h) of buffer src on g into buffer dst on h: peer copies between this
        process's cards, one link.exchange for the segments to and from the peer process."""
        items = []
        self._local_moves(seg_src, seg_dst, src, dst, items)
        tl, self.link_bytes = self._exchange(items)
        self._sync_side()
        return tl

    # kernel launches shared by the two product paths (on the current stream of the card's device)
    def _launch_pack(self, cd, g, c, k, kI):
        a, b = DI.SPECTATOR_PAIR[c]; perm = (a, c, b); I = np.int32
        pk = self.lin[c, k, kI]['pack'][g]
        if pk['n']:
            d = cd['pack_d'][c, k, kI]
            cd['ke']((pk['n'],), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['odims'], d['on12'], d['ovoff'],
                                          d['ofac'], d['oblk'], I(self.B.n12max), self._xs[g], cd['pack'],
                                          I(perm[0]), I(perm[1]), I(perm[2])))

    def _launch_fold(self, cd, h, c, k, kO):
        pair = DI.SPECTATOR_PAIR[c]; a, b = pair; perm = (a, c, b); I = np.int32
        if (c, k, kO) in cd.get('mixo', {}):                    # outputs back into the storage basis first
            cd['eng'].mix_run(cd['mixo'][c, k, kO], pair, cd['yl'], 1)
        f = self.lout[c, k, kO]['fold'][h]
        if f['n']:
            d = cd['fold_d'][c, k, kO]; tb = cd['tab']
            cd['kf']((f['n'],), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['optr'], d['odims'], d['on12'], d['ovoff'],
                                         d['oscale'], d['dsig'], d['dtab'], d['dsrc'], d['dR'], d['dchi'], tb['pinv'],
                                         tb['psgn'], tb['Rpool'], I(self.B.n12max), cd['yl'], cd['pbuf'], I(0),
                                         I(perm[0]), I(perm[1]), I(perm[2])))

    def _launch_add_one(self, cd, g, h, c, k, kO, ys):
        dst, src, ln = cd['recv_d'][c, k, kO][h]
        if len(ln):
            buf = cd['pbuf'] if h == g else cd['recv']
            cd['add']((len(ln),), (256,), (dst, src, ln, buf, ys[g]))

    def _launch_adds(self, cd, g, c, k, kO, ys):
        for h in range(self.P):
            self._launch_add_one(cd, g, h, c, k, kO, ys)

    def _launch_gemms(self, cd, key):
        c, k, kO, kI = key; pair = DI.SPECTATOR_PAIR[c]
        if (c, k, kI) in cd.get('mixi', {}):                   # inputs into the pair-coupled basis
            cd['eng'].mix_run(cd['mixi'][c, k, kI], pair, cd['xl'], 0)
        for _, c1, c2 in cd['exe'].get(key, []):
            G.gg.run(c1)
            for cc in c2:
                G.gg.run(cc)

    def _zero_yl(self, cd, g, unit):
        if self.full_fill:
            cd['yl'].fill(0)
        else:                                                   # only what this output group writes and the fold reads
            n_ = self.yl_used[unit][g]
            if n_:
                cd['yl'][:n_].fill(0)

    def matvec(self, xs, ys, timing=None, accumulate=False):
        tm = timing if timing is not None else {}
        loc = self._loc()
        self._xs = xs
        if not accumulate:
            for g, cd in loc:
                with cp.cuda.Device(cd['dev']):
                    ys[g].fill(0)
        if self.q0:                                             # q = 0 terms: ys += d_orbit xs on the home pieces
            for g, cd in loc:
                with cp.cuda.Device(cd['dev']):
                    n_, d = cd['diag']
                    if n_:
                        cd['kd']((n_,), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['odims'], d['on12'], d['ovoff'], d['dorb'], xs[g], ys[g]))
        self._sync()
        if self.overlap:
            self._matvec_overlap(ys, tm)
            self._xs = None
            return ys
        for c in DI.ORDER:
            for k in range(self.nchunks):
                for kO in range(self.nosplit):
                    Lo = self.lout[c, k, kO]
                    for g, cd in loc:
                        with cp.cuda.Device(cd['dev']):
                            self._zero_yl(cd, g, (c, k, kO))
                    for kI in range(self.nisplit):
                        key = (c, k, kO, kI)
                        if not self.active[key]:
                            continue
                        Li = self.lin[c, k, kI]
                        t = time.time()
                        for g, cd in loc:                      # 1. pack (expand) on the home cards
                            with cp.cuda.Device(cd['dev']):
                                self._launch_pack(cd, g, c, k, kI)
                        self._sync()
                        tl = self._move(Li['pack_seg'], Li['in_seg'], 'pack', 'xl')
                        tm['in', c] = tm.get(('in', c), 0.0) + time.time() - t
                        if self.link is not None:
                            tm['link_in', c] = tm.get(('link_in', c), 0.0) + tl
                            tm['link_in_GB', c] = tm.get(('link_in_GB', c), 0.0) + self.link_bytes / 1e9
                        t = time.time()

                        def gemms(g, key=key):                 # 2. GEMMs of this input group into this output group
                            cd = self.cards[g]
                            with cp.cuda.Device(cd['dev']):
                                self._launch_gemms(cd, key)
                                cp.cuda.Device().synchronize()
                        self._par(gemms)
                        tm['gemm', c] = tm.get(('gemm', c), 0.0) + time.time() - t
                    t = time.time()
                    for h, cd in loc:                          # 3. fold the outputs of this group into partial sums
                        with cp.cuda.Device(cd['dev']):
                            self._launch_fold(cd, h, c, k, kO)
                    self._sync()
                    tl = self._move(Lo['pf_seg'], Lo['recv_seg'], 'pbuf', 'recv')
                    if self.link is not None:
                        tm['link_out', c] = tm.get(('link_out', c), 0.0) + tl
                        tm['link_out_GB', c] = tm.get(('link_out_GB', c), 0.0) + self.link_bytes / 1e9
                    for g, cd in loc:                          # 4. add into the home pieces, one launch per source card
                        with cp.cuda.Device(cd['dev']):
                            self._launch_adds(cd, g, c, k, kO, ys)
                    self._sync()
                    tm['out', c] = tm.get(('out', c), 0.0) + time.time() - t
        self._xs = None
        return ys

    def _matvec_overlap_local(self, ys, tm):
        """GPU-event-driven pipelined product for single-node runs (zero mid-loop host barriers).
        Arena aliasing (_arena_layout): pack shares its start with pbuf, and xst overlaps pbuf and recv.  Two events
        per card carry the cross-step ordering independently of which copies a step happens to have:
        side_ev[g], the last work on the side stream of g (adds, pack), is waited by every fold on g (pbuf is
        rewritten only after the previous adds and pack); free_ev[g], recorded on the side stream of g after its adds
        and after every copy out of its pbuf, is waited by every copy into xst on g."""
        loc = self._loc()
        P = self.P
        steps = [key for key in self._keys() if self.active[key]]
        if not steps:
            return
        unit = lambda key: key[:3]
        add = lambda name, c, v: tm.__setitem__((name, c), tm.get((name, c), 0.0) + v)
        RING = 3
        slot_done = [[None] * P for _ in range(RING)]
        gev = []
        cev = []
        side_ev = [None] * P
        free_ev = [None] * P

        # Prologue: pack and transfer steps[0] into xst
        c0, k0, kO0, kI0 = steps[0]
        Li0 = self.lin[c0, k0, kI0]
        pack_ev = [None] * P
        c0_e0 = cp.cuda.Event()
        with cp.cuda.Device(self.cards[loc[0][0]]['dev']), self.cards[loc[0][0]]['stream']:
            c0_e0.record(self.cards[loc[0][0]]['stream'])
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']), cd['stream']:
                self._launch_pack(cd, g, c0, k0, kI0)
                ev = cp.cuda.Event(disable_timing=True); ev.record(cd['stream']); pack_ev[g] = ev; side_ev[g] = ev
        c0_e1 = cp.cuda.Event()
        with cp.cuda.Device(self.cards[loc[0][0]]['dev']), self.cards[loc[0][0]]['stream']:
            c0_e1.record(self.cards[loc[0][0]]['stream'])
        cev.append((c0, c0_e0, c0_e1))
        prev_in_ev = [[None] * P for _ in range(P)]
        for shift in range(P):
            for h in range(P):
                g = (h + shift) % P
                so, n = Li0['pack_seg'][g, h]; do, dn = Li0['in_seg'][g, h]
                if not n or not dn:
                    continue
                cg, ch = self.cards[g], self.cards[h]
                st = ch['p2p_streams'][g]
                with cp.cuda.Device(ch['dev']), st:
                    st.wait_event(pack_ev[g])
                    if g == h:
                        cp.cuda.runtime.memcpyAsync(ch['xst'].data.ptr + do * self.es, cg['pack'].data.ptr + so * self.es,
                                                    n * self.es, cp.cuda.runtime.memcpyDeviceToDevice, st.ptr)
                    else:
                        cp.cuda.runtime.memcpyPeerAsync(ch['xst'].data.ptr + do * self.es, ch['dev'], cg['pack'].data.ptr + so * self.es,
                                                        cg['dev'], n * self.es, st.ptr)
                    ev = cp.cuda.Event(disable_timing=True); ev.record(st); prev_in_ev[g][h] = ev

        pending_fold = None
        g0, cd0 = loc[0]
        for i, key in enumerate(steps):
            c, k, kO, kI = key
            slot = i % RING
            if i >= RING:
                for g, _ in loc:
                    ev_s = slot_done[slot][g]
                    if ev_s is not None:
                        ev_s.synchronize()
            ready_ev = [None] * P
            t_l0 = time.time()
            for g, cd in loc:
                with cp.cuda.Device(cd['dev']):
                    cur_s = cp.cuda.get_current_stream()
                    for src in range(P):
                        ev_in = prev_in_ev[src][g]
                        if ev_in is not None:
                            cur_s.wait_event(ev_in)
                    n_in = self.xl_used[c, k, kI][g]
                    if n_in:
                        cp.cuda.runtime.memcpyAsync(cd['xl'].data.ptr, cd['xst'].data.ptr, n_in * self.es,
                                                    cp.cuda.runtime.memcpyDeviceToDevice, cur_s.ptr)
                    if pending_fold is not None:
                        for dst in range(P):
                            ev_out = prev_in_ev[g][dst]
                            if ev_out is not None:
                                cur_s.wait_event(ev_out)
                        if side_ev[g] is not None:
                            cur_s.wait_event(side_ev[g])
                        self._launch_fold(cd, g, *pending_fold)
                    if i == 0 or unit(steps[i - 1]) != unit(key):
                        self._zero_yl(cd, g, unit(key))
                    ev = cp.cuda.Event(disable_timing=True); ev.record(cur_s); ready_ev[g] = ev
                    e0 = cp.cuda.Event(); e0.record(cur_s)
                    self._launch_gemms(cd, key)
                    e1 = cp.cuda.Event(); e1.record(cur_s); gev.append((c, g, e0, e1))
            add('launch', c, time.time() - t_l0)

            out_unit = pending_fold
            pending_fold = None
            recv_ev = [[None] * P for _ in range(P)]
            subA_ev = [None] * P
            ce0 = ce1 = None

            if out_unit is not None:
                Lo = self.lout[out_unit]
                for shift in range(1, P):
                    for g in range(P):
                        h = (g + shift) % P
                        so, n = Lo['pf_seg'][h, g]; do, dn = Lo['recv_seg'][h, g]
                        if not n or not dn:
                            continue
                        ch, cg = self.cards[h], self.cards[g]
                        st = cg['p2p_streams'][h]
                        with cp.cuda.Device(cg['dev']), st:
                            st.wait_event(ready_ev[h])
                            st.wait_event(ready_ev[g])
                            cp.cuda.runtime.memcpyPeerAsync(cg['recv'].data.ptr + do * self.es, cg['dev'], ch['pbuf'].data.ptr + so * self.es,
                                                            ch['dev'], n * self.es, st.ptr)
                            ev = cp.cuda.Event(disable_timing=True); ev.record(st); recv_ev[h][g] = ev
                for g, cd in loc:
                    with cp.cuda.Device(cd['dev']), cd['stream']:
                        cd['stream'].wait_event(ready_ev[g])
                        if g == g0:
                            ce0 = cp.cuda.Event(); ce0.record(cd['stream'])
                        self._launch_add_one(cd, g, g, *out_unit, ys)
                        for shift in range(1, P):
                            h = (g + shift) % P
                            ev_r = recv_ev[h][g]
                            if ev_r is not None:
                                cd['stream'].wait_event(ev_r)
                            self._launch_add_one(cd, g, h, *out_unit, ys)
                        ev = cp.cuda.Event(disable_timing=True); ev.record(cd['stream']); subA_ev[g] = ev
                        for dst in range(P):                    # copies out of pbuf of g done as well
                            ev_r = recv_ev[g][dst] if dst != g else None
                            if ev_r is not None:
                                cd['stream'].wait_event(ev_r)
                        ev = cp.cuda.Event(disable_timing=True); ev.record(cd['stream']); free_ev[g] = ev; side_ev[g] = ev

            if i + 1 < len(steps):
                c_n, k_n, kO_n, kI_n = steps[i + 1]
                Li = self.lin[c_n, k_n, kI_n]
                pack_ev = [None] * P
                for g, cd in loc:
                    with cp.cuda.Device(cd['dev']), cd['stream']:
                        if out_unit is not None:
                            for dst in range(P):
                                if dst != g:
                                    ev_r = recv_ev[g][dst]
                                    if ev_r is not None:
                                        cd['stream'].wait_event(ev_r)
                        else:
                            for dst in range(P):
                                ev_p = prev_in_ev[g][dst]
                                if ev_p is not None:
                                    cd['stream'].wait_event(ev_p)
                            if g == g0:
                                ce0 = cp.cuda.Event(); ce0.record(cd['stream'])
                        self._launch_pack(cd, g, c_n, k_n, kI_n)
                        ev = cp.cuda.Event(disable_timing=True); ev.record(cd['stream']); pack_ev[g] = ev; side_ev[g] = ev
                cur_in_ev = [[None] * P for _ in range(P)]
                for shift in range(P):
                    for h in range(P):
                        g = (h + shift) % P
                        so, n = Li['pack_seg'][g, h]; do, dn = Li['in_seg'][g, h]
                        if not n or not dn:
                            continue
                        cg, ch = self.cards[g], self.cards[h]
                        st = ch['p2p_streams'][g]
                        with cp.cuda.Device(ch['dev']), st:
                            st.wait_event(pack_ev[g])
                            st.wait_event(ready_ev[h])
                            if free_ev[h] is not None:          # xst of h overlaps pbuf/recv of h
                                st.wait_event(free_ev[h])
                            if g == h:
                                cp.cuda.runtime.memcpyAsync(ch['xst'].data.ptr + do * self.es, cg['pack'].data.ptr + so * self.es,
                                                            n * self.es, cp.cuda.runtime.memcpyDeviceToDevice, st.ptr)
                            else:
                                cp.cuda.runtime.memcpyPeerAsync(ch['xst'].data.ptr + do * self.es, ch['dev'], cg['pack'].data.ptr + so * self.es,
                                                                cg['dev'], n * self.es, st.ptr)
                            ev = cp.cuda.Event(disable_timing=True); ev.record(st); cur_in_ev[g][h] = ev
                prev_in_ev = cur_in_ev

            if ce0 is not None:
                ce1 = cp.cuda.Event()
                with cp.cuda.Device(cd0['dev']), cd0['stream']:
                    ce1.record(cd0['stream'])
                cev.append((c, ce0, ce1))

            for g, cd in loc:
                with cp.cuda.Device(cd['dev']):
                    ev = cp.cuda.Event(disable_timing=True); ev.record(); slot_done[slot][g] = ev
            if i + 1 == len(steps) or unit(steps[i + 1]) != unit(key):
                pending_fold = unit(key)

        # Epilogue: fold and distribute final output group
        c_e = pending_fold[0]
        ready_ev = [None] * P
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']):
                cur_s = cp.cuda.get_current_stream()
                for dst in range(P):
                    ev_out = prev_in_ev[g][dst]
                    if ev_out is not None:
                        cur_s.wait_event(ev_out)
                if side_ev[g] is not None:
                    cur_s.wait_event(side_ev[g])
                self._launch_fold(cd, g, *pending_fold)
                ev = cp.cuda.Event(disable_timing=True); ev.record(cur_s); ready_ev[g] = ev
        Lo = self.lout[pending_fold]
        recv_ev = [[None] * P for _ in range(P)]
        for shift in range(1, P):
            for g in range(P):
                h = (g + shift) % P
                so, n = Lo['pf_seg'][h, g]; do, dn = Lo['recv_seg'][h, g]
                if not n or not dn:
                    continue
                ch, cg = self.cards[h], self.cards[g]
                st = cg['p2p_streams'][h]
                with cp.cuda.Device(cg['dev']), st:
                    st.wait_event(ready_ev[h])
                    st.wait_event(ready_ev[g])
                    cp.cuda.runtime.memcpyPeerAsync(cg['recv'].data.ptr + do * self.es, cg['dev'], ch['pbuf'].data.ptr + so * self.es,
                                                    ch['dev'], n * self.es, st.ptr)
                    ev = cp.cuda.Event(disable_timing=True); ev.record(st); recv_ev[h][g] = ev
        ee0 = cp.cuda.Event(); ee1 = cp.cuda.Event()
        with cp.cuda.Device(cd0['dev']), cd0['stream']:
            ee0.record(cd0['stream'])
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']), cd['stream']:
                cd['stream'].wait_event(ready_ev[g])
                self._launch_add_one(cd, g, g, *pending_fold, ys)
                for shift in range(1, P):
                    h = (g + shift) % P
                    ev_r = recv_ev[h][g]
                    if ev_r is not None:
                        cd['stream'].wait_event(ev_r)
                    self._launch_add_one(cd, g, h, *pending_fold, ys)
        with cp.cuda.Device(cd0['dev']), cd0['stream']:
            ee1.record(cd0['stream'])
        cev.append((c_e, ee0, ee1))
        self._sync(); self._sync_side()
        for c_, g_, e0, e1 in gev:
            dt = cp.cuda.get_elapsed_time(e0, e1) / 1e3
            add('gemm_gpu', c_, dt)
            add('gemm_card', g_, dt)
        for c_, e0, e1 in cev:
            add('comm_gpu', c_, cp.cuda.get_elapsed_time(e0, e1) / 1e3)

    def _matvec_overlap(self, ys, tm):
        """Pipelined product.  Default stream of every card: [fold of the previous output group] [zero the chunk output]
        copy of the staged inputs into the chunk input, GEMMs.  While those GEMMs run, the host packs the next step's
        inputs on the side streams and moves them (peer copies, one link.exchange together with the previous output
        group's partial sums) into the staging buffer, then adds the received partial sums on the side streams.
        Every buffer has one writer at a time: the staging buffer is refilled only after the copy out of it, the
        partial-sum buffers only after their transfer and adds (GPU events on single-node, host waits with link)."""
        if self.link is None:
            return self._matvec_overlap_local(ys, tm)
        loc = self._loc()
        steps = [key for key in self._keys() if self.active[key]]
        if not steps:
            return
        unit = lambda key: key[:3]
        add = lambda name, c, v: tm.__setitem__((name, c), tm.get((name, c), 0.0) + v)

        def pack_and_list(key, items):                          # pack on the side streams, copies into the staging buffer
            c, k, kO, kI = key
            for g, cd in loc:
                with cp.cuda.Device(cd['dev']), cd['stream']:
                    self._launch_pack(cd, g, c, k, kI)
            self._sync_side()
            Li = self.lin[c, k, kI]
            self._local_moves(Li['pack_seg'], Li['in_seg'], 'pack', 'xst', items)

        t = time.time()
        items = []
        pack_and_list(steps[0], items)
        tl, nb = self._exchange(items)
        self._sync_side()
        add('comm', steps[0][0], time.time() - t); add('link', steps[0][0], tl); add('link_GB', steps[0][0], nb / 1e9)
        pending_fold = pending_out = None
        gev = []

        def comm_phase(i, c, ready, out_unit, err):
            # runs in its own thread: GEMM launches may block the main thread until earlier GEMMs finish.
            # Sub-phase A (out_unit: pbuf -> recv -> ys) finishes _sync_side() before Sub-phase B (pack -> xst),
            # so pbuf/recv and pack/xst safely share the same arena slice.
            try:
                t = time.time()
                for ev in ready:                                # previous GEMMs, fold and the copy out of xst are done
                    ev.synchronize()
                add('wait', c, time.time() - t)
                t = time.time()
                tl_tot, nb_tot = 0.0, 0
                if out_unit is not None:                        # partial sums of the previous output group
                    items_out = []
                    Lo = self.lout[out_unit]
                    self._local_moves(Lo['pf_seg'], Lo['recv_seg'], 'pbuf', 'recv', items_out)
                    tl1, nb1 = self._exchange(items_out)
                    self._sync_side()
                    for g, cd in loc:
                        with cp.cuda.Device(cd['dev']), cd['stream']:
                            self._launch_adds(cd, g, *out_unit, ys)
                    self._sync_side()
                    tl_tot += tl1; nb_tot += nb1
                if i + 1 < len(steps):                          # inputs of the next step
                    items_in = []
                    pack_and_list(steps[i + 1], items_in)
                    tl2, nb2 = self._exchange(items_in)
                    self._sync_side()
                    tl_tot += tl2; nb_tot += nb2
                add('comm', c, time.time() - t); add('link', c, tl_tot); add('link_GB', c, nb_tot / 1e9)
            except BaseException as e:
                err.append(e)

        for i, key in enumerate(steps):
            c, k, kO, kI = key
            ready = []
            for g, cd in loc:
                with cp.cuda.Device(cd['dev']):
                    n_in = self.xl_used[c, k, kI][g]
                    if n_in:                                    # copy xst -> xl BEFORE fold writes pbuf (xst shares arena with pack/pbuf)
                        cp.cuda.runtime.memcpyAsync(cd['xl'].data.ptr, cd['xst'].data.ptr, n_in * self.es,
                                                    cp.cuda.runtime.memcpyDeviceToDevice, cp.cuda.get_current_stream().ptr)
                    if pending_fold is not None:
                        self._launch_fold(cd, g, *pending_fold)
                    if i == 0 or unit(steps[i - 1]) != unit(key):
                        self._zero_yl(cd, g, unit(key))
                    ev = cp.cuda.Event(disable_timing=True); ev.record(); ready.append(ev)
            if pending_fold is not None:
                pending_out, pending_fold = pending_fold, None
            err = []
            th = threading.Thread(target=comm_phase, args=(i, c, ready, pending_out, err))
            th.start()
            t = time.time()

            def launch(g, key=key, c=c):                        # GEMMs of this step, one thread per card (a launch can
                cd = self.cards[g]                              # block the host until earlier GEMMs of its card finish)
                with cp.cuda.Device(cd['dev']):
                    e0 = cp.cuda.Event(); e0.record()
                    self._launch_gemms(cd, key)
                    e1 = cp.cuda.Event(); e1.record(); gev.append((c, e0, e1))
            self._par(launch)
            add('launch', c, time.time() - t)
            th.join()
            if err:
                raise err[0]
            pending_out = None
            if i + 1 == len(steps) or unit(steps[i + 1]) != unit(key):
                pending_fold = unit(key)
        t = time.time()
        c = pending_fold[0]
        for g, cd in loc:                                       # the last output group
            with cp.cuda.Device(cd['dev']):
                self._launch_fold(cd, g, *pending_fold)
        self._sync()
        add('wait', c, time.time() - t)
        t = time.time()
        items = []
        Lo = self.lout[pending_fold]
        self._local_moves(Lo['pf_seg'], Lo['recv_seg'], 'pbuf', 'recv', items)
        tl, nb = self._exchange(items)
        self._sync_side()
        for g, cd in loc:
            with cp.cuda.Device(cd['dev']), cd['stream']:
                self._launch_adds(cd, g, *pending_fold, ys)
        self._sync_side()
        add('comm', c, time.time() - t); add('link', c, tl); add('link_GB', c, nb / 1e9)
        for c, e0, e1 in gev:
            add('gemm_gpu', c, cp.cuda.get_elapsed_time(e0, e1) / 1e3)

    _AXPBY = cp.ElementwiseKernel('float64 x, float64 a, float64 b', 'float64 y', 'y = a * x + b * y', 'su2dsym_axpby')
    _SCALE = cp.ElementwiseKernel('float64 a', 'float64 y', 'y = a * y', 'su2dsym_scale')
    _AXPBY32 = cp.ElementwiseKernel('float32 x, float64 a, float64 b', 'float32 y', 'y = (float)(a * (double)x + b * (double)y)', 'su2dsym_axpby32')
    _SCALE32 = cp.ElementwiseKernel('float64 a', 'float32 y', 'y = (float)(a * (double)y)', 'su2dsym_scale32')

    def _scale(self, a, y):
        kern = self._SCALE32 if self.fp32 else self._SCALE
        for g, cd in self._loc():
            with cp.cuda.Device(cd['dev']):
                kern(float(a), y[g][:self.home_n[g]])

    def _axpby(self, a, x, b, y):
        kern = self._AXPBY32 if self.fp32 else self._AXPBY
        for g, cd in self._loc():
            with cp.cuda.Device(cd['dev']):
                n = self.home_n[g]
                kern(x[g][:n], float(a), float(b), y[g][:n])

    old_scale = bool(os.environ.get('SYMDIST_OLDSCALE'))    # A/B: the pure scalings as axpby(0, v, b, u) (reads v)
    full_fill = bool(os.environ.get('SYMDIST_FULLFILL'))    # A/B: zero the whole output buffer per output group

    def _rescale(self, b, u, v):
        """u = b u (the earlier form axpby(0, v, b, u) also read the whole of v)."""
        if self.old_scale:
            self._axpby(0.0, v, b, u)
        else:
            self._scale(b, u)

    def lanczos2(self, tol=None, maxit=500, seed=7, steps=None):
        """Two-vector Lanczos started from H r (r random; the product lies in the symmetric subspace).  Only two vectors
        are allocated: r lives in the second one.  steps: exactly that many steps, no convergence test."""
        if tol is None:
            tol = 1e-6 if self.fp32 else 1e-12
        v, u = self.empty(), self.empty()
        for g, cd in self._loc():
            with cp.cuda.Device(cd['dev']):
                u[g][:self.home_n[g]] = cp.asarray(np.random.default_rng(seed + g).standard_normal(self.home_n[g]), dtype=self.vdtype)
        self.matvec(u, v)
        for g, cd in self._loc():
            with cp.cuda.Device(cd['dev']):
                u[g].fill(0)
        nrm = np.sqrt(self.dot(v, v)); self._scale(1.0 / nrm, v)
        al, be = [], []; b = 0.0; last = None; t0 = time.time(); tmv = 0.0
        n = steps if steps else maxit
        for it in range(n):
            if b:
                self._rescale(-b, u, v)                        # u = -beta q_{j-1}
            t = time.time(); self.matvec(v, u, accumulate=True); tmv += time.time() - t
            a = self.dot(v, u); self._axpby(-a, v, 1.0, u)
            al.append(a); b = np.sqrt(self.dot(u, u)); be.append(b)
            if not steps and it >= 3:
                e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
                if last is not None and abs(e - last) < tol:
                    return e, it + 1, time.time() - t0, tmv
                last = e
            self._rescale(1.0 / b, u, v)                       # u = q_{j+1}
            v, u = u, v
        e = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0]
        return e, n, time.time() - t0, tmv


def main():
    a = sys.argv[1:]
    A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
    cards = [int(x) for x in a[7].split(',')]
    spl = [int(x) for x in a[8].split('x')] if len(a) > 8 else [1]
    nK, nO, nI = (spl + [1, 1])[:3]
    ops = a[9].split(',') if len(a) > 9 and a[9] != '-' else None
    check = 'check' in a[10:]
    fp32 = ('fp32' in a[10:]) or (os.environ.get('SU2ED_FP32', '0') != '0')
    link = rank = None
    if 'link' in a[10:]:                # one process per node (srun --ntasks=2), P / 2 cards each, NCCL between them
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
        from edc.link import Link, CardGroup
        rank = int(os.environ.get('SLURM_PROCID', '0'))
        link = Link.open(rank=rank, device=0, backend=os.environ.get('EDC_LINK_BACKEND', 'auto'))
        print(json.dumps(dict(rank=rank, link=link.info['backend'], host=link.info['local']['host'],
                              peer=link.info['peer']['host'], nccl=link.info.get('nccl_version'))), flush=True)
    E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
    K = Pp.zero if Kname == 'G' else next(i for i in range(Pp.nk) if i != Pp.zero and Pp.add[i, i] == Pp.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    ref = x = None
    if check:                       # one-card fused product (su2ed_symfast on the GPU) of a random stored vector
        M1 = SF.SU2SymFast(A1, A2, K, St, irr, part=Pp, AB=AB, ops=ops, backend='gpu', log=lambda *x: None, q0=False)   # unmodified plan
        # a symmetric stored vector: off the symmetric subspace the q = 0 diagonal and the q = 0 GEMMs act differently
        # (both are exact on it), so a raw random vector would not compare like with like
        x = cp.asnumpy(M1.symmetric(cp.asarray(np.random.default_rng(3).standard_normal(M1.n))))
        ref = cp.asnumpy(M1.matvec(cp.asarray(x)))
        del M1; cp.get_default_memory_pool().free_all_blocks()
    for P in cards:
        group = None
        if link is not None:                # cards rank*q .. rank*q + q - 1 on this process, local devices 0 .. q - 1
            assert P % 2 == 0, 'with a link: the same number of cards on both processes'
            q = P // 2
            mine = list(range(rank * q, rank * q + q))
            if q > 1 or os.environ.get('SU2ED_CARDGROUP', '0') != '0':
                group = CardGroup(link, owner=[g // q for g in range(P)], device=[g % q for g in range(P)],
                                  priority=os.environ.get('SU2ED_NCCL_PRIORITY'))
            M = SU2DistSym(A1, A2, K, St, irr, devices=[g - rank * q if g in mine else -1 for g in range(P)], chunks=nK,
                           ops=ops, part=Pp, AB=AB, osplit=nO, isplit=nI, link=link, mine=mine, group=group, fp32=fp32)
        else:
            M = SU2DistSym(A1, A2, K, St, irr, devices=list(range(P)), chunks=nK, ops=ops, part=Pp, AB=AB, osplit=nO, isplit=nI, fp32=fp32)
        rec = dict(N=M.N, S=St, K=Kname, irrep=irr, group=len(M.little), cards=P, chunks=[nK, nO, nI], stored=M.n, dim=int(M.dim), setup=M.setup,
                   overlap=M.overlap, fp32=M.fp32, memory_bytes=M.memory)
        if link is not None:
            rec.update(rank=rank, link=link.info['backend'] if group is None else 'cardgroup', fingerprint=M.fingerprint)
        xs = M.scatter(x) if check else M.empty()
        if not check:
            for g, cd in M._loc():
                with cp.cuda.Device(cd['dev']):
                    xs[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(g).standard_normal(M.home_n[g]), dtype=M.vdtype)
        ys = M.empty()
        M.matvec(xs, ys)
        if check:
            y = M.gather(ys); rec['max_rel_diff_vs_one_card'] = float(np.abs(y - ref).max() / np.abs(ref).max())
        best, tmb = np.inf, None
        for _ in range(3):
            t = {}; s = time.time(); M.matvec(xs, ys, timing=t); s = time.time() - s
            if s < best:
                best, tmb = s, t
        if link is not None:                                    # the slower process sets the pace
            best = float(link.allreduce(np.array([best, 0.0]) if rank == 0 else np.array([0.0, best])).max())
        rec['product_seconds'] = round(best, 4)
        rec['phases'] = {f'{kk[0]}{kk[1]}': round(v, 4) for kk, v in tmb.items()}
        if 'abtest' in a[10:]:                                  # per-step time with the old/new scaling and zero fill
            ab = {}
            for old_s, full_f in ((False, False), (True, False), (False, True), (True, True), (False, False)):
                M.old_scale, M.full_fill = old_s, full_f
                e, it, tl, tmv = M.lanczos2(steps=20)
                ab.setdefault(f'scale_{"old" if old_s else "new"}_fill_{"full" if full_f else "used"}', []).append(
                    dict(step_s=round(tl / it, 5), product_s=round(tmv / it, 5), other_s=round((tl - tmv) / it, 5), e20=float(e)))
            rec['abtest'] = ab
            M.old_scale = M.full_fill = False
        if 'nolanczos' not in a[10:]:
            e, it, tl, tmv = M.lanczos2()
            rec.update(energy=float(e), steps=it, lanczos_seconds=round(tl, 1), product_seconds_in_lanczos=round(tmv, 1))
        print(json.dumps(rec), flush=True)
        loc = [cd['dev'] for _, cd in M._loc()]
        del M, xs, ys
        if group is not None:
            group.close()
        for d in loc:
            with cp.cuda.Device(d):
                cp.get_default_memory_pool().free_all_blocks()
    if link is not None:
        link.close()


if __name__ == '__main__':
    main()
