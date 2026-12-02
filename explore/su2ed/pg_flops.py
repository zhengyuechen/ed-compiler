#!/usr/bin/env python3
"""Flops and volumes of two point-group product designs, counted on the GEMM list of the fast plan (no data).

    python explore/su2ed/pg_flops.py A1x A1y A2x A2y S Kname      Kname: G (Gamma) or M

Representatives: one base label (all t12) per orbit of the little group, the first in sorted order (as su2ed_sym).
  full    : the momentum-sector product (all GEMMs of the plan).
  fold    : inputs only on representative blocks (stage 1 for them, stage 2 they feed); every output block is written and
            folded onto its representative (output volume ~ the momentum sector, streamed).
  gather  : outputs only on representative blocks; stage 1 for every (input, q, dSa) that feeds one; the inputs it reads
            are lifted from the stored vector (axis permutation + signs).
Flops: stage 1 2 mo mi mc mb per input block and (q, dSa); stage 2 2 mbo mo mc mb per output contribution (as planned:
one GEMM per output t12).  Volumes in units of the momentum-sector dimension D."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S
import su2ed_pg as PGm

a = sys.argv[1:]
A1, A2, St, Kname = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5]
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St)
P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P) if K != P.zero else E0
PG = PGm.PointGroup(H, log=lambda *x: None)
G = PG.little
labs = [lab for lab, _, _ in H.blocks]
size = np.array([int(np.prod(sh)) for _, sh, _ in H.blocks], np.int64)
D = int(size.sum())
base_of = {}
for i, l in enumerate(labs):
    base_of.setdefault(l[:3], []).append(i)
rep_block = np.zeros(len(labs), bool)
seen = set(); norb = 0
for b in sorted(base_of):
    if b in seen:
        continue
    imgs = {PG.image(g, b) for g in G}
    seen.update(imgs); norb += 1
    rep_block[base_of[b]] = True
t_setup = time.time() - t0

tl = list(P.tS); nt = len(tl); nk = P.nk
mtab = np.zeros((nt + 2, nk), np.int64)
for i, t in enumerate(tl):
    for k in range(nk):
        sl = P.kslice[t][k]; mtab[i + 1, k] = sl.stop - sl.start
hasA = np.zeros((nt + 2, nt + 2), bool)
for (t, tp) in P.A if hasattr(P, 'A') else H.part.reduced():
    hasA[tl.index(t) + 1, tl.index(tp) + 1] = True
tval = np.full(nt + 2, -10**6, np.int64); tval[1:nt + 1] = tl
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
d12s = tuple(range(-H.tS, H.tS + 1, 2))
acc = {k: 0.0 for k in ('s1_full', 's2_full', 's1_fold', 's2_fold', 's1_gather', 's2_gather')}
lift_needed = np.zeros(len(labs), bool)            # gather: input blocks read
out_touched = np.zeros(len(labs), bool)            # fold: output blocks written
bl_all = np.arange(len(labs))
for pair in ((0, 2), (0, 1), (1, 2)):
    pa, pb = pair; pc = 3 - pa - pb
    cq = H.coef.get(pair)
    for q in range(nk):
        if cq is None or abs(cq[q]) < 1e-14:
            continue
        for dSa in (-1, 0, 1):
            bl = bl_all
            iai = T[bl, pa]; ia = iai + dSa; kap = Kk[bl, pa]; ka = P.add[kap, q]
            ok = (ia >= 1) & (ia <= nt)
            iac = np.clip(ia, 0, NT - 1)
            mo = mtab[iac, ka] * ok
            keep = ok & hasA[iac, iai] & (mo > 0)
            if not keep.any():
                continue
            bl, iai, ia, kap, ka, mo = bl[keep], iai[keep], ia[keep], kap[keep], ka[keep], mo[keep]
            ic, kc = T[bl, pc], Kk[bl, pc]; ibi, kbp = T[bl, pb], Kk[bl, pb]
            mi = mtab[iai, kap]; mc = mtab[ic, kc]; mb = mtab[ibi, kbp]
            f1 = 2.0 * mo * mi * mc * mb
            feeds_rep = np.zeros(len(bl), bool)
            any_out = np.zeros(len(bl), bool)
            for dSb in (-1, 0, 1):
                ib = ibi + dSb; okb = (ib >= 1) & (ib <= nt); ibc = np.clip(ib, 0, NT - 1)
                kb = P.add[kbp, P.neg[q]]
                mbo = mtab[ibc, kb] * okb
                v0 = okb & hasA[ibc, ibi] & (mbo > 0)
                if not v0.any():
                    continue
                To = T[bl].copy(); To[:, pa] = ia; To[:, pb] = ibc
                Ko = Kk[bl].copy(); Ko[:, pa] = ka; Ko[:, pb] = kb
                t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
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
                    f2 = 2.0 * mbo[ix] * mo[ix] * mc[ix] * mb[ix]
                    acc['s2_full'] += f2.sum()
                    rin = rep_block[bl[ix]]
                    acc['s2_fold'] += f2[rin].sum()
                    out_touched[bo[ix][rin]] = True
                    rout = rep_block[bo[ix]]
                    acc['s2_gather'] += f2[rout].sum()
                    feeds_rep[ix[rout]] = True
                    any_out[ix] = True
            acc['s1_full'] += f1[any_out].sum()
            acc['s1_fold'] += f1[any_out & rep_block[bl]].sum()
            acc['s1_gather'] += f1[feeds_rep].sum()
            lift_needed[bl[feeds_rep]] = True
stored = int(size[rep_block].sum())
out = dict(cluster=[A1, A2], S=St, K=Kname, order=len(G), D=D, orbits=norb, rep_blocks_over_D=stored / D,
           full_Gflop=(acc['s1_full'] + acc['s2_full']) / 1e9,
           fold=dict(flops_over_full=(acc['s1_fold'] + acc['s2_fold']) / (acc['s1_full'] + acc['s2_full']),
                     s1_over_full_s1=acc['s1_fold'] / acc['s1_full'], s2_over_full_s2=acc['s2_fold'] / acc['s2_full'],
                     output_volume_over_D=int(size[out_touched].sum()) / D),
           gather=dict(flops_over_full=(acc['s1_gather'] + acc['s2_gather']) / (acc['s1_full'] + acc['s2_full']),
                       s1_over_full_s1=acc['s1_gather'] / acc['s1_full'], s2_over_full_s2=acc['s2_gather'] / acc['s2_full'],
                       lifted_input_over_D=int(size[lift_needed].sum()) / D),
           s1_share_of_full=acc['s1_full'] / (acc['s1_full'] + acc['s2_full']),
           setup_s=round(t_setup, 1), seconds=round(time.time() - t0, 1))
print(json.dumps(out), flush=True)
