#!/usr/bin/env python3
"""GEMM flops of the su2ed product under four plans, from block dimensions (no data, no plan objects).

    python explore/su2ed/count_reorder.py A1x A1y A2x A2y S Kname irrep|- [ops|-]

  P0  the current plan: stage 1 on part a (T = A_a X), stage 2 on part b once per (dSb, output t12);
  P1  P0 with one stage-2 product per (dSb) (the repeated B T for several output t12 counted once);
  P2  P1 without q = 0: for kagome the three pairs' q = 0 terms add up to (J/Nc)(S^2 - S_A^2 - S_B^2 - S_C^2), diagonal in
      the coupled blocks (the plan multiplies by multiples of identity and by zero blocks there);
  P3  P2 with, for every (pair, input block, q), the cheaper order: part a first (T has a_out x c x b_in) or part b first
      (T' has a_in x c x b_out); same pair layout, so the same card ownership.
Inputs: all blocks (irrep '-') or the representative blocks of a point-group sector.  Validity of an output: block
existence, triangle rules and a nonzero recoupling coefficient, as in the fast plan (so P0 equals the plan's flops)."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_symfast as SF

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
ops = a[7].split(',') if len(a) > 7 and a[7] != '-' else None
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
if irr == '-':
    H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P); owned = None
else:
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
    PG = PGm.PointGroup(H, log=lambda *x: None)
    if ops is not None:
        PG.little = ops
    Bk = SF.SymBlocks(H, AB, H.cl.irrep_table(P.ks[K], PG.little)[irr], PG, log=lambda *x: None)
    owned = np.array(sorted(Bk.rep_blocks), np.int64)
labs = [lab for lab, _, _ in H.blocks]
tl = list(P.tS); nt = len(tl); nk = P.nk; NT = nt + 2
mtab = np.zeros((NT, nk), np.int64)
for i, t in enumerate(tl):
    for k in range(nk):
        sl = P.kslice[t][k]; mtab[i + 1, k] = sl.stop - sl.start
hasA = np.zeros((NT, NT), bool)
for (t, tp) in P.A:
    hasA[tl.index(t) + 1, tl.index(tp) + 1] = True
tval = np.full(NT, -10**6, np.int64); tval[1:nt + 1] = tl
T = np.array([[tl.index(l[j][0]) + 1 for j in range(3)] for l in labs], np.int64)
Kk = np.array([[l[j][1] for j in range(3)] for l in labs], np.int64)
T12 = np.array([l[3] for l in labs], np.int64)
W12 = 4 * P.n + 8
enc = lambda i0, k0, i1, k1, i2, k2, t12: ((((((i0 * nk + k0) * NT + i1) * nk + k1) * NT + i2) * nk + k2) * W12 + (t12 + 4))
keys = enc(T[:, 0], Kk[:, 0], T[:, 1], Kk[:, 1], T[:, 2], Kk[:, 2], T12)
order = np.argsort(keys); skeys = keys[order]
def exists(kq):
    pos = np.clip(np.searchsorted(skeys, kq), 0, len(skeys) - 1)
    return skeys[pos] == kq
d12s = tuple(range(-H.tS, H.tS + 1, 2))
bl_all = np.arange(len(labs)) if owned is None else owned
c0 = {pair: H.coef[pair][P.zero] for pair in H.coef}
acc = dict(P0=0.0, P1=0.0, P2=0.0, P3=0.0, q0_P1=0.0, swapped_groups=0, groups=0)
wcache = {}
for pair in ((0, 2), (0, 1), (1, 2)):
    pa, pb = pair; pc = 3 - pa - pb
    cq = H.coef.get(pair)
    for q in range(nk):
        if cq is None or abs(cq[q]) < 1e-14:
            continue
        bl = bl_all
        iai, kap = T[bl, pa], Kk[bl, pa]; ibi, kbp = T[bl, pb], Kk[bl, pb]
        ic, kc = T[bl, pc], Kk[bl, pc]
        ka, kb = P.add[kap, q], P.add[kbp, P.neg[q]]
        mai, mbi, mc = mtab[iai, kap], mtab[ibi, kbp], mtab[ic, kc]
        n = len(bl)
        # per (dSa, dSb): number of valid output t12 (0 = no output)
        nout = np.zeros((3, 3, n), np.int64)
        mao = np.zeros((3, n), np.int64); mbo = np.zeros((3, n), np.int64)
        for ia_, dSa in enumerate((-1, 0, 1)):
            ia = iai + dSa; oka = (ia >= 1) & (ia <= nt); iac = np.clip(ia, 0, NT - 1)
            mao[ia_] = np.where(oka & hasA[iac, iai], mtab[iac, ka], 0)
            for ib_, dSb in enumerate((-1, 0, 1)):
                ib = ibi + dSb; okb = (ib >= 1) & (ib <= nt); ibc = np.clip(ib, 0, NT - 1)
                mbo[ib_] = np.where(okb & hasA[ibc, ibi], mtab[ibc, kb], 0)
                v0 = (mao[ia_] > 0) & (mbo[ib_] > 0)
                To = T[bl].copy(); To[:, pa] = iac; To[:, pb] = ibc
                Ko = Kk[bl].copy(); Ko[:, pa] = ka; Ko[:, pb] = kb
                t0o, t1o, t2o = tval[To[:, 0]], tval[To[:, 1]], tval[To[:, 2]]
                cnt = np.zeros(n, np.int64)
                t0i, t1i, t2i = tval[T[bl, 0]], tval[T[bl, 1]], tval[T[bl, 2]]
                for d12 in d12s:
                    t12o = t2o + d12
                    v = v0 & (t12o >= np.abs(t0o - t1o)) & (t12o <= t0o + t1o) & (np.abs(t12o - t2o) <= H.tS) & (t12o + t2o >= H.tS)
                    v &= exists(enc(To[:, 0], Ko[:, 0], To[:, 1], Ko[:, 1], To[:, 2], Ko[:, 2], t12o))
                    ix = np.flatnonzero(v)
                    if len(ix):                     # recoupling coefficient zero: no GEMM (as the fast plan)
                        sk = np.stack([t0o[ix], t1o[ix], t2o[ix], t12o[ix], t0i[ix], t1i[ix], t2i[ix], T12[bl[ix]]], 1)
                        us, inv = np.unique(sk, axis=0, return_inverse=True)
                        wu = np.array([wcache.setdefault((pair,) + tuple(int(x) for x in r),
                                                         S.wcoup(pair, tuple(int(x) for x in r[:4]), tuple(int(x) for x in r[4:]), H.tS))
                                       if (pair,) + tuple(int(x) for x in r) not in wcache else wcache[(pair,) + tuple(int(x) for x in r)]
                                       for r in us])
                        v[ix[np.abs(wu[inv.ravel()]) < 1e-14]] = False
                    cnt += v
                nout[ia_, ib_] = cnt
        # order a first: stage 1 per dSa with any output; stage 2 per (dSa, dSb) output
        s1a = sum(np.where(nout[i].sum(0) > 0, 2.0 * mao[i] * mai * mc * mbi, 0.0) for i in range(3))
        s2a_rep = sum(2.0 * mbo[j] * mbi * mao[i] * mc * nout[i, j] for i in range(3) for j in range(3))
        s2a = sum(np.where(nout[i, j] > 0, 2.0 * mbo[j] * mbi * mao[i] * mc, 0.0) for i in range(3) for j in range(3))
        # order b first: stage 1 per dSb with any output; stage 2 on part a per (dSa, dSb)
        s1b = sum(np.where(nout[:, j].sum(0) > 0, 2.0 * mbo[j] * mbi * mc * mai, 0.0) for j in range(3))
        s2b = sum(np.where(nout[i, j] > 0, 2.0 * mao[i] * mai * mbo[j] * mc, 0.0) for i in range(3) for j in range(3))
        pa_cost, pb_cost = s1a + s2a, s1b + s2b
        acc['P0'] += float((s1a + s2a_rep).sum()); acc['P1'] += float(pa_cost.sum())
        if q == P.zero:
            acc['q0_P1'] += float(pa_cost.sum())
            continue
        acc['P2'] += float(pa_cost.sum()); acc['P3'] += float(np.minimum(pa_cost, pb_cost).sum())
        has = (pa_cost > 0)
        acc['groups'] += int(has.sum()); acc['swapped_groups'] += int((pb_cost < pa_cost).sum())
c0v = [complex(v) for v in c0.values()]
out = dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, dim=int(H.dim), inputs=int(len(bl_all)), q0_coefficients=[round(v.real, 12) for v in c0v],
           Pflop={k: round(acc[k] / 1e15, 6) for k in ('P0', 'P1', 'P2', 'P3')},
           saved_vs_P0={k: round(1 - acc[k] / acc['P0'], 4) for k in ('P1', 'P2', 'P3')},
           q0_share_of_P1=round(acc['q0_P1'] / acc['P1'], 4), swapped_groups=acc['swapped_groups'], groups=acc['groups'],
           seconds=round(time.time() - t0, 1))
print(json.dumps(out), flush=True)
