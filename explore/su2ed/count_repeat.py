#!/usr/bin/env python3
"""Repeated stage-2 products in the su2ed plan (CPU back end, plan only, no data).

    python explore/su2ed/count_repeat.py A1x A1y A2x A2y S Kname irrep|- [ops|-]

Stage 2 adds alpha B T into an output block for every output intermediate spin t12: for S >= 1 the same product B T
(same reduced-matrix block B, same stage-1 block T) is formed once per t12 that the recoupling allows.  Counted on the
plan's GEMM list: groups of stage-2 GEMMs with equal (A, B) pointers; "repeated" = flops of all but one GEMM of each
group (what computing B T once and adding it with each alpha would save in GEMM flops, before the extra memory passes
that such a change costs).  irrep '-' = momentum sector (all inputs); otherwise the point-group sector with
representative inputs (su2ed_symfast)."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_symfast as SF, su2ed_cpu as C

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
ops = a[7].split(',') if len(a) > 7 and a[7] != '-' else None
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
if irr == '-':
    host = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P); owned = None; group = 1
else:
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    host = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
    PG = PGm.PointGroup(host, log=lambda *x: None)
    if ops is not None:
        PG.little = ops
    chars = host.cl.irrep_table(P.ks[K], PG.little)[irr]
    Bk = SF.SymBlocks(host, AB, chars, PG, log=lambda *x: None)
    owned = set(Bk.rep_blocks); group = len(PG.little)
eng = C.SU2CPU(A1, A2, K=K, Stot=St, host=host, build=False, alloc=False, log=lambda *x: None, pair_basis=())
eng.xl = eng.yl = np.zeros(1); eng.owned = owned
eng._plan_fast(finalize=False)
f1 = f2 = rep = 0.0; n2 = 0; ngr = 0; mult = {}
for pair, s1g, s2all in eng.calls:
    for g in s1g:
        f1 += 2.0 * g['m'] * g['n'] * g['k'] * len(g['A'])
    A_, B_, F_ = [], [], []
    for col in s2all:
        if col.get('packed'):
            kk = col['keys']; sz = col['sizes']
            fl = np.repeat(2.0 * kk[:, 0] * kk[:, 1] * kk[:, 2], sz)
            A_.append(np.asarray(col['A'], np.int64)); B_.append(np.asarray(col['B'], np.int64)); F_.append(fl)
        else:
            for key, (Am, Bm, Cm) in col.items():
                A_.append(np.asarray(Am, np.int64)); B_.append(np.asarray(Bm, np.int64))
                F_.append(np.full(len(Am), 2.0 * key[0] * key[1] * key[2]))
    if not A_:
        continue
    Aa, Ba, Fa = np.concatenate(A_), np.concatenate(B_), np.concatenate(F_)
    f2 += Fa.sum(); n2 += len(Aa)
    key = np.stack([Aa, Ba], 1)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    ngr += len(u)
    first = np.zeros(len(u), bool); keep = np.zeros(len(Aa), bool)
    order = np.argsort(inv, kind='stable'); starts = np.r_[0, np.cumsum(cnt)[:-1]]
    keep[order[starts]] = True                                     # one GEMM of each (A, B) group is needed
    rep += Fa[~keep].sum()
    for c_, m_ in zip(*np.unique(cnt, return_counts=True)):
        mult[int(c_)] = mult.get(int(c_), 0) + int(m_)
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, group=group, dim=int(host.dim),
                      stage1_Gflop=round(f1 / 1e9, 3), stage2_Gflop=round(f2 / 1e9, 3), stage2_gemms=n2, distinct_products=ngr,
                      repeated_Gflop=round(rep / 1e9, 3), repeated_share_of_stage2=round(rep / f2, 4) if f2 else 0,
                      repeated_share_of_all=round(rep / (f1 + f2), 4) if f1 + f2 else 0, group_size_histogram=dict(sorted(mult.items())),
                      seconds=round(time.time() - t0, 1))), flush=True)
