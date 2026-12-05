#!/usr/bin/env python3
"""Vectorized CPU recount of Window-1 K-merge (Level A within dSa step vs Level B across dSa of same q)
and ct-factoring on the actual point-group plan (42b G S=0 X0 and 42b G S=1 X0)."""
import sys, os, json, time
from collections import defaultdict
import numpy as np

import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_cpu as C
import su2ed_distsym as DS


def recount_sector(A1, A2, St, Kname, irr, nK=1, nO=1, nI=1):
    t0 = time.time()
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    M = DS.SU2DistSym(A1, A2, K, St, irr, devices=[0], chunks=nK, osplit=nO, isplit=nI, part=P, AB=AB, dry=True, log=lambda *x: None)
    H = M.host; B = M.B
    eng = C.SU2CPU(A1, A2, K=K, Stot=St, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=M.pairb)
    eng.xl = eng.yl = np.zeros(1, np.float64)
    eng.q0_diag, eng.orient = M.q0, M.orient
    meta = eng._plan_meta()
    out_tabs = [M._out_ok_tab(c) for c in range(3)]
    on12 = B.on12

    s1_flops = s1_bytes = s1_gemms = s1_groups = 0
    s2_flops = s2_bytes = s2_gemms = s2_groups = 0
    s2_groups_af = 0
    kmA_tasks = kmA_bytes = kmA_flops = 0
    kmA_r = defaultdict(int)

    # Also collect per-(c, k, kO, kI) step stats
    n_steps = 0
    for c in DS.DI.ORDER:
        bl_list = [B.oblkb[o, :on12[o]] for kk in range(nK) for kI in range(nI) for o in M.lin[c, kk, kI]['in_orbs'][0]]
        bl_all = np.sort(np.concatenate(bl_list)) if bl_list else np.zeros(0, np.int64)
        if not len(bl_all):
            continue
        calls_c, _ = eng._plan_fast_partitioned(
            DS.DI.SPECTATOR_PAIR[c], bl_all, M.chunk_of[c], M.agI[c], out_tabs[c],
            M.in_off[c], M.out_off[c], nK, nO, nI, meta=meta)
        for bid, cl_ in calls_c.items():
            for pair, s1g, s2all in cl_:
                n_steps += 1
                for g in s1g:
                    cnt = len(g['A'])
                    s1_gemms += cnt; s1_groups += 1
                    s1_flops += 2 * g['m'] * g['n'] * g['k'] * cnt
                    s1_bytes += 8 * (g['m'] * g['k'] + g['k'] * g['n'] + g['m'] * g['n']) * cnt
                # Level A: within this (pair, q, dSa) step, group stage-2 GEMMs by C
                step_C, step_m, step_n, step_k = [], [], [], []
                for col in s2all:
                    if col.get('packed'):
                        Kmat = col['keys']
                        szs = col['sizes']
                        s2_groups += len(szs)
                        s2_groups_af += len(np.unique(Kmat[:, :3], axis=0))
                        m_v = Kmat[:, 0].astype(np.int64)
                        n_v = Kmat[:, 1].astype(np.int64)
                        k_v = Kmat[:, 2].astype(np.int64)
                        s2_gemms += int(szs.sum())
                        s2_flops += int((2 * m_v * n_v * k_v * szs).sum())
                        s2_bytes += int((8 * (m_v * k_v + k_v * n_v + 2 * m_v * n_v) * szs).sum())
                        step_C.append(col['C'])
                        step_m.append(np.repeat(m_v, szs))
                        step_n.append(np.repeat(n_v, szs))
                        step_k.append(np.repeat(k_v, szs))
                if step_C:
                    CC = np.concatenate(step_C)
                    MM = np.concatenate(step_m)
                    NN = np.concatenate(step_n)
                    KK = np.concatenate(step_k)
                    o = np.argsort(CC)
                    Cs, Ms, Ns, KKs = CC[o], MM[o], NN[o], KK[o]
                    is_new = np.r_[True, Cs[1:] != Cs[:-1]]
                    st = np.flatnonzero(is_new)
                    en = np.r_[st[1:], len(Cs)]
                    rs = en - st
                    u_r, c_r = np.unique(rs, return_counts=True)
                    for rv, cv in zip(u_r, c_r):
                        kmA_r[int(rv)] += int(cv)
                    kmA_tasks += len(st)
                    ktot = np.add.reduceat(KKs, st)
                    m_u = Ms[st]; n_u = Ns[st]
                    kmA_flops += int((2 * m_u * n_u * ktot).sum())
                    kmA_bytes += int((8 * (m_u * ktot + ktot * n_u + 2 * m_u * n_u)).sum())

    t1 = max(s1_flops / 67e12, s1_bytes / 3.35e12)
    t2 = max(s2_flops / 67e12, s2_bytes / 3.35e12)
    t2_kmA = max(kmA_flops / 67e12, kmA_bytes / 3.35e12)
    res = dict(
        cluster=[A1, A2], S=St, K=Kname, irrep=irr, chunks=[nK, nO, nI],
        steps=n_steps,
        s1_gflop=round(s1_flops / 1e9, 2), s1_gb=round(s1_bytes / 1e9, 2), s1_roof=round(s1_flops / t1 / 1e12, 2),
        s2_gflop=round(s2_flops / 1e9, 2), s2_gb=round(s2_bytes / 1e9, 2), s2_roof=round(s2_flops / t2 / 1e12, 2),
        s12_roof=round((s1_flops + s2_flops) / (t1 + t2) / 1e12, 2),
        s2_groups=s2_groups, s2_groups_alpha_free=s2_groups_af,
        kmA_tasks=kmA_tasks, kmA_gb=round(kmA_bytes / 1e9, 2),
        kmA_s2_roof=round(kmA_flops / t2_kmA / 1e12, 2),
        kmA_s12_roof=round((s1_flops + kmA_flops) / (t1 + t2_kmA) / 1e12, 2),
        kmA_r_top10=sorted(kmA_r.items(), key=lambda x: -x[1])[:10],
        kmA_r_max=max(kmA_r) if kmA_r else 0,
        seconds=round(time.time() - t0, 1),
    )
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    recount_sector((2, 3), (-4, 1), 0, 'G', 'X0', 1, 1, 1)
    recount_sector((2, 3), (-4, 1), 1, 'G', 'X0', 4, 2, 2)
