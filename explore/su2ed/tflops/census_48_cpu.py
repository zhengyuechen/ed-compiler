#!/usr/bin/env python3
"""Cluster CPU census of 48-site point-group plans (48 G S=0 X0 8x1x1 and 48 M S=1 X2 8x4x4)
using budget_distsym's SU2DistSym(..., dry=True) plan, including Window-1 K-merge counts."""
import sys, os, json, time
from collections import defaultdict
import numpy as np

import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_cpu as C
import su2ed_distsym as DS


def census_48(A1, A2, St, Kname, irr, P_cards, nK, nO, nI):
    t0 = time.time()
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    M = DS.SU2DistSym(A1, A2, K, St, irr, devices=list(range(P_cards)), chunks=nK, osplit=nO, isplit=nI, part=P, AB=AB, dry=True, log=lambda *x: None)
    H = M.host; B = M.B
    eng = C.SU2CPU(A1, A2, K=K, Stot=St, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=M.pairb)
    eng.xl = eng.yl = np.zeros(1, np.float64)
    eng.q0_diag, eng.orient = M.q0, M.orient
    meta = eng._plan_meta()
    out_tabs = [M._out_ok_tab(c) for c in range(3)]
    on12 = B.on12

    # Card 0 exact plan + Window-1 K-merge (when batching steps into Tmax)
    s1_flops = s1_bytes = s1_gemms = 0
    s2_flops = s2_bytes = s2_gemms = 0
    km_flops = km_bytes = km_tasks = 0
    s1_bands = defaultdict(float)
    s2_bands = defaultdict(float)

    for c in DS.DI.ORDER:
        bl_list = [B.oblkb[o, :on12[o]] for kk in range(nK) for kI in range(nI) for o in M.lin[c, kk, kI]['in_orbs'][0]]
        bl_all = np.sort(np.concatenate(bl_list)) if bl_list else np.zeros(0, np.int64)
        if not len(bl_all):
            continue
        calls_c, _ = eng._plan_fast_partitioned(
            DS.DI.SPECTATOR_PAIR[c], bl_all, M.chunk_of[c], M.agI[c], out_tabs[c],
            M.in_off[c], M.out_off[c], nK, nO, nI, meta=meta)
        for bid, cl_ in calls_c.items():
            # Batch within Tmax of card 0
            Tmax_c = M.budget[0]['T'] // 8
            i = 0
            while i < len(cl_):
                pair, s1g, s2all = cl_[i]
                def step_tn(sg1):
                    return max((int(np.asarray(g['C'], np.int64).max()) + int(g['m']) * int(g['n'])) for g in sg1) if sg1 else 0
                t_cur = step_tn(s1g)
                j = i + 1
                while j < len(cl_):
                    tn2 = step_tn(cl_[j][1])
                    if t_cur + tn2 > Tmax_c:
                        break
                    t_cur += tn2
                    j += 1
                step_C, step_m, step_n, step_k = [], [], [], []
                for idx_s in range(i, j):
                    _, sg1, sa2 = cl_[idx_s]
                    for g in sg1:
                        cnt = len(g['A'])
                        fl = 2 * g['m'] * g['n'] * g['k'] * cnt
                        s1_gemms += cnt; s1_flops += fl
                        s1_bytes += 8 * (g['m'] * g['k'] + g['k'] * g['n'] + g['m'] * g['n']) * cnt
                        s_min = min(g['m'], g['n'], g['k'])
                        bd = '<=16' if s_min <= 16 else '<=64' if s_min <= 64 else '>64'
                        s1_bands[bd] += fl / 1e9
                    for col in sa2:
                        if col.get('packed'):
                            Km = col['keys']; szs = col['sizes']
                            m_v = Km[:, 0].astype(np.int64); n_v = Km[:, 1].astype(np.int64); k_v = Km[:, 2].astype(np.int64)
                            s2_gemms += int(szs.sum())
                            fl_v = 2 * m_v * n_v * k_v * szs
                            s2_flops += int(fl_v.sum())
                            s2_bytes += int((8 * (m_v * k_v + k_v * n_v + 2 * m_v * n_v) * szs).sum())
                            for mv, nv, kv, flv in zip(m_v, n_v, k_v, fl_v):
                                sm = min(int(mv), int(nv), int(kv))
                                bd = '<=16' if sm <= 16 else '<=64' if sm <= 64 else '>64'
                                s2_bands[bd] += float(flv) / 1e9
                            step_C.append(col['C'])
                            step_m.append(np.repeat(m_v, szs))
                            step_n.append(np.repeat(n_v, szs))
                            step_k.append(np.repeat(k_v, szs))
                if step_C:
                    CC = np.concatenate(step_C); MM = np.concatenate(step_m); NN = np.concatenate(step_n); KK = np.concatenate(step_k)
                    o = np.argsort(CC)
                    Cs, Ms, Ns, KKs = CC[o], MM[o], NN[o], KK[o]
                    st = np.flatnonzero(np.r_[True, Cs[1:] != Cs[:-1]])
                    km_tasks += len(st)
                    ktot = np.add.reduceat(KKs, st)
                    m_u = Ms[st]; n_u = Ns[st]
                    km_flops += int((2 * m_u * n_u * ktot).sum())
                    km_bytes += int((8 * (m_u * ktot + ktot * n_u + 2 * m_u * n_u)).sum())
                i = j

    t1 = max(s1_flops / 67e12, s1_bytes / 3.35e12)
    t2 = max(s2_flops / 67e12, s2_bytes / 3.35e12)
    t2_km = max(km_flops / 67e12, km_bytes / 3.35e12)
    res = dict(
        cluster=[A1, A2], S=St, K=Kname, irrep=irr, cards=P_cards, chunks=[nK, nO, nI],
        stored=int(M.n), dim=int(M.dim),
        card0_budget_GB=round(max(2 * b['home_piece'] + b['arena_seq'] + b['descriptors'] + b['plan_pointer_bytes_est'] for b in M.budget) / 1e9, 2),
        s1_tflop=round(s1_flops / 1e12, 3), s1_gb=round(s1_bytes / 1e9, 1), s1_roof=round(s1_flops / t1 / 1e12, 2),
        s2_tflop=round(s2_flops / 1e12, 3), s2_gb=round(s2_bytes / 1e9, 1), s2_roof=round(s2_flops / t2 / 1e12, 2),
        s12_roof=round((s1_flops + s2_flops) / (t1 + t2) / 1e12, 2),
        km_tasks=km_tasks, km_gb=round(km_bytes / 1e9, 1), km_s2_roof=round(km_flops / t2_km / 1e12, 2),
        km_s12_roof=round((s1_flops + km_flops) / (t1 + t2_km) / 1e12, 2),
        s1_bands_gflop={k: round(v, 1) for k, v in s1_bands.items()},
        s2_bands_gflop={k: round(v, 1) for k, v in s2_bands.items()},
        seconds=round(time.time() - t0, 1),
    )
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    census_48((2, 4), (-2, 4), 0, 'G', 'X0', 8, 1, 1, 1)
    census_48((2, 4), (-2, 4), 1, 'M', 'X2', 8, 4, 4, 4)
