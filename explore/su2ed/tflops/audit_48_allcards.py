#!/usr/bin/env python3
import sys, os, json, time
from collections import defaultdict
import numpy as np

import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_cpu as C
import su2ed_distsym as DS


def audit_cluster(label, A1, A2, St, Kname, irr, P_cards, nK, nO, nI, host=None, B=None):
    t0 = time.time()
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == "G" else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    M = DS.SU2DistSym(A1, A2, K, St, irr, devices=list(range(P_cards)), chunks=nK, osplit=nO, isplit=nI,
                      part=P, AB=AB, dry=True, host=host, B=B, log=lambda *x: None)
    H = M.host; BB = M.B
    eng = C.SU2CPU(A1, A2, K=K, Stot=St, host=H, build=False, alloc=False, log=lambda *a: None, pair_basis=M.pairb)
    eng.xl = eng.yl = np.zeros(1, np.float64)
    eng.q0_diag, eng.orient = M.q0, M.orient
    meta = eng._plan_meta()
    out_tabs = [M._out_ok_tab(c) for c in range(3)]
    on12 = BB.on12

    s1_fl = np.zeros(P_cards, np.int64)
    s2_fl = np.zeros(P_cards, np.int64)
    s1_gb_c0 = 0.0; km_gb_c0 = 0.0
    s1_bands = defaultdict(float); s2_bands = defaultdict(float)

    for c in DS.DI.ORDER:
        for g in range(P_cards):
            bl_g_list = [BB.oblkb[o, :on12[o]] for kk in range(nK) for kI in range(nI) for o in M.lin[c, kk, kI]["in_orbs"][g]]
            bl_g = np.sort(np.concatenate(bl_g_list)) if bl_g_list else np.zeros(0, np.int64)
            if not len(bl_g):
                continue
            calls_g, _ = eng._plan_fast_partitioned(
                DS.DI.SPECTATOR_PAIR[c], bl_g, M.chunk_of[c], M.agI[c], out_tabs[c],
                M.in_off[c], M.out_off[c], nK, nO, nI, meta=meta)
            Tmax_c = M.budget[g]["T"] // 8
            for bid, cl_ in calls_g.items():
                i = 0
                while i < len(cl_):
                    def step_tn(sg1):
                        return max((int(np.asarray(g_["C"], np.int64).max()) + int(g_["m"]) * int(g_["n"])) for g_ in sg1) if sg1 else 0
                    t_cur = step_tn(cl_[i][1])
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
                        for g_ in sg1:
                            cnt = len(g_["A"])
                            fl = 2 * g_["m"] * g_["n"] * g_["k"] * cnt
                            s1_fl[g] += fl
                            if g == 0:
                                s1_gb_c0 += 8.0 * (g_["m"] * g_["k"] + g_["k"] * g_["n"] + g_["m"] * g_["n"]) * cnt / 1e9
                                sm = min(g_["m"], g_["n"], g_["k"])
                                s1_bands["<=16" if sm <= 16 else "<=64" if sm <= 64 else ">64"] += fl / 1e9
                        for col in sa2:
                            if col.get("packed"):
                                Km = col["keys"]; szs = col["sizes"]
                                mv = Km[:, 0].astype(np.int64); nv = Km[:, 1].astype(np.int64); kv = Km[:, 2].astype(np.int64)
                                fl_v = 2 * mv * nv * kv * szs
                                s2_fl[g] += int(fl_v.sum())
                                if g == 0:
                                    for m1, n1, k1, fl1 in zip(mv, nv, kv, fl_v):
                                        sm = min(int(m1), int(n1), int(k1))
                                        s2_bands["<=16" if sm <= 16 else "<=64" if sm <= 64 else ">64"] += float(fl1) / 1e9
                                    step_C.append(col["C"])
                                    step_m.append(np.repeat(mv, szs))
                                    step_n.append(np.repeat(nv, szs))
                                    step_k.append(np.repeat(kv, szs))
                    if g == 0 and step_C:
                        CC = np.concatenate(step_C); MM = np.concatenate(step_m); NN = np.concatenate(step_n); KK = np.concatenate(step_k)
                        o = np.argsort(CC)
                        Cs, Ms, Ns, KKs = CC[o], MM[o], NN[o], KK[o]
                        st = np.flatnonzero(np.r_[True, Cs[1:] != Cs[:-1]])
                        ktot = np.add.reduceat(KKs, st)
                        m_u = Ms[st]; n_u = Ns[st]
                        km_gb_c0 += float((8 * (m_u * ktot + ktot * n_u + 2 * m_u * n_u)).sum()) / 1e9
                    i = j

    cpn = P_cards // 2
    in_cross_gb = np.zeros(P_cards, np.float64)
    out_cross_gb = np.zeros(P_cards, np.float64)
    for L in M.lin.values():
        for (src, dst), (_, ln) in L["pack_seg"].items():
            if src // cpn != dst // cpn:
                in_cross_gb[src] += ln * 8.0 / 1e9
    for L in M.lout.values():
        for (src, dst), (_, ln) in L["pf_seg"].items():
            if src // cpn != dst // cpn:
                out_cross_gb[src] += ln * 8.0 / 1e9

    per = M.budget
    peak_seq = [round((2 * b["home_piece"] + b["arena_seq"] + b["descriptors"] + b["plan_pointer_bytes_est"]) / 1e9, 2) for b in per]
    peak_ov = [round((2 * b["home_piece"] + b["arena_overlap"] + b["descriptors"] + b["plan_pointer_bytes_est"]) / 1e9, 2) for b in per]
    tot_tf = (s1_fl + s2_fl) / 1e12
    res = dict(
        label=label, cluster=[list(A1), list(A2)], S=St, K=Kname, irrep=irr, group=len(M.little),
        cards=P_cards, chunks=[nK, nO, nI],
        dim=int(M.dim), stored=int(M.n), stored_GB_per_vec=round(M.n * 8 / 1e9, 2),
        home_n=[int(x) for x in M.home_n],
        two_vec_home_GB=[round(2 * b["home_piece"] / 1e9, 2) for b in per],
        peak_seq_GB=peak_seq, peak_ov_GB=peak_ov,
        s1_tflop_per_card=[round(x / 1e12, 3) for x in s1_fl],
        s2_tflop_per_card=[round(x / 1e12, 3) for x in s2_fl],
        tot_tflop_per_card=[round(float(x), 3) for x in tot_tf],
        total_pflop=round(float(tot_tf.sum()) / 1e3, 4),
        load_max_over_mean=round(float(tot_tf.max() / tot_tf.mean()), 3),
        card0_km_s12_roof=round(float(tot_tf[0]) / max(s1_fl[0]/67e12 + s2_fl[0]/67e12, s1_gb_c0/3350.0 + km_gb_c0/3350.0), 2),
        cross_node_send_GB_per_card=[round(float(in_cross_gb[g] + out_cross_gb[g]), 3) for g in range(P_cards)],
        total_cross_node_GB=round(float((in_cross_gb + out_cross_gb).sum()), 3),
        gflop_per_cross_GB=round(float(tot_tf.sum() * 1e3 / max(1e-9, (in_cross_gb + out_cross_gb).sum())), 1),
        s1_bands_c0={k: round(v, 1) for k, v in s1_bands.items()},
        s2_bands_c0={k: round(v, 1) for k, v in s2_bands.items()},
        seconds=round(time.time() - t0, 1),
    )
    print(json.dumps(res), flush=True)
    return H, BB


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "s0":
        H0, B0 = audit_cluster("48_G_S0_8x1x1", (4, 0), (0, 4), 0, "G", "X0", 8, 8, 1, 1)
        audit_cluster("48_G_S0_8x2x2", (4, 0), (0, 4), 0, "G", "X0", 8, 8, 2, 2, host=H0, B=B0)
    elif mode == "s1":
        audit_cluster("48_M_S1_8x4x4", (4, 0), (0, 4), 1, "M", "X2", 8, 8, 4, 4)
