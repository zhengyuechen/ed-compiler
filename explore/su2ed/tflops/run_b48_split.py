import os, sys, json
import su2ed_proto as S, su2ed_adapt as AD, su2ed_pg as PGm, su2ed_symfast as SF, su2ed_distsym as DS

St, Kname, irr = int(sys.argv[1]), sys.argv[2], sys.argv[3]
A1, A2 = (4, 0), (0, 4)
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == "G" else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
H = S.KagomeSU2(A1, A2, K=K, Stot=St, part=P, Apart=AB.reduced())
PG = PGm.PointGroup(H, log=lambda *x: None)
chars = H.cl.irrep_table(P.ks[K], PG.little)[irr]
B = SF.SymBlocks(H, AB, chars, PG, log=lambda *x: None)

if St == 0:
    configs = [(4, [8,2,2], False), (4, [8,4,4], False), (8, [8,1,1], False), (8, [8,2,2], False)]
else:
    configs = [(8, [8,4,4], False), (8, [8,4,4], True), (8, [8,16,16], True)]

for mm, tcap in (("fast", "0"), ("low", "256"), ("low", "64")):
    os.environ["SU2ED_MEM_MODE"] = mm
    os.environ["SU2ED_TCAP_MB"] = tcap
    for cards, spl, fp32 in configs:
        nK, nO, nI = spl
        M = DS.SU2DistSym(A1, A2, K, St, irr, devices=list(range(cards)), chunks=nK, osplit=nO, isplit=nI,
                          part=P, AB=AB, host=H, B=B, dry=True, fp32=fp32, log=lambda *x: None)
        per = M.budget
        max_seq = max((2*b["home_piece"] + b["arena_seq"] + b["descriptors"] + (0 if mm=="low" else b["plan_pointer_bytes_est"])) for b in per) / 1e9
        max_ov  = max((2*b["home_piece"] + b["arena_overlap"] + b["descriptors"] + (0 if mm=="low" else b["plan_pointer_bytes_est"])) for b in per) / 1e9
        max_T = max(b["T"] for b in per) / 1e9
        max_plan = max(b["plan_pointer_bytes_est"] for b in per) / 1e9
        two_home = max(2*b["home_piece"] for b in per) / 1e9
        print(json.dumps(dict(S=St, K=Kname, irrep=irr, cards=cards, chunks=spl, fp32=fp32, mem_mode=mm, tcap_MB=int(tcap),
                              two_home_GB=round(two_home, 2), max_T_GB=round(max_T, 3),
                              plan_GB_gpu=round(0.03 if mm=="low" else max_plan, 2),
                              peak_seq_GB=round(max_seq, 2), peak_ov_GB=round(max_ov, 2))), flush=True)
