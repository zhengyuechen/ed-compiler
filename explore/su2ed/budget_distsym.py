#!/usr/bin/env python3
"""Per-card memory budget of a point-group sector on several GPUs, before running it (su2ed_distsym dry mode, CPU only).

    python explore/su2ed/budget_distsym.py A1x A1y A2x A2y S Kname irrep cards chunks[,chunks] [ops|-]

For every chunk count: per card the bytes of the home piece of one vector, the chunk input (representative blocks),
the chunk output, pack / partial-sum / receive buffers, the stage buffer T, and the number of GEMMs of the plan (with an
estimate of 24 bytes of device pointers per GEMM).  Peak of the fullest card for a two-vector Lanczos run:
2 x home + xl + yl + pack + pbuf + recv + T + descriptor arrays + plan pointers (estimate 24 B per GEMM), from the
same per-card size table that the GPU allocation uses.  The CUDA context and allocator slack are not included."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_distsym as DS

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
P = int(a[7]); chunks = [([int(y) for y in x.split('x')] + [1, 1])[:3] for x in a[8].split(',')]      # K or KxOxI
ops = a[9].split(',') if len(a) > 9 and a[9] != '-' else None
fp32 = ('fp32' in a[10:]) or (os.environ.get('SU2ED_FP32', '0') != '0')
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
K = Pp.zero if Kname == 'G' else next(i for i in range(Pp.nk) if i != Pp.zero and Pp.add[i, i] == Pp.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
print(json.dumps(dict(stage='bases', seconds=round(time.time() - t0, 1))), flush=True)
host_ = B_ = None
for nK, nO, nI in chunks:
    t1 = time.time()
    M = DS.SU2DistSym(A1, A2, K, St, irr, devices=list(range(P)), chunks=nK, ops=ops, part=Pp, AB=AB, dry=True,
                      log=lambda *x: print(*x, flush=True), osplit=nO, isplit=nI, host=host_, B=B_, fp32=fp32)
    host_, B_ = M.host, M.B
    per = M.budget
    es = M.es
    old_peak = [2 * b['home_piece'] + b['xl'] + b['yl'] + b['pack'] + b['pbuf'] + b['recv'] + b['T'] + b['descriptors'] + b['plan_pointer_bytes_est']
                for b in per]
    peak = [2 * b['home_piece'] + b['arena_seq'] + b['descriptors'] + b['plan_pointer_bytes_est'] for b in per]
    peak_ov = [2 * b['home_piece'] + b['arena_overlap'] + b['descriptors'] + b['plan_pointer_bytes_est'] for b in per]
    old_buffers = es * sum(M.mx_old.values())                 # earlier allocation: every card got the largest of each buffer
    g = int(np.argmax(peak))
    print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, group=len(M.little), cards=P, chunks=[nK, nO, nI], fp32=fp32, stored=int(M.n),
                          dim=int(M.dim), stored_GB_per_vector=round(M.n * es / 1e9, 2),
                          fullest_card=g, peak_GB_two_vector=round(peak[g] / 1e9, 2),
                          peak_GB_overlap=round(max(peak_ov) / 1e9, 2),
                          old_separate_peak_GB=round(max(old_peak) / 1e9, 2),
                          peaks_GB=[round(x / 1e9, 2) for x in peak],
                          old_allocation_peak_GB=round(max(2 * b['home_piece'] + old_buffers + b['T'] + b['descriptors'] + b['plan_pointer_bytes_est']
                                                           for b in per) / 1e9, 2),
                          fullest=dict({k: (round(v / 1e9, 3) if isinstance(v, int) and k not in ('gemms',) else v) for k, v in per[g].items()}),
                          seconds=round(time.time() - t1, 1))), flush=True)
