#!/usr/bin/env python3
"""Plan set-up time against total spin (CPU engine, plan only, no product), and a cProfile of the largest S.

    python explore/su2ed/prof_plan_cpu.py A1x A1y A2x A2y S1,S2,... [K]"""
import sys, time, cProfile, pstats, io, json
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2 = (int(a[0]), int(a[1])), (int(a[2]), int(a[3]))
Ss = [int(v) for v in a[4].split(',')]
K = int(a[5]) if len(a) > 5 else None
for St in Ss:
    msgs = []
    t = time.time(); E = C.SU2CPU(A1, A2, K=K, Stot=St, log=msgs.append); tot = time.time() - t
    gem = sum(c1['n'] + sum(c['n'] for c in c2) for _, c1, c2 in E.exe)
    print(json.dumps(dict(cluster=[A1, A2], S=St, K=K, dim=int(E.dim), setup_s=round(tot, 1), gemms=int(gem), log=[m[:200] for m in msgs])), flush=True)
    del E
pr = cProfile.Profile(); pr.enable()
E = C.SU2CPU(A1, A2, K=K, Stot=Ss[-1], log=lambda *z: None)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(30); print(s.getvalue()[:8000], flush=True)
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(20); print(s.getvalue()[:6000], flush=True)
