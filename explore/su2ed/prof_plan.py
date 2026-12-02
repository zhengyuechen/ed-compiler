#!/usr/bin/env python3
"""Where does the set-up of the distributed su2ed product go?  kagome 36d, S = 0.
1) one card under cProfile (cumulative top 35); 2) four cards built one after the other (threads=False): plan time per
card without thread contention; 3) four cards with threads, as in production."""
import sys, time, cProfile, pstats, io
import su2ed_dist as D

A1, A2 = (2, 2), (-2, 4)
pr = cProfile.Profile(); pr.enable()
m = D.SU2Dist(A1, A2, Stot=0, devices=[0], threads=False, log=print)
pr.disable(); s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(35); print(s.getvalue()[:9000], flush=True)
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(25); print(s.getvalue()[:7000], flush=True)
del m
for th in (False, True):
    t = time.time(); m = D.SU2Dist(A1, A2, Stot=0, devices=[0, 1, 2, 3], threads=th, log=print)
    print('threads', th, 'per card', [round(x, 1) for x in m.plan_seconds], 'wall', round(time.time() - t, 1), flush=True)
    del m
