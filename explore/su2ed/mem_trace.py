#!/usr/bin/env python3
"""Pool high-water after each operation of one two-vector Lanczos step (one card), in units of the vector piece.

    python explore/su2ed/mem_trace.py A1x A1y A2x A2y S chunks"""
import sys, os, json
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_dist as D

a = sys.argv[1:]
M = D.SU2Dist((int(a[0]), int(a[1])), (int(a[2]), int(a[3])), Stot=int(a[4]), devices=[0], chunks=int(a[5]), log=lambda *x: None)
mp = cp.get_default_memory_pool(); piece = M.home_n[0] * 8
out = []
def rec(tag):
    cp.cuda.Device().synchronize(); out.append((tag, round(mp.used_bytes() / piece, 3), round(mp.total_bytes() / piece, 3)))
rec('setup')
v = M.empty(); rec('v = empty')
M._random_fill(v, 100); rec('random fill')
u = M.empty(); rec('u = empty')
n = M.dot(v, v); rec('dot(v,v)')
M._scale(1 / np.sqrt(n), v); rec('scale v')
M._axpby(0.0, v, -0.5, u); rec('axpby(0, v, -b, u)')
M.matvec(v, u, accumulate=True); rec('matvec accumulate')
al = M.dot(v, u); rec('dot(v,u)')
M._axpby(-al, v, 1.0, u); rec('axpby(-a, v, 1, u)')
b = np.sqrt(M.dot(u, u)); rec('dot(u,u)')
M._axpby(0.0, v, 1.0 / b, u); rec('axpby(0, v, 1/b, u)')
M.matvec(v, u, accumulate=True); rec('matvec again')
x = cp.dot(v[0], u[0]); rec('cp.dot full arrays (old dot)')
from cupy import cublas
print('dot agree', float(x), float(cublas.dot(v[0], u[0])))
print(json.dumps(dict(cupy=cp.__version__, trace=out)))
