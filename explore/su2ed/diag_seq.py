#!/usr/bin/env python3
"""Diagnosis: does a CPU engine built after another engine was deleted give a different product?  Sequences of
(transpose_a) settings; each engine is deleted before the next is built; every product is compared with the first.

    python explore/su2ed/diag_seq.py A1x A1y A2x A2y S"""
import sys, json, gc
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
ref = x = None
for i, (ta, mode) in enumerate([(False, 'colours'), (False, 'colours'), (True, 'colours'), (False, 'fused'), (True, 'colours'), (False, 'colours')]):
    C.SU2CPU.transpose_a = ta
    E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None)
    E.fused_steps = mode == 'fused'
    if x is None:
        x = E.random(1)
    y = np.empty(E.dim); E.matvec(x, y); y2 = np.empty(E.dim); E.matvec(x, y2)
    if ref is None:
        ref = y.copy()
    print(json.dumps(dict(i=i, transpose_a=ta, mode=mode, rel_diff=float(np.abs(y - ref).max() / np.abs(ref).max()),
                          repeat_diff=float(np.abs(y - y2).max()), host_part_id=id(E.P), adev0=int(next(iter(E.Adev[0].values())).ctypes.data))), flush=True)
    del E, y, y2
    if i == 3:
        gc.collect()
