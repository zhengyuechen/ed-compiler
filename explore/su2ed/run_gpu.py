#!/usr/bin/env python3
"""su2ed_gpu checks and timings.
usage: run_gpu.py check | energy <A1x> <A1y> <A2x> <A2y> [S] [nev] [K index; default Gamma] | scan <A1x> <A1y> <A2x> <A2y> [name]
scan: lowest S = 0 and S = 1 level of every momentum (K and -K once), the triplet gap, timings; json line at the end."""
import sys, time
import numpy as np
import cupy as cp
import su2ed_gpu as G
import su2ed_proto as S

if sys.argv[1] == 'check':          # GPU product = prototype product (kagome 12, 18b, 24) on random vectors
    for A1, A2 in (((2, 0), (0, 2)), ((2, -2), (-2, -1)), ((1, 2), (-3, 2))):
        for K, St in ((0, 0), (1, 0), (1, 1)):
            E = G.SU2GPU(A1, A2, K=K, Stot=St)
            rng = np.random.default_rng(3)
            x = rng.standard_normal(E.dim)
            y = cp.asnumpy(E.matvec(cp.asarray(x)))
            yr = E.host.matvec(x)
            print(f'   GPU vs prototype: {np.abs(y - yr).max() / np.abs(yr).max():.1e} relative', flush=True)
elif sys.argv[1] == 'scan':
    import json
    A1 = (int(sys.argv[2]), int(sys.argv[3])); A2 = (int(sys.argv[4]), int(sys.argv[5]))
    name = sys.argv[6] if len(sys.argv) > 6 else ''
    E0 = G.SU2GPU(A1, A2, build=False)
    P = E0.P
    ks = []
    for K in range(P.nk):
        if P.neg[K] not in ks:
            ks.append(K)
    res = {'name': name, 'A1': A1, 'A2': A2, 'N': E0.N, 'levels': []}
    t_all = time.time()
    for St in (0, 1):
        for K in ks:
            E = G.SU2GPU(A1, A2, K=K, Stot=St, part=P)
            x = cp.asarray(np.random.default_rng(1).standard_normal(E.dim))
            y = E.matvec(x); cp.cuda.runtime.deviceSynchronize(); t0 = time.time(); E.matvec(x, y); cp.cuda.runtime.deviceSynchronize()
            tp = time.time() - t0
            ev, it, tl = E.lanczos(nev=1)
            print(f'   S = {St}, K = {np.round(P.ks[K], 4)}: dim {E.dim:,}, product {tp:.4f} s, E = {ev[0]:.12f} ({it} steps, {tl:.1f} s)', flush=True)
            res['levels'].append(dict(S=St, K=list(P.ks[K]), dim=E.dim, E=float(ev[0]), product_s=tp, steps=it, lanczos_s=tl))
            del E
            cp.get_default_memory_pool().free_all_blocks()
    e0 = min(l['E'] for l in res['levels'] if l['S'] == 0); e1 = min(l['E'] for l in res['levels'] if l['S'] == 1)
    res.update(E0=e0, E1=e1, gap=e1 - e0, total_s=time.time() - t_all)
    print(f'kagome {name} ({E0.N}): E0 = {e0:.12f}, lowest triplet {e1:.12f}, gap {e1 - e0:.9f}; total {time.time() - t_all:.0f} s', flush=True)
    print('JSON ' + json.dumps(res), flush=True)
else:
    A1 = (int(sys.argv[2]), int(sys.argv[3])); A2 = (int(sys.argv[4]), int(sys.argv[5]))
    St = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    nev = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    K = int(sys.argv[8]) if len(sys.argv) > 8 else None
    E = G.SU2GPU(A1, A2, K=K, Stot=St)
    x = cp.asarray(np.random.default_rng(1).standard_normal(E.dim))
    y = E.matvec(x); cp.cuda.runtime.deviceSynchronize()
    t0 = time.time()
    for _ in range(3):
        E.matvec(x, y)
    cp.cuda.runtime.deviceSynchronize()
    tp = (time.time() - t0) / 3
    z = cp.asarray(np.random.default_rng(2).standard_normal(E.dim)); h = abs(float(cp.dot(z, E.matvec(x)) - cp.dot(x, E.matvec(z)))) / float(cp.linalg.norm(x) * cp.linalg.norm(z))
    print(f'product {tp:.4f} s; symmetry |<z|Hx> - <x|Hz>| = {h:.1e}; device pool {cp.get_default_memory_pool().total_bytes() / 2**30:.2f} GiB', flush=True)
    ev, it, tl = E.lanczos(nev=nev)
    print(f'lowest levels S = {St} (K = {E.P.ks[E.host.K]}): {np.array2string(ev, precision=12)}  ({it} steps, {tl:.1f} s)', flush=True)
