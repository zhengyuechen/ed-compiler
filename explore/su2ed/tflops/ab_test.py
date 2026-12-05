#!/usr/bin/env python3
"""Same-node H100 A/B benchmark + accuracy check for su2ed-tflops."""
import sys, os, time, json
import numpy as np
import cupy as cp

import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_gpu as G
import su2ed_distsym as DS


def check_small_clusters():
    worst = 0.0
    for A1, A2 in (((2, 0), (0, 2)), ((2, -2), (-2, -1)), ((1, 2), (-3, 2))):
        for K, St in ((0, 0), (1, 0), (1, 1)):
            E = G.SU2GPU(A1, A2, K=K, Stot=St, log=lambda *a: None)
            x = np.random.default_rng(3).standard_normal(E.dim)
            y = cp.asnumpy(E.matvec(cp.asarray(x)))
            yr = E.host.matvec(x)
            rel = float(np.abs(y - yr).max() / np.abs(yr).max())
            worst = max(worst, rel)
            assert rel <= 1e-13, f'FAIL {A1},{A2} K={K} S={St}: rel={rel}'
    print(f'small_clusters_vs_proto: PASS worst_rel={worst:.2e}', flush=True)


def bench_distsym(A1, A2, St, Kname, irr, chunks_str, gflop, check_ref_vec=False, seed=1):
    nK, nO, nI = [int(x) for x in chunks_str.split('x')]
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    t_setup = time.time()
    M = DS.SU2DistSym(A1, A2, K, St, irr, devices=[0], chunks=nK, osplit=nO, isplit=nI, part=P, AB=AB, log=lambda *x: None, overlap=False)
    setup_s = time.time() - t_setup
    x = cp.asarray(np.random.default_rng(seed).standard_normal(M.home_n[0]), dtype=M.vdtype)
    y = cp.zeros_like(x)
    M.matvec([x], [y]); cp.cuda.Device().synchronize()
    ts = []
    for _ in range(3):
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        M.matvec([x], [y])
        cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    med = ts[len(ts) // 2]
    pool = cp.get_default_memory_pool()
    res = dict(
        cluster=[A1, A2], S=St, K=Kname, irrep=irr, chunks=[nK, nO, nI],
        setup_s=round(setup_s, 2),
        min_s=round(ts[0], 5), med_s=round(med, 5), max_s=round(ts[-1], 5),
        tflops_med=round(gflop / med / 1e3, 3),
        pool_GB=round(pool.used_bytes() / 1e9, 3),
    )
    if check_ref_vec:
        res['y_sample'] = cp.asnumpy(y[:1000]).tolist()
        res['y_norm'] = float(cp.linalg.norm(y))
    del M, x, y
    cp.get_default_memory_pool().free_all_blocks()
    return res


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        check_small_clusters()
    elif mode == 'bench':
        # args: A1x A1y A2x A2y S Kname irr chunks gflop [ref_npz_save_or_cmp]
        a = sys.argv[2:]
        A1 = (int(a[0]), int(a[1])); A2 = (int(a[2]), int(a[3]))
        St = int(a[4]); Kname = a[5]; irr = a[6]; chunks = a[7]; gflop = float(a[8])
        r = bench_distsym(A1, A2, St, Kname, irr, chunks, gflop, check_ref_vec=(len(a) > 9))
        if len(a) > 9:
            ref_path = a[9]
            if os.path.exists(ref_path):
                ref = json.load(open(ref_path))
                ys = np.array(r.pop('y_sample')); rs = np.array(ref['y_sample'])
                rel = float(np.abs(ys - rs).max() / max(1e-30, np.abs(rs).max()))
                r['rel_diff_vs_ref'] = rel
                assert rel <= 1e-13, f'FAIL rel_diff={rel}'
            else:
                json.dump(r, open(ref_path, 'w'))
                r.pop('y_sample', None)
        print(json.dumps(r), flush=True)
