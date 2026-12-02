#!/usr/bin/env python3
"""Where the time and memory of one su2ed product go (one GPU): host set-up, plan, per-pair relayout / stage 1 / stage 2,
FP64 flop rate of the grouped GEMMs, and the device memory by component.

    python explore/su2ed/profile_gpu.py A1x A1y A2x A2y S [K index]      (one JSON line)"""
import sys, time, json
import numpy as np, cupy as cp
import su2ed_gpu as G


def flops(c):
    return sum(2.0 * c['m'][i] * c['n'][i] * c['k'][i] * c['size'][i] for i in range(c['G']))


def main():
    A1 = (int(sys.argv[1]), int(sys.argv[2])); A2 = (int(sys.argv[3]), int(sys.argv[4])); St = int(sys.argv[5])
    K = int(sys.argv[6]) if len(sys.argv) > 6 else None
    pool = cp.get_default_memory_pool()
    t0 = time.time(); E = G.SU2GPU(A1, A2, K=K, Stot=St, build=False, log=lambda *a: None); t_host = time.time() - t0
    m_vec = pool.used_bytes()
    t0 = time.time(); E._plan_fast(); t_plan = time.time() - t0
    m_plan = pool.used_bytes() - m_vec
    x = cp.asarray(np.random.default_rng(1).standard_normal(E.dim)); y = cp.zeros_like(x)
    E.matvec(x, y); cp.cuda.Device().synchronize()
    ts = []
    for _ in range(3):
        t = time.time(); E.matvec(x, y); cp.cuda.Device().synchronize(); ts.append(time.time() - t)
    # per pair phases with events
    ph = {}
    ev = lambda: cp.cuda.Event()
    y.fill(0); cur = None
    for pair, c1, c2 in E.exe:
        key = str(pair)
        d = ph.setdefault(key, dict(relayout=0.0, stage1=0.0, stage2=0.0, flop1=0.0, flop2=0.0, gemms1=0, gemms2=0))
        if pair != cur:
            a = ev(); a.record()
            if cur is not None:
                E._relayout(E.yl, y, cur, 1)
            E._relayout(x, E.xl, pair, 0); E.yl.fill(0); cur = pair
            b = ev(); b.record(); b.synchronize(); d['relayout'] += cp.cuda.get_elapsed_time(a, b) / 1e3
        a = ev(); a.record(); G.gg.run(c1); b = ev(); b.record(); b.synchronize()
        d['stage1'] += cp.cuda.get_elapsed_time(a, b) / 1e3; d['flop1'] += flops(c1); d['gemms1'] += c1['count']
        a = ev(); a.record()
        for c in c2:
            G.gg.run(c); d['flop2'] += flops(c); d['gemms2'] += c['count']
        b = ev(); b.record(); b.synchronize(); d['stage2'] += cp.cuda.get_elapsed_time(a, b) / 1e3
    tot_flop = sum(d['flop1'] + d['flop2'] for d in ph.values())
    rec = dict(N=E.N, S=St, dim=int(E.dim), blocks=len(E.boff), host_seconds=t_host, plan_seconds=t_plan,
               product_seconds=min(ts), flop_per_product=tot_flop, tflops=tot_flop / min(ts) / 1e12,
               memory=dict(vector_GB=E.dim * 8 / 1e9, xl_yl_GB=2 * E.dim * 8 / 1e9, T_GB=E.T.nbytes / 1e9,
                           A_GB=sum({id(v): v.nbytes for Ad in E.Adev for v in Ad.values()}.values()) / 1e9, plan_and_T_GB=m_plan / 1e9,
                           pool_used_GB=pool.used_bytes() / 1e9, pool_total_GB=pool.total_bytes() / 1e9),
               phases=ph)
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
