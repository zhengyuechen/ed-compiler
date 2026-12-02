#!/usr/bin/env python3
"""GEMM census of one su2ed_dist product (card 0): per shape class (stage, m, n, k, ta, tb) the number of GEMMs, flops,
time when the class runs alone, distinct left and right matrices, and whether GEMMs could be merged into larger ones.

    python explore/su2ed/gemm_census.py A1x A1y A2x A2y S cards chunks [top]

Merging tests (column-major cuBLAS convention, C = alpha op(A) op(B) + beta C):
  along n  (same A pointer, same alpha): op(B) and C of consecutive GEMMs adjacent in memory, so they form one wider GEMM;
  along m  (same B pointer, same alpha): op(A) and C of consecutive GEMMs adjacent, so they form one taller GEMM.
The fraction reported is the share of GEMMs that would disappear if every adjacent run were merged.
Times: each (call, group) of the class is launched alone (one group per grouped call), best of 3 rounds; 'production' is
card 0 running its real grouped calls in order.  Prints one JSON line."""
import sys, os, json, time, ctypes
from collections import defaultdict
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_dist as D
import grouped_gemm as gg

a = sys.argv[1:]
A1, A2, St, P, K = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), int(a[5]), int(a[6])
TOP = int(a[7]) if len(a) > 7 else 25
t0 = time.time()
M = D.SU2Dist(A1, A2, Stot=St, devices=list(range(P)), chunks=K, log=lambda *x: None)
setup_s = time.time() - t0
x = M.empty(); M._random_fill(x, 1); y = M.empty()
M.matvec(x, y)
best, phases = np.inf, None
for _ in range(3):
    tm = {}; s = time.time(); M.matvec(x, y, timing=tm); s = time.time() - s
    if s < best:
        best, phases = s, tm
cd = M.cards[0]


def ev_time(f, rounds=3):
    """best wall time of f() on device 0 (CUDA events)"""
    with cp.cuda.Device(cd['dev']):
        f(); cp.cuda.Device().synchronize()
        b = np.inf
        for _ in range(rounds):
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record(); f(); e1.record(); e1.synchronize()
            b = min(b, cp.cuda.get_elapsed_time(e0, e1) / 1e3)
        return b


calls = []                                  # (stage, prepared call) in production order
for key in sorted(cd['exe'], key=lambda kk: (D.ORDER.index(kk[0]), kk[1])):
    for _, c1, c2 in cd['exe'][key]:
        calls.append((1, c1))
        calls += [(2, c) for c in c2]
production = ev_time(lambda: [gg.run(c) for _, c in calls])

I1 = lambda v: (ctypes.c_int * 1)(int(v))


def sub(c, j, off, cnt):
    return dict(G=1, ta=I1(c['ta'][j]), tb=I1(c['tb'][j]), m=I1(c['m'][j]), n=I1(c['n'][j]), k=I1(c['k'][j]),
                lda=I1(c['lda'][j]), ldb=I1(c['ldb'][j]), ldc=I1(c['ldc'][j]), size=I1(cnt), al=c['al'][j:j + 1].copy(),
                be=c['be'][j:j + 1].copy(), PA=c['PA'][off:off + cnt], PB=c['PB'][off:off + cnt], PC=c['PC'][off:off + cnt],
                dtype=c['dtype'], compute=c['compute'], count=cnt)


cls = defaultdict(lambda: dict(count=0, flops=0, groups=[], A=set(), B=set(), alphas=set(), merge_n=0, merge_m=0))
for stage, c in calls:
    sizes = [int(v) for v in c['size']]
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    PA, PB, PC = cp.asnumpy(c['PA']), cp.asnumpy(c['PB']), cp.asnumpy(c['PC'])
    for j in range(c['G']):
        m, n, k, ta, tb = int(c['m'][j]), int(c['n'][j]), int(c['k'][j]), int(c['ta'][j]), int(c['tb'][j])
        lda, ldb, ldc = int(c['lda'][j]), int(c['ldb'][j]), int(c['ldc'][j])
        off, cnt = int(offs[j]), sizes[j]
        r = cls[stage, m, n, k, ta, tb]
        r['count'] += cnt; r['flops'] += 2 * m * n * k * cnt
        r['groups'].append(sub(c, j, off, cnt))
        pa, pb, pc = PA[off:off + cnt], PB[off:off + cnt], PC[off:off + cnt]
        r['A'].update(pa.tolist()); r['B'].update(pb.tolist()); r['alphas'].add(float(c['al'][j]))
        # along n: same A; op(B) columns and C columns continue in memory
        bstep = (n * ldb if tb == 0 else n) * 8; cstep = n * ldc * 8
        o = np.lexsort((pb, pa)); sa, sb, sc = pa[o], pb[o], pc[o]
        r['merge_n'] += int(np.sum((sa[1:] == sa[:-1]) & (sb[1:] - sb[:-1] == bstep) & (sc[1:] - sc[:-1] == cstep)))
        # along m: same B; op(A) rows and C rows continue in memory
        astep = (m if ta == 0 else m * lda) * 8; cstep2 = m * 8
        o = np.lexsort((pa, pb)); sa, sb, sc = pa[o], pb[o], pc[o]
        r['merge_m'] += int(np.sum((sb[1:] == sb[:-1]) & (sa[1:] - sa[:-1] == astep) & (sc[1:] - sc[:-1] == cstep2)))

rows = []
for key, r in cls.items():
    t = ev_time(lambda r=r: [gg.run(g) for g in r['groups']])
    rows.append(dict(stage=key[0], m=key[1], n=key[2], k=key[3], ta=key[4], tb=key[5], gemms=r['count'],
                     launches=len(r['groups']), gflop=r['flops'] / 1e9, alone_ms=t * 1e3,
                     tflops_alone=r['flops'] / t / 1e12 if t > 0 else None, distinct_left=len(r['A']),
                     distinct_right=len(r['B']), distinct_alpha=len(r['alphas']),
                     merge_n_frac=r['merge_n'] / r['count'], merge_m_frac=r['merge_m'] / r['count']))
rows.sort(key=lambda d: -d['alone_ms'])
tot_alone = sum(d['alone_ms'] for d in rows); tot_flop = sum(d['gflop'] for d in rows)
for d in rows:
    d['share_of_alone'] = d['alone_ms'] / tot_alone
    d['ms_scaled_to_production'] = d['share_of_alone'] * production * 1e3
# summaries by size band of the smallest dimension
bands = defaultdict(lambda: dict(gemms=0, gflop=0.0, alone_ms=0.0))
for d in rows:
    s = min(d['m'], d['n'], d['k']); b = '<=8' if s <= 8 else '<=32' if s <= 32 else '<=128' if s <= 128 else '>128'
    bands[b]['gemms'] += d['gemms']; bands[b]['gflop'] += d['gflop']; bands[b]['alone_ms'] += d['alone_ms']
out = dict(cluster=[A1, A2], S=St, cards=P, chunks=K, dim=int(M.dim), setup_s=setup_s, device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
           product_seconds_all_cards=best, phases={f'{k_[0]}{k_[1]}': round(v_, 4) for k_, v_ in phases.items()},
           card0=dict(calls=len(calls), classes=len(rows), gemms=sum(d['gemms'] for d in rows), gflop=tot_flop,
                      production_ms=production * 1e3, production_tflops=tot_flop / production / 1e3,
                      sum_alone_ms=tot_alone,
                      merge_n_frac=sum(d['merge_n_frac'] * d['gemms'] for d in rows) / max(1, sum(d['gemms'] for d in rows)),
                      merge_m_frac=sum(d['merge_m_frac'] * d['gemms'] for d in rows) / max(1, sum(d['gemms'] for d in rows))),
           bands=bands, top=rows[:TOP])
print(json.dumps(out), flush=True)
