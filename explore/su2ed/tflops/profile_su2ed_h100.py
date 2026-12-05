#!/usr/bin/env python3
"""Single-H100 stage-by-stage profile, shape census, roofline, and optimization opportunity recount
for su2ed point-group plans (42b G S=0 X0 and 42b G S=1 X0, or any cluster).

Usage:
  python profile_su2ed_h100.py A1x A1y A2x A2y S Kname irrep mode [chunks] [topN]
  mode: distsym | symfast
  chunks: e.g. 1x1x1 or 4x2x2 (only for distsym)
"""
import sys, os, time, json, ctypes
from collections import defaultdict
import numpy as np
import cupy as cp

import su2ed_proto as S
import su2ed_adapt as AD
import su2ed_gpu as G
import grouped_gemm as gg
import su2ed_distsym as DS
import su2ed_symfast as SF


def ev_time(f, rounds=3):
    f(); cp.cuda.Device().synchronize()
    b = np.inf
    for _ in range(rounds):
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        e0.record(); f(); e1.record(); e1.synchronize()
        b = min(b, cp.cuda.get_elapsed_time(e0, e1) / 1e3)
    return b


def extract_calls_from_distsym(M):
    """Return list of (c, k, kO, kI, pair, c1, c2) in execution order for card 0."""
    cd = M.cards[0]
    calls = []
    for key in sorted(cd['exe'].keys()):
        c, k, kO, kI = key
        for pair, c1, c2 in cd['exe'][key]:
            calls.append((key, pair, c1, c2))
    return calls


def profile_distsym_stages(M, x, y):
    """Measure stage-by-stage GPU event time and host launch time for 1-card SU2DistSym."""
    cd = M.cards[0]
    loc = M._loc()
    g = 0
    ev = lambda: cp.cuda.Event()

    def timed_gpu(fn):
        t0 = time.perf_counter()
        e0, e1 = ev(), ev()
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        host_s = time.perf_counter() - t0
        gpu_s = cp.cuda.get_elapsed_time(e0, e1) / 1e3
        return gpu_s, host_s

    totals = defaultdict(float)
    counts = defaultdict(int)

    cp.cuda.Device(cd['dev']).use()
    g_s, h_s = timed_gpu(lambda: y.fill(0))
    totals['zero_y_gpu'] += g_s; totals['zero_y_host'] += h_s

    if M.q0:
        n_, d = cd['diag']
        if n_:
            g_s, h_s = timed_gpu(lambda: cd['kd']((n_,), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['odims'], d['on12'], d['ovoff'], d['dorb'], x, y)))
            totals['q0_diag_gpu'] += g_s; totals['q0_diag_host'] += h_s

    M._xs = [x]
    for c in DS.DI.ORDER:
        pair = DS.DI.SPECTATOR_PAIR[c]
        for k in range(M.nchunks):
            for kO in range(M.nosplit):
                g_s, h_s = timed_gpu(lambda: M._zero_yl(cd, g, (c, k, kO)))
                totals['zero_yl_gpu'] += g_s; totals['zero_yl_host'] += h_s
                for kI in range(M.nisplit):
                    key = (c, k, kO, kI)
                    if not M.active[key]:
                        continue
                    Li = M.lin[c, k, kI]
                    g_s, h_s = timed_gpu(lambda: M._launch_pack(cd, g, c, k, kI))
                    totals['expand_gpu'] += g_s; totals['expand_host'] += h_s
                    g_s, h_s = timed_gpu(lambda: M._move(Li['pack_seg'], Li['in_seg'], 'pack', 'xl'))
                    totals['move_in_gpu'] += g_s; totals['move_in_host'] += h_s
                    if (c, k, kI) in cd.get('mixi', {}):
                        g_s, h_s = timed_gpu(lambda: cd['eng'].mix_run(cd['mixi'][c, k, kI], pair, cd['xl'], 0))
                        totals['mix_in_gpu'] += g_s; totals['mix_in_host'] += h_s
                    for _, c1, c2 in cd['exe'].get(key, []):
                        t0 = time.perf_counter()
                        e0, e1 = ev(), ev()
                        e0.record(); gg.run(c1); e1.record(); e1.synchronize()
                        totals['stage1_host'] += time.perf_counter() - t0
                        totals['stage1_gpu'] += cp.cuda.get_elapsed_time(e0, e1) / 1e3
                        counts['stage1_calls'] += 1
                        counts['stage1_groups'] += c1['G']
                        counts['stage1_gemms'] += c1['count']

                        t0 = time.perf_counter()
                        e0, e1 = ev(), ev()
                        e0.record()
                        for cc in c2:
                            gg.run(cc)
                        e1.record(); e1.synchronize()
                        totals['stage2_host'] += time.perf_counter() - t0
                        totals['stage2_gpu'] += cp.cuda.get_elapsed_time(e0, e1) / 1e3
                        counts['stage2_calls'] += len(c2)
                        counts['stage2_groups'] += sum(cc['G'] for cc in c2)
                        counts['stage2_gemms'] += sum(cc['count'] for cc in c2)

                if (c, k, kO) in cd.get('mixo', {}):
                    g_s, h_s = timed_gpu(lambda: cd['eng'].mix_run(cd['mixo'][c, k, kO], pair, cd['yl'], 1))
                    totals['mix_out_gpu'] += g_s; totals['mix_out_host'] += h_s

                # fold (without mixo since we timed mixo separately)
                def do_fold():
                    f = M.lout[c, k, kO]['fold'][0]
                    if f['n']:
                        d = cd['fold_d'][c, k, kO]; tb = cd['tab']
                        perm = (pair[0], c, pair[1]); I = np.int32
                        cd['kf']((f['n'],), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['optr'], d['odims'], d['on12'], d['ovoff'],
                                                     d['oscale'], d['dsig'], d['dtab'], d['dsrc'], d['dR'], d['dchi'], tb['pinv'],
                                                     tb['psgn'], tb['Rpool'], I(M.B.n12max), cd['yl'], cd['pbuf'], I(0),
                                                     I(perm[0]), I(perm[1]), I(perm[2])))
                g_s, h_s = timed_gpu(do_fold)
                totals['fold_gpu'] += g_s; totals['fold_host'] += h_s

                Lo = M.lout[c, k, kO]
                g_s, h_s = timed_gpu(lambda: M._move(Lo['pf_seg'], Lo['recv_seg'], 'pbuf', 'recv'))
                totals['move_out_gpu'] += g_s; totals['move_out_host'] += h_s

                g_s, h_s = timed_gpu(lambda: M._launch_adds(cd, g, c, k, kO, [y]))
                totals['adds_gpu'] += g_s; totals['adds_host'] += h_s
    M._xs = None
    return dict(totals), dict(counts)


def analyze_calls(call_list, topN=25, time_classes=True):
    """Analyze all stage-1 and stage-2 calls: shape census, cold roofline, and optimization opportunities."""
    I1 = lambda v: (ctypes.c_int * 1)(int(v))

    def sub(c, j, off, cnt):
        return dict(G=1, ta=I1(c['ta'][j]), tb=I1(c['tb'][j]), m=I1(c['m'][j]), n=I1(c['n'][j]), k=I1(c['k'][j]),
                    lda=I1(c['lda'][j]), ldb=I1(c['ldb'][j]), ldc=I1(c['ldc'][j]), size=I1(cnt), al=c['al'][j:j + 1].copy(),
                    be=c['be'][j:j + 1].copy(), PA=c['PA'][off:off + cnt], PB=c['PB'][off:off + cnt], PC=c['PC'][off:off + cnt],
                    dtype=c['dtype'], compute=c['compute'], count=cnt)

    cls = defaultdict(lambda: dict(count=0, flops=0, groups=[], A=set(), B=set(), alphas=set(), bytes_cold=0, launches=0))
    tot_groups = [0, 0]
    tot_gemms = [0, 0]
    tot_flops = [0, 0]
    tot_bytes = [0, 0]

    # Alpha-elimination & prescale A pool size (stage 2)
    alpha_free_groups_s2 = 0
    prescale_pool = {}  # (pa, m, k, ld, al) -> m*k*8
    first_beta0_savings_bytes = 0
    seen_C_per_bucket = defaultdict(set)

    # Window-1 K-merge (per bucket/pair_q_dSa or per bucket) & T-fanout
    # Group by (bucket_key, C_ptr) across all stage-2 calls in that bucket
    kmerge_groups = defaultdict(list)  # (bucket_key, pc) -> list of (m, n, k, pa, pb, al)
    t_fanout = defaultdict(int)        # (bucket_key, step_idx, pb) -> count

    for b_idx, (bkey, pair, c1, c2) in enumerate(call_list):
        for stage, c in [(1, c1)] + [(2, cc) for cc in c2]:
            st_i = stage - 1
            tot_groups[st_i] += c['G']
            tot_gemms[st_i] += c['count']
            sizes = [int(v) for v in c['size']]
            offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
            PA, PB, PC = cp.asnumpy(c['PA']), cp.asnumpy(c['PB']), cp.asnumpy(c['PC'])

            s2_shapes_in_call = set()
            for j in range(c['G']):
                m, n, k, ta, tb = int(c['m'][j]), int(c['n'][j]), int(c['k'][j]), int(c['ta'][j]), int(c['tb'][j])
                lda, ldb, ldc = int(c['lda'][j]), int(c['ldb'][j]), int(c['ldc'][j])
                al, be = float(c['al'][j]), float(c['be'][j])
                off, cnt = int(offs[j]), sizes[j]
                fl = 2 * m * n * k * cnt
                # Cold HBM bytes: A (m*k) + B (k*n) + C (2*m*n if beta!=0 else m*n)
                by = 8 * (m * k + k * n + (2 if be != 0.0 else 1) * m * n) * cnt
                tot_flops[st_i] += fl
                tot_bytes[st_i] += by

                r = cls[stage, m, n, k, ta, tb]
                r['count'] += cnt; r['flops'] += fl; r['bytes_cold'] += by; r['launches'] += 1
                if time_classes and len(r['groups']) < 2000:
                    r['groups'].append(sub(c, j, off, cnt))
                pa_arr = PA[off:off + cnt]
                pb_arr = PB[off:off + cnt]
                pc_arr = PC[off:off + cnt]
                r['A'].update(pa_arr.tolist()); r['B'].update(pb_arr.tolist()); r['alphas'].add(al)

                if stage == 2:
                    s2_shapes_in_call.add((m, n, k))
                    for idx_g in range(cnt):
                        pa_v, pb_v, pc_v = int(pa_arr[idx_g]), int(pb_arr[idx_g]), int(pc_arr[idx_g])
                        prescale_pool[(pa_v, m, k, lda, al)] = m * k * 8
                        if pc_v not in seen_C_per_bucket[bkey]:
                            seen_C_per_bucket[bkey].add(pc_v)
                            first_beta0_savings_bytes += 8 * m * n
                        kmerge_groups[(bkey, pc_v)].append((m, n, k, pa_v, pb_v, al))
                        t_fanout[(b_idx, pb_v)] += 1
            if stage == 2:
                alpha_free_groups_s2 += len(s2_shapes_in_call)

    # Compute Window-1 K-merge roofline
    kmerge_r_dist = defaultdict(int)
    kmerge_q_bytes = 0
    kmerge_flops = 0
    for (bkey, pc_v), lst in kmerge_groups.items():
        r_len = len(lst)
        kmerge_r_dist[r_len] += 1
        m, n = lst[0][0], lst[0][1]
        ktot = sum(x[2] for x in lst)
        kmerge_flops += 2 * m * n * ktot
        # Cold HBM: read A_j (m*k_j) + read T_j (k_j*n) + write C once (beta=0) or read+write C (beta=1)
        # Note: across (bkey, pc_v), C is written once if first_beta0, else read+write once
        kmerge_q_bytes += 8 * (m * ktot + ktot * n + m * n)

    tfan_dist = defaultdict(int)
    for cnt_t in t_fanout.values():
        tfan_dist[cnt_t] += 1

    # Stage 1 & 2 sequential cold roofline
    t1_cold = max(tot_flops[0] / 67e12, tot_bytes[0] / 3.35e12)
    t2_cold = max(tot_flops[1] / 67e12, tot_bytes[1] / 3.35e12)
    roof_cold_s1 = (tot_flops[0] / t1_cold / 1e12) if t1_cold > 0 else 0
    roof_cold_s2 = (tot_flops[1] / t2_cold / 1e12) if t2_cold > 0 else 0
    roof_cold_12 = ((tot_flops[0] + tot_flops[1]) / (t1_cold + t2_cold) / 1e12) if (t1_cold + t2_cold) > 0 else 0

    t2_km = max(kmerge_flops / 67e12, kmerge_q_bytes / 3.35e12)
    roof_km_s2 = (kmerge_flops / t2_km / 1e12) if t2_km > 0 else 0
    roof_km_12 = ((tot_flops[0] + kmerge_flops) / (t1_cold + t2_km) / 1e12) if (t1_cold + t2_km) > 0 else 0

    # Size bands
    bands = defaultdict(lambda: dict(gemms=0, launches=0, gflop=0.0, cold_gb=0.0))
    for key, r in cls.items():
        s = min(key[1], key[2], key[3])
        b = '<=8' if s <= 8 else '<=16' if s <= 16 else '<=32' if s <= 32 else '<=64' if s <= 64 else '<=128' if s <= 128 else '>128'
        bands[b]['gemms'] += r['count']
        bands[b]['launches'] += r['launches']
        bands[b]['gflop'] += r['flops'] / 1e9
        bands[b]['cold_gb'] += r['bytes_cold'] / 1e9

    # Sort classes by flops and by launches to time top classes
    cls_list = []
    for key, r in cls.items():
        ai = r['flops'] / r['bytes_cold'] if r['bytes_cold'] > 0 else 0
        roof = min(67.0, 3.35 * ai)
        cls_list.append((key, r, ai, roof))

    top_by_flops = sorted(cls_list, key=lambda x: -x[1]['flops'])[:topN]
    top_by_launches = sorted(cls_list, key=lambda x: -x[1]['launches'])[:15]
    to_time = {x[0]: x for x in top_by_flops + top_by_launches}

    top_rows = []
    for key, (k_, r, ai, roof) in to_time.items():
        t_alone = ev_time(lambda r=r: [gg.run(g) for g in r['groups']]) if (time_classes and len(r['groups']) <= 2000) else None
        top_rows.append(dict(
            stage=k_[0], m=k_[1], n=k_[2], k=k_[3], ta=k_[4], tb=k_[5],
            gemms=r['count'], launches=r['launches'], gflop=round(r['flops'] / 1e9, 4),
            cold_gb=round(r['bytes_cold'] / 1e9, 4), ai=round(ai, 2), roof_tflops=round(roof, 2),
            alone_ms=round(t_alone * 1e3, 3) if t_alone is not None else None,
            tflops_alone=round(r['flops'] / t_alone / 1e12, 3) if (t_alone and t_alone > 0) else None,
            distinct_A=len(r['A']), distinct_B=len(r['B']), distinct_alpha=len(r['alphas']),
            sampled=len(r['groups']) < r['launches']
        ))
    top_rows.sort(key=lambda d: -(d['gflop']))

    return dict(
        stage1=dict(groups=tot_groups[0], gemms=tot_gemms[0], gflop=round(tot_flops[0] / 1e9, 3), cold_gb=round(tot_bytes[0] / 1e9, 3), roof_tflops=round(roof_cold_s1, 3)),
        stage2=dict(groups=tot_groups[1], gemms=tot_gemms[1], gflop=round(tot_flops[1] / 1e9, 3), cold_gb=round(tot_bytes[1] / 1e9, 3), roof_tflops=round(roof_cold_s2, 3)),
        combined=dict(classes=len(cls), groups=sum(tot_groups), gemms=sum(tot_gemms), gflop=round(sum(tot_flops) / 1e9, 3), cold_gb=round(sum(tot_bytes) / 1e9, 3), roof_12_tflops=round(roof_cold_12, 3)),
        opportunities=dict(
            s2_groups_now=tot_groups[1],
            s2_groups_alpha_free=alpha_free_groups_s2,
            prescale_A_unique_entries=len(prescale_pool),
            prescale_A_MB=round(sum(prescale_pool.values()) / 1e6, 2),
            first_beta0_savings_GB=round(first_beta0_savings_bytes / 1e9, 3),
            kmerge_tasks=len(kmerge_groups),
            kmerge_r_hist={str(k): v for k, v in sorted(kmerge_r_dist.items())[:25]},
            kmerge_s2_cold_gb=round(kmerge_q_bytes / 1e9, 3),
            kmerge_s2_roof_tflops=round(roof_km_s2, 3),
            kmerge_12_roof_tflops=round(roof_km_12, 3),
            t_fanout_hist={str(k): v for k, v in sorted(tfan_dist.items())[:15]},
        ),
        bands=dict(bands),
        top_shapes=top_rows,
    )


def main():
    a = sys.argv[1:]
    A1 = (int(a[0]), int(a[1])); A2 = (int(a[2]), int(a[3]))
    St = int(a[4]); Kname = a[5]; irr = a[6]; mode = a[7]
    chunks_str = a[8] if len(a) > 8 else '1x1x1'
    topN = int(a[9]) if len(a) > 9 else 25

    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)

    if mode == 'distsym':
        nK, nO, nI = [int(x) for x in chunks_str.split('x')]
        M = DS.SU2DistSym(A1, A2, K, St, irr, devices=[0], chunks=nK, osplit=nO, isplit=nI, part=P, AB=AB, log=lambda *x: None)
        x = cp.asarray(np.random.default_rng(1).standard_normal(M.home_n[0]), dtype=M.vdtype)
        y = cp.zeros_like(x)
        # Warmup
        M.matvec([x], [y]); cp.cuda.Device().synchronize()
        ts = []
        for _ in range(5):
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            M.matvec([x], [y])
            cp.cuda.Device().synchronize()
            ts.append(time.perf_counter() - t0)
        ts.sort()
        pool = cp.get_default_memory_pool()
        stages_gpu_host, counts = profile_distsym_stages(M, x, y)
        call_list = extract_calls_from_distsym(M)
        census = analyze_calls(call_list, topN=topN, time_classes=True)
        tot_gflop = census['combined']['gflop']
        med_s = ts[len(ts) // 2]
        out = dict(
            mode='distsym', cluster=[A1, A2], S=St, K=Kname, irrep=irr, chunks=[nK, nO, nI],
            dim=int(M.dim), stored=int(M.n),
            device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
            product_s=dict(min=round(ts[0], 5), median=round(med_s, 5), max=round(ts[-1], 5)),
            tflops_useful_median=round(tot_gflop / med_s / 1e3, 3),
            tflops_useful_min=round(tot_gflop / ts[0] / 1e3, 3),
            pool_used_GB=round(pool.used_bytes() / 1e9, 3),
            pool_total_GB=round(pool.total_bytes() / 1e9, 3),
            stages={k: round(v, 5) for k, v in stages_gpu_host.items()},
            counts=counts,
            census=census,
        )
        print(json.dumps(out), flush=True)
    else:
        raise ValueError(f'Unsupported mode {mode}')


if __name__ == '__main__':
    main()
