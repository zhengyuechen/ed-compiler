#!/usr/bin/env python3
"""Two-rank Link.exchange benchmark (bulk device-to-device transfer as used by the distributed su2ed product).

One JSON line per case on rank 0: decimal GB/s per direction, best and median of the repeats.
Cases: host staging ceiling (pinned D2H / H2D copies, alone and together), exchange one way and both ways for
several sizes, one message split into k pieces, and an exchange running while the card does a large FP64 GEMM
(does communication slow the GEMM, and the reverse).  NCCL settings come from the environment; the line repeats
the NCCL_* variables so that runs with different settings can be told apart.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import cupy as cp
from edc_link import Link


def timed(fn, link, repeats):
    times = []
    for _ in range(repeats):
        link.barrier()
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times), statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', default='0.25,1,2.7', help='GB per direction')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--label', default='')
    ap.add_argument('--quick', action='store_true', help='only the 2.7 GB both-ways case and the overlap case')
    ap.add_argument('--align', action='store_true', help='only the largest size both ways with byte offsets of the slices')
    args = ap.parse_args()
    link = Link.open(device=0, backend=os.environ.get('EDC_LINK_BACKEND', 'nccl'))
    rank = link.rank
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith('NCCL_') and k not in ('NCCL_DEBUG', 'NCCL_DEBUG_SUBSYS')}

    def out(rec):
        if rank == 0:
            rec.update(label=args.label, nccl_env=env)
            print(json.dumps(rec), flush=True)

    try:
        sizes = [float(s) for s in args.sizes.split(',')]
        nmax = int(max(sizes) * 1e9)
        sbuf = cp.full(nmax + 4096, rank + 1, dtype=cp.uint8)
        rbuf = cp.zeros(nmax + 4096, dtype=cp.uint8)
        if args.align:                                          # slice start offsets (bytes) of the sent / received piece
            n = nmax
            for so, ro in ((0, 0), (8, 0), (0, 8), (8, 8), (16, 16), (8, 24), (256, 256)):
                def fn():
                    link.exchange([sbuf[so:so + n]], [rbuf[ro:ro + n]])
                b, m = timed(fn, link, args.repeats)
                out(dict(case='exchange_offset', send_offset=so, recv_offset=ro, GB=n / 1e9, best_GB_s=n / b / 1e9,
                         median_GB_s=n / m / 1e9))
            link.close()
            return
        if not args.quick:                                      # host staging ceiling on this node
            h = cp.cuda.alloc_pinned_memory(nmax)
            h2 = cp.cuda.alloc_pinned_memory(nmax)
            s1, s2 = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
            def d2h():
                cp.cuda.runtime.memcpyAsync(h.ptr, sbuf.data.ptr, nmax, cp.cuda.runtime.memcpyDeviceToHost, s1.ptr); s1.synchronize()
            def h2d():
                cp.cuda.runtime.memcpyAsync(rbuf.data.ptr, h2.ptr, nmax, cp.cuda.runtime.memcpyHostToDevice, s2.ptr); s2.synchronize()
            def both():
                cp.cuda.runtime.memcpyAsync(h.ptr, sbuf.data.ptr, nmax, cp.cuda.runtime.memcpyDeviceToHost, s1.ptr)
                cp.cuda.runtime.memcpyAsync(rbuf.data.ptr, h2.ptr, nmax, cp.cuda.runtime.memcpyHostToDevice, s2.ptr)
                s1.synchronize(); s2.synchronize()
            for name, fn in (('pinned_d2h', d2h), ('pinned_h2d', h2d), ('pinned_both', both)):
                b, m = timed(fn, link, args.repeats)
                out(dict(case=name, GB=nmax / 1e9, best_GB_s=nmax / b / 1e9, median_GB_s=nmax / m / 1e9))
            del h, h2
        for gb in (sizes if not args.quick else [max(sizes)]):
            n = int(gb * 1e9)
            modes = ('both', 'one_way') if not args.quick else ('both',)
            for mode in modes:
                for k in ((1, 4, 16) if mode == 'both' and not args.quick else (1,)):
                    step = -(-n // k)
                    def fn():
                        sends = [sbuf[i:min(n, i + step)] for i in range(0, n, step)]
                        recvs = [rbuf[i:min(n, i + step)] for i in range(0, n, step)]
                        if mode == 'one_way':
                            sends, recvs = (sends, []) if rank == 0 else ([], recvs)
                        link.exchange(sends, recvs)
                    b, m = timed(fn, link, args.repeats)
                    if mode == 'both' or rank == 1:
                        ok = bool((rbuf[:n:max(1, n // 4096)] == (2 - rank)).all().item())
                    else:
                        ok = True
                    ok = bool(link.allreduce(int(not ok)) == 0)
                    out(dict(case='exchange', mode=mode, pieces=k, GB=gb, best_s=b, median_s=m,
                             best_GB_s=gb / b, median_GB_s=gb / m, data_ok=ok))
        # exchange while the card runs FP64 GEMMs on another stream
        a = cp.random.default_rng(rank).standard_normal((12288, 12288))
        c = cp.empty_like(a)
        gs = cp.cuda.Stream(non_blocking=True)
        def gemms(reps=6):
            with gs:
                for _ in range(reps):
                    cp.matmul(a, a, out=c)
        def gemm_alone():
            gemms(); gs.synchronize()
        n = int(max(sizes) * 1e9)
        def xch():
            link.exchange([sbuf[:n]], [rbuf[:n]])
        def overlap():
            gemms(); xch(); gs.synchronize()
        gemms(1); gs.synchronize()
        g, _ = timed(gemm_alone, link, 3)
        x, _ = timed(xch, link, 3)
        o, _ = timed(overlap, link, 3)
        out(dict(case='overlap', GB=n / 1e9, gemm_alone_s=g, exchange_alone_s=x, together_s=o,
                 serial_s=g + x, hidden_fraction=(g + x - o) / min(g, x)))
    except Exception as e:
        link._fail(e)
        raise
    finally:
        link.close()


if __name__ == '__main__':
    main()
