#!/usr/bin/env python3
"""Two-rank link benchmark; JSON contains decimal GB/s and seconds.

Both ranks need enough GPU memory for their send and receive arrays. The
largest case is 770,221,520 float64 elements (6,161,772,160 bytes).
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import cupy as cp
import numpy as np
from edc.link import Link


def check(a, expected):
    flat = a.reshape(-1)
    n = flat.size
    indices = cp.asarray(np.unique(np.r_[0, np.linspace(0, n - 1, min(n, 257), dtype=np.int64), n - 1]))
    if not bool(cp.all(flat[indices] == expected).item()):
        raise AssertionError('transfer sample mismatch: expected %s' % expected)


def stats(times):
    return {'best_seconds': min(times), 'median_seconds': statistics.median(times)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', default='auto', choices=['auto', 'ipc', 'nccl', 'tcp'])
    parser.add_argument('--streams', type=int, default=1)
    parser.add_argument('--json', default='link_bench.json')
    args = parser.parse_args()
    link = Link.open(backend=args.backend, streams=args.streams)
    rank = link.rank
    result = {'link_info': link.info, 'latency': {}, 'bandwidth': []}
    try:
        print('rank %d link.info: %s' % (rank, json.dumps(link.info)), flush=True)
        for nbytes in (8, 1024):
            x = cp.full(nbytes // 8, rank + 1, dtype=cp.float64)
            out = cp.empty_like(x)
            times = []
            link.barrier()
            for _ in range(1000):
                if rank == 0:
                    start = time.perf_counter()
                    link.send(x, tag=10)
                    link.recv(tag=11, out=out)
                    times.append(time.perf_counter() - start)
                    check(out, 2)
                else:
                    link.recv(tag=10, out=out)
                    check(out, 1)
                    link.send(x, tag=11)
            link.barrier()
            if rank == 0: result['latency'][str(nbytes)] = {'round_trip_median_seconds': statistics.median(times), 'iterations': 1000}
        sizes = [n * 1024 * 1024 for n in (1, 4, 16, 64, 256, 1024)] + [770221520 * 8]
        for nbytes in sizes:
            x = cp.full(nbytes // 8, rank + 1, dtype=cp.float64)
            out = cp.empty_like(x)
            row = {'bytes': nbytes}
            for mode in ('one_way', 'sendrecv'):
                times = []
                for repeat in range(5):
                    link.barrier()
                    start = time.perf_counter()
                    if mode == 'one_way':
                        if rank == 0: link.send(x, tag=20)
                        else:
                            link.recv(tag=20, out=out)
                            check(out, 1)
                        # Includes receiver validation and acknowledgment; prevents
                        # socket buffering from overstating completion bandwidth.
                        link.barrier()
                    else:
                        link.sendrecv(x, tag=21, out=out)
                        check(out, 2-rank)
                        link.barrier()
                    elapsed = time.perf_counter() - start
                    times.append(elapsed)
                # Rank zero reports wall time through completion on both ranks.
                if rank == 0:
                    row[mode] = dict(stats(times), best_GB_s=nbytes / min(times) / 1e9,
                                     median_GB_s=nbytes / statistics.median(times) / 1e9,
                                     repetitions=5)
            if rank == 0:
                result['bandwidth'].append(row)
                print(json.dumps(row), flush=True)
            del x, out
            cp.get_default_memory_pool().free_all_blocks()
        # Alternating directions make each transfer depend on its predecessor.
        sizes = [int(round(.94 * 1024 * 1024)) if i % 2 == 0 else
                 int(round(1_000_000 * 16 ** ((i // 2) / 14))) for i in range(30)]
        buffers = [cp.full(n, rank + 1, dtype=cp.uint8) for n in sizes]
        times = []
        for repeat in range(5):
            link.barrier()
            start = time.perf_counter()
            previous = None
            for i, buf in enumerate(buffers):
                if rank == i % 2:
                    if previous is not None: buf[0] = previous[0]
                    link.send(buf, tag=100 + i)
                else:
                    previous = link.recv(tag=100 + i, out=buf)
            link.barrier()
            times.append(time.perf_counter() - start)
            for i, buf in enumerate(buffers):
                if rank != i % 2 and int(buf[0].item()) != 1:
                    raise AssertionError('split-A dependency mismatch at step %d' % i)
        if rank == 0:
            result['split_a'] = dict(stats(times), bytes_per_message=sizes,
                                     total_bytes=sum(sizes), repetitions=5)
            print(json.dumps({'split_a': result['split_a']}), flush=True)
        if rank == 0:
            with open(args.json, 'w') as f: json.dump(result, f, indent=2)
            print('wrote', args.json, flush=True)
        link.barrier()
    except Exception as e:
        link._fail(e)
        raise
    finally:
        link.close()


if __name__ == '__main__': main()
