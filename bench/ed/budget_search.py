#!/usr/bin/env python3
"""Probe every requested CuPy pool limit in its own process. No monotonicity assumption."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--revision', required=True)
    ap.add_argument('--mib', required=True, nargs='+', type=int)
    ap.add_argument('--storage', choices=('fly', 'full'), default='fly')
    args = ap.parse_args()
    if min(args.mib) <= 0 or len(set(args.mib)) != len(args.mib):
        ap.error('use distinct positive integer MiB')
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for value in args.mib:
        where = args.out / str(value)
        cmd = [sys.executable, str(Path(__file__).with_name('verified.py')), 'K24', 'sub', '--device', 'gpu',
               '--storage', args.storage, '--pool-bytes', str(value * 2**20), '--revision', args.revision,
               '--out', str(where), '--cache', args.cache]
        code = subprocess.run(cmd).returncode
        data = json.loads((where / 'result.json').read_text())
        if data['memory'].get('pool_limit') != value * 2**20 or data['failure'] not in (None, 'out_of_memory'):
            raise RuntimeError(f'{value} MiB: unverified cap or failure unrelated to memory')
        if code != int(data['status'] == 'rejected'):
            raise RuntimeError('inconsistent worker status')
        results.append(dict(pool_bytes=value*2**20, status=data['status'], failure=data['failure'],
                            peak_reserved=data['memory']['peak_reserved'], residual=data['quality'].get('residual')))
    passed = [r['pool_bytes'] for r in results if r['status'] == 'accepted']
    minimum = min(passed, default=None)
    report = dict(scope='K24 CuPy default device pool only', tested=results, minimum_success_on_grid=minimum,
                  largest_failed_below=max((r['pool_bytes'] for r in results
                  if minimum is not None and r['pool_bytes'] < minimum), default=None))
    (args.out/'grid.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
