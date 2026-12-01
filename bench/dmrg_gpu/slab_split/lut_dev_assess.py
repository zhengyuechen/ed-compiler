#!/usr/bin/env python3
"""YC8 device LUT acceptance: criteria fixed BEFORE any run.

A=1slab (production default), B=1slablut (host), C=1slablutdev (device).
One warm-up of each, then three measured rounds: ABC, CAB, BCA. Every
invocation is a new process on the same H100, with the fixed YC8 command
accept_run.py 5 4 2400 28 0 <version> 0 and reference
<reference run>/run_warm_s_s0_n28.json.

All twelve runs, INCLUDING warm-ups, must reproduce reference energy, final
true residual, product count and per-sweep (E, products) trajectory exactly.
C's lut_build_seconds must be <0.5 s in EVERY measured run (host: 10.5-15.9 s).
C's whole-run run_seconds must be below A's in EVERY round, and the median
of (A-C)/A across the three rounds must strictly exceed 0.01.
Warm-ups are excluded from timing gates. Report all runs, process wall from
/usr/bin/time -p, and paired C-A / C-B differences; no slab-time gain gate.

Usage: lut_dev_assess.py REF.json RUNDIR (JSON stdout; nonzero on failure).
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics


A, B, C = '1slab', '1slablut', '1slablutdev'
ORDERS = ((A, B, C), (C, A, B), (B, C, A))
TIMINGS = ('run_seconds', 'wall_seconds', 'lut_build_seconds', 'upload_seconds', 'slab_seconds')


def run_record(path, run):
    summary = run['summary']
    match = re.search(r'^real ([0-9.]+)\s*$', path.with_suffix('.log').read_text(), re.M)
    return dict(run_seconds=summary['run_seconds'],
                wall_seconds=float(match[1]) if match else None,
                lut_build_seconds=summary.get('lut_build_seconds', 0.0),
                upload_seconds=summary['seconds_by_part']['upload'],
                slab_seconds=summary['seconds_by_part']['slab'],
                pool_peak_GiB=summary['pool_peak_GiB'])


def assess(reference, directory):
    rs = reference['summary']; records, checks, errors = {}, {}, {}
    expected = [(f'warmup_{v}', v) for v in (A, B, C)]
    expected += [(f'round{i}_{v}', v) for i, order in enumerate(ORDERS, 1) for v in order]
    for name, version in expected:
        try:
            path = directory / (name + '.json')
            run = json.loads(path.read_text()); s = run['summary']
            record = run_record(path, run)
            c = dict(energy=s['E'] == rs['E'],
                     true_residual=s['true_residual_final'] == rs['true_residual_final'],
                     products=s['products'] == rs['products'],
                     trajectory=[(sw['E'], sw['products']) for sw in run['sweeps']]
                                == [(sw['E'], sw['products']) for sw in reference['sweeps']],
                     fixed_input=all(s[k] == rs[k] == value for k, value in
                                     zip(('N', 'nup', 'K', 'D', 'seed'), (56, 28, 0, 2400, 0))),
                     production_path=s['which'] == version and 'H100' in s['device'],
                     timing_comparable=s['timing_comparable'] is True,
                     finite_nonnegative_metrics=all(value is not None and math.isfinite(value) and value >= 0
                                                    for value in record.values()),
                     positive_times=record['run_seconds'] > 0 and record['wall_seconds'] is not None
                                    and record['wall_seconds'] > 0 and record['slab_seconds'] > 0,
                     lut_fields=version == A or (s['lut_table_peak_bytes'] > 0
                                                and s['lut_products'] > 0 and 'lut_build_seconds' in s))
            if 'E_rayleigh_final' in rs:
                c['rayleigh'] = s['E_rayleigh_final'] == rs['E_rayleigh_final']
            if name.startswith('round') and version == C:
                c['device_build_lt_half_second'] = 0 <= record['lut_build_seconds'] < 0.5
            checks[name] = c
            # Keep invalid nonfinite data out of the JSON report; the failed
            # check still rejects the run and prevents a complete round.
            if c['finite_nonnegative_metrics']:
                records[name] = record
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            checks[name] = {'complete_valid_run': False}
            errors[name] = f'{type(exc).__name__}: {exc}'
    rounds = []; order_ok = True
    for i, expected_order in enumerate(ORDERS, 1):
        try:
            order = json.loads((directory / f'round{i}.order').read_text())
        except (OSError, ValueError):
            order = None
        order_ok = order_ok and order == list(expected_order)
        a, b, c = (records.get(f'round{i}_{v}') for v in (A, B, C))
        if a is None or b is None or c is None:
            continue
        rounds.append(dict(round=i, order=order,
                           C_minus_A={k: c[k]-a[k] for k in TIMINGS},
                           C_minus_B={k: c[k]-b[k] for k in TIMINGS},
                           relative_run_drop=(a['run_seconds']-c['run_seconds'])/a['run_seconds']
                                             if a['run_seconds'] > 0 else None))
    drops = [row['relative_run_drop'] for row in rounds if row['relative_run_drop'] is not None]
    median = statistics.median(drops) if len(drops) == 3 else None
    build_checks = [checks[f'round{i}_{C}'].get('device_build_lt_half_second', False) for i in (1, 2, 3)]
    criteria = dict(all_twelve_runs_match_reference=len(records) == 12 and not errors
                    and all(all(c.values()) for c in checks.values()),
                    all_three_rounds_and_prescribed_order=len(rounds) == 3 and order_ok,
                    device_build_lt_half_second_every_measured_run=all(build_checks),
                    device_run_below_baseline_every_round=len(drops) == 3 and all(drop > 0 for drop in drops),
                    median_paired_relative_run_drop_gt_1pct=median is not None and median > 0.01)
    return dict(criteria=criteria, passed=all(criteria.values()), records=records,
                checks=checks, errors=errors, rounds=rounds, median_paired_relative_run_drop=median)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = assess(json.loads(args.reference.read_text()), args.directory)
    report['reference'] = str(args.reference)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
