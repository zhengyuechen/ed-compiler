#!/usr/bin/env python3
"""YC8 LUT acceptance, criteria fixed BEFORE the experiment (2026-11-26).

All eight runs (two warmups, six measured) must reproduce reference energy,
final true residual, product count and per-sweep (energy, products) exactly.
The nine segments must reconcile with aggregate AND per-sweep timers in every
run (<1e-6 s), and visit/reslog counts must equal recorded products. Real H100
grouped cuBLAS, the fixed input, all files and AB/BA/AB order are required.

Gain: slab seconds decrease in EACH of three measured pairs, AND median of
(baseline slab - LUT slab)/baseline slab strictly exceeds 0.01. Warmups are
excluded from that statistic. Whole-run and per-layer timings are reported,
not additional gain gates. No timing window or traffic-model gate is reused.

Usage: lut_pair_assess.py REF.json RUNDIR (outputs JSON; nonzero if no gain).
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics


A, B = '1slabsplit', '1slablutsplit'
PARTS = {'copy': ('copy_in', 'copy_out'), 'slab': ('slab_sl', 'slab_sr', 'slab_hr'),
         'gemm': ('gemm_l', 'gemm_r'), 'layout': ('layout_m2u', 'layout_u2m')}


def reconcile(run):
    rows, sweeps = run['slab_split'], run['sweeps']
    visits = [v for row in rows for v in row['visits']]
    total = run['summary']['seconds_by_part']
    checks = {}
    checks['nonempty_segments'] = bool(rows) and bool(visits)
    checks['finite_nonnegative_timings'] = all(math.isfinite(v['seconds'][k]) and v['seconds'][k] >= 0
                                               for v in visits for names in PARTS.values() for k in names)
    # Check the aggregation as well, so a malformed snapshot cannot reconcile
    # globally while losing visits or misassigning them to a sweep.
    checks['row_aggregation'] = all(row['calls'] == sum(v['calls'] for v in row['visits'])
                                   and all(abs(row['seconds'][k] - sum(v['seconds'][k] for v in row['visits'])) < 1e-6
                                           for names in PARTS.values() for k in names) for row in rows)
    checks['sweep_labels'] = {row['sweep'] for row in rows} == {sw['sweep'] for sw in sweeps}
    for part, names in PARTS.items():
        checks['total_' + part] = abs(sum(v['seconds'][k] for v in visits for k in names) - total[part]) < 1e-6
        checks['sweeps_' + part] = all(abs(sum(v['seconds'][k] for row in rows if row['sweep'] == sw['sweep']
                                                               for v in row['visits'] for k in names)
                                         - sw['gpu'].get(part, 0.0)) < 1e-6 for sw in sweeps)
    checks['products'] = (sum(v['calls'] for v in visits) == run['summary']['products']
                          == sum(row['k'] for row in run['reslog']))
    checks['sweep_products'] = all(sum(row['calls'] for row in rows if row['sweep'] == sw['sweep']) == sw['products']
                                   for sw in sweeps)
    return checks


def layers(run):
    visits = [v for row in run['slab_split'] for v in row['visits']]
    result = {}
    for r in (2, 4, 6):
        selected = [v for v in visits if v['r'] == r and v['calls']]
        result[str(r)] = {'calls': sum(v['calls'] for v in selected)}
        for side, size, present in (('slab_sl', 'SL_size', 'hasL'), ('slab_sr', 'SR_size', 'hasR')):
            active = [v for v in selected if v[present]]
            outputs = sum(v['calls']*v[size] for v in active)
            seconds = sum(v['seconds'][side] for v in active)
            result[str(r)][side] = dict(seconds=seconds, outputs=outputs,
                                       seconds_per_output=seconds/outputs if outputs else None)
            if run['summary']['which'] == B:
                calls = sum(v['calls'] for v in active)
                result[str(r)][side]['call_weighted_utilisation'] = (
                    sum(v['calls']*v['lut_utilisation'][side]['utilisation'] for v in active)/calls
                    if calls else None)
    return result


def run_record(path, run):
    summary = run['summary']
    log = path.with_suffix('.log')
    match = re.search(r'^real ([0-9.]+)', log.read_text(), re.M) if log.exists() else None
    seconds = {name: sum(row['seconds'][name] for row in run['slab_split'])
               for names in PARTS.values() for name in names}
    return dict(slab_seconds=summary['seconds_by_part']['slab'], segments=seconds,
                run_seconds=summary['run_seconds'], wall_seconds=float(match[1]) if match else None,
                upload_seconds=summary['seconds_by_part']['upload'],
                lut_build_seconds=summary['lut_build_seconds'] if summary['which'] == B else 0.0,
                lut_products=summary['lut_products'] if summary['which'] == B else 0,
                layers=layers(run), pool_peak_GiB=summary['pool_peak_GiB'],
                lut_table_peak_bytes=summary.get('lut_table_peak_bytes', 0))


def assess(reference, directory):
    rs = reference['summary']; records, checks, errors = {}, {}, {}
    expected = [(f'warmup_{v}', v) for v in (A, B)]
    expected += [(f'pair{i}_{v}', v) for i in (1, 2, 3) for v in (A, B)]
    for name, version in expected:
        path = directory / (name + '.json')
        try:
            run = json.loads(path.read_text()); s = run['summary']
            visits = [v for row in run['slab_split'] for v in row['visits']]
            c = dict(energy=s['E'] == rs['E'], true_residual=s['true_residual_final'] == rs['true_residual_final'],
                     products=s['products'] == rs['products'] == 3716,
                     trajectory=[(a['E'], a['products']) for a in run['sweeps']]
                                == [(a['E'], a['products']) for a in reference['sweeps']],
                     fixed_input=all(s[k] == rs[k] == value for k, value in
                                     zip(('N', 'nup', 'K', 'D', 'seed'), (56, 28, 0, 2400, 0))),
                     production_path=s['which'] == version and 'H100' in s['device'] and bool(visits)
                                     and all(v['grouped'] for v in visits),
                     timing_comparable=s['timing_comparable'] is True)
            if 'E_rayleigh_final' in rs:
                c['rayleigh'] = s['E_rayleigh_final'] == rs['E_rayleigh_final']
            c.update({'reconcile_' + k: value for k, value in reconcile(run).items()})
            records[name] = run_record(path, run)
            c['positive_timings_and_outputs'] = (records[name]['slab_seconds'] > 0
                and math.isfinite(records[name]['run_seconds']) and records[name]['run_seconds'] > 0
                and all(records[name]['layers'][str(r)][side]['outputs'] > 0
                        for r in (2, 4, 6) for side in ('slab_sl', 'slab_sr')))
            c['wall_time_recorded'] = records[name]['wall_seconds'] is not None and records[name]['wall_seconds'] > 0
            c['lut_memory_recorded'] = version != B or s['lut_table_peak_bytes'] > 0
            checks[name] = c
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            checks[name] = {'complete_valid_run': False}
            errors[name] = f'{type(exc).__name__}: {exc}'
    pairs = []; order_ok = True
    for i in (1, 2, 3):
        order_expected = [B, A] if i == 2 else [A, B]
        try:
            order = json.loads((directory / f'pair{i}.order').read_text())
        except (OSError, ValueError):
            order = None
        order_ok = order_ok and order == order_expected
        a, b = records.get(f'pair{i}_{A}'), records.get(f'pair{i}_{B}')
        if a is None or b is None:
            continue
        same_work = all(a['layers'][str(r)]['calls'] == b['layers'][str(r)]['calls']
                        and a['layers'][str(r)][side]['outputs'] == b['layers'][str(r)][side]['outputs']
                        for r in (2, 4, 6) for side in ('slab_sl', 'slab_sr'))
        checks[f'pair{i}_same_work'] = {'same_layer_calls_and_outputs': same_work}
        drop = (a['slab_seconds'] - b['slab_seconds'])/a['slab_seconds'] if a['slab_seconds'] > 0 else None
        pairs.append(dict(pair=i, order=order, baseline=a, lut=b,
                          slab_drop_seconds=a['slab_seconds'] - b['slab_seconds'], relative_slab_drop=drop))
    drops = [p['relative_slab_drop'] for p in pairs if p['relative_slab_drop'] is not None]
    median = statistics.median(drops) if len(drops) == 3 else None
    criteria = dict(all_eight_runs_match_reference_and_reconcile=all(all(c.values()) for c in checks.values()) and not errors,
                    all_three_pairs_and_prescribed_order=len(pairs) == 3 and order_ok,
                    slab_drops_in_every_pair=len(drops) == 3 and all(drop > 0 for drop in drops),
                    median_paired_relative_drop_gt_1pct=median is not None and median > 0.01)
    return dict(criteria=criteria, passed=all(criteria.values()), median_paired_relative_drop=median,
                checks=checks, errors=errors, pairs=pairs,
                warmups={k: v for k, v in records.items() if k.startswith('warmup_')})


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
