#!/usr/bin/env python3
"""Usage: lut_repeat_assess.py RUN.json REF.json [budgets=0.25,0.5,1,2,4,8]

Readable output precedes a single JSON object on stdout's last line. Nonzero
exit means reference mismatch, invalid probe records or key/hash violations.
Products here are constructed local solves, not the Krylov matvec count in
summary.products. GB = 10**9 bytes; L/R each get their own full stated budget
(twice that budget together). Oversize entries bypass the LRU without eviction.
Only combined L+R build time was measured: joint savings are exact; side and
combined independent-cache savings are bounds, never byte-weighted estimates.
"""
import argparse
from collections import Counter, OrderedDict, defaultdict
import json
import math
from pathlib import Path


MODES = ('joint', 'L', 'R')


def layout(row, mode, identity='key'):
    return (row[identity + '_L'], row[identity + '_R']) if mode == 'joint' else row[identity + '_' + mode]


def nbytes(row, mode):
    return row['bytes_L'] + row['bytes_R'] if mode == 'joint' else row['bytes_' + mode]


RANK = {}


def sweep_of(row):
    s = row.get('solve_sweep', row['sweep'])
    return RANK.get(s, s)                                    # Rec.sweep_no counts two per schedule row: rank them 1..n


class Cache:
    def __init__(self, budget=None):
        self.budget = budget; self.used = 0; self.entries = OrderedDict()

    def access(self, key, size):
        if key in self.entries:
            self.entries.move_to_end(key); return True
        if self.budget is None or size <= self.budget:
            while self.budget is not None and self.used + size > self.budget:
                _, old = self.entries.popitem(last=False); self.used -= old
            self.entries[key] = size; self.used += size
        return False


def cache_hits(records, budget=None, identity='key'):
    caches = {mode: Cache(budget) for mode in MODES}
    return [{mode: caches[mode].access(layout(row, mode, identity), nbytes(row, mode))
             if mode == 'joint' or row['has' + mode] else False for mode in MODES} for row in records]


def metrics(records, hits):
    result = {}
    for mode in MODES:
        selected = [(row, hit) for row, hit in zip(records, hits) if mode == 'joint' or row['has' + mode]]
        matched = [row for row, hit in selected if hit[mode]]
        upper = sum(row['build_seconds'] for row in matched)
        lower = sum(row['build_seconds'] for row in matched
                    if mode == 'joint' or not row['has' + ('R' if mode == 'L' else 'L')])
        result[mode] = dict(products=len(selected), hits=len(matched),
                            hit_rate=len(matched)/len(selected) if selected else None,
                            saved_build_seconds_lower=lower, saved_build_seconds_upper=upper)
        if mode == 'joint':
            result[mode]['saved_build_seconds'] = upper
    lower = upper = 0.0
    for row, hit in zip(records, hits):
        active = [hit[side] for side in ('L', 'R') if row['has' + side]]
        if active and all(active):
            lower += row['build_seconds']
        if any(active):
            upper += row['build_seconds']
    result['independent_sides'] = dict(saved_build_seconds_lower=lower, saved_build_seconds_upper=upper)
    return result


def key_validity(records, side):
    by_key, by_hash = defaultdict(Counter), defaultdict(Counter)
    for row in records:
        if row['has' + side]:
            key, digest = row['key_' + side], row['hash_' + side]
            by_key[key][digest] += 1; by_hash[digest][key] += 1
    def different_pairs(groups):
        return sum((sum(g.values())**2 - sum(n*n for n in g.values()))//2 for g in groups.values())
    return dict(present_products=sum(sum(g.values()) for g in by_key.values()), distinct_keys=len(by_key),
                distinct_hashes=len(by_hash), equal_key_different_hash_pairs=different_pairs(by_key),
                equal_hash_different_key_pairs=different_pairs(by_hash))


def record_checks(run, records):
    summary = run['summary']
    return dict(nonempty=bool(records), indices=[r['index'] for r in records] == list(range(len(records))),
                product_count=len(records) == summary['lut_products'],
                timings=all(math.isfinite(r[k]) and r[k] >= 0 for r in records for k in ('build_seconds', 'probe_seconds')),
                side_fields=all((isinstance(r['key_' + s], str) and isinstance(r['hash_' + s], str)
                                 and r['bytes_' + s] > 0) if r['has' + s] else
                                (r['key_' + s] is None and r['hash_' + s] is None and r['bytes_' + s] == 0)
                                for r in records for s in ('L', 'R')),
                build_seconds=math.isclose(sum(r['build_seconds'] for r in records), summary['lut_build_seconds'], rel_tol=1e-12, abs_tol=1e-9),
                probe_seconds=math.isclose(sum(r['probe_seconds'] for r in records), summary['lut_probe_seconds'], rel_tol=1e-12, abs_tol=1e-9))


def assess(run, reference, budgets):
    records = run['lut_probe']; summary, ref = run['summary'], reference['summary']
    RANK.clear(); RANK.update({s: i+1 for i, s in enumerate(sorted({r['solve_sweep'] for r in records if r.get('solve_sweep') is not None}))})
    sanity = {k: summary[k] == ref[k] for k in ('E', 'true_residual_final', 'products')}
    sanity['trajectory'] = ([(s['E'], s['products']) for s in run['sweeps']]
                            == [(s['E'], s['products']) for s in reference['sweeps']])
    validity = {side: key_validity(records, side) for side in ('L', 'R')}
    checks = record_checks(run, records)
    unbounded = cache_hits(records)
    exact_hits = cache_hits(records, identity='hash')
    # Keep all candidates at a move label, including repeated solves/retries.
    earlier = defaultdict(lambda: defaultdict(lambda: {mode: set() for mode in MODES}))
    previous_hits = []
    for row in records:
        sw = sweep_of(row); move = (row['dir'], row['r'])
        prior = earlier.get(sw - 1, {}).get(move) if sw else None
        previous_hits.append({mode: bool(prior is not None and move[0] is not None and layout(row, mode) in prior[mode])
                              and (mode == 'joint' or row['has' + mode]) for mode in MODES})
        if sw:
            for mode in MODES:
                if mode == 'joint' or row['has' + mode]:
                    earlier[sw][move][mode].add(layout(row, mode))
    sweeps = []; schedule = {s['sweep']: s['D'] for s in run['sweeps']}
    initial_indices = [i for i, r in enumerate(records) if r['index'] == 0 and r['sweep'] in (None, 0)]
    initial_set = set(initial_indices)
    for sw in sorted(schedule):
        indices = [i for i, row in enumerate(records) if i not in initial_set and sweep_of(row) == sw]
        selected = [records[i] for i in indices]
        moves_D = sorted({row['D'] for row in selected if row['D'] is not None})
        sweeps.append(dict(sweep=sw, D=schedule[sw], move_D=moves_D, products=len(selected),
                           saturated=bool(selected) and schedule[sw] == summary['D'] and moves_D == [schedule.get(sw - 1)],
                           build_seconds=sum(r['build_seconds'] for r in selected),
                           distinct_joint_layouts=len({layout(r, 'joint') for r in selected}),
                           distinct_joint_tables=len({layout(r, 'joint', 'hash') for r in selected}),
                           exact_table_unbounded=metrics(selected, [exact_hits[i] for i in indices]),
                           unbounded=metrics(selected, [unbounded[i] for i in indices]),
                           previous_sweep_same_move=metrics(selected, [previous_hits[i] for i in indices])))
    assigned = len(initial_indices) + sum(s['products'] for s in sweeps)
    checks['sweep_coverage'] = assigned == len(records)
    initial = [records[i] for i in initial_indices]
    whole = dict(products=len(records), distinct_joint_layouts=len({layout(r, 'joint') for r in records}),
                 distinct_joint_tables=len({layout(r, 'joint', 'hash') for r in records}),
                 exact_table_unbounded=metrics(records, exact_hits),
                 build_seconds=sum(r['build_seconds'] for r in records), probe_seconds=sum(r['probe_seconds'] for r in records),
                 unbounded=metrics(records, unbounded),
                 largest_entry_bytes={mode: max((nbytes(r, mode) for r in records), default=0) for mode in MODES})
    whole['lru'] = [dict(budget_GB=b, budget_bytes=int(b*10**9),
                         **metrics(records, cache_hits(records, int(b*10**9)))) for b in budgets]
    return dict(passed=all(sanity.values()) and all(checks.values())
                and all(v['equal_key_different_hash_pairs'] == 0 for v in validity.values()),
                sanity=sanity, probe_checks=checks, key_validity=validity,
                pre_move=dict(label='Product 0 before first move; included in totals and cache history',
                              products=len(initial), records=initial, build_seconds=sum(r['build_seconds'] for r in initial)),
                sweeps=sweeps, whole_run=whole,
                conventions=dict(GB_bytes=10**9, side_budget='Each side has the full budget; combined capacity is twice the budget.',
                                 savings='Joint exact; side bounds use the combined L+R timer. Independent lower: all present sides hit; upper: any hit.',
                                 oversize='Bypass without eviction', sweep_grouping='solve_sweep when present, otherwise raw move sweep; Product 0 separate'))


def hit_text(m):
    return ' '.join(f'{mode}={m[mode]["hits"]}/{m[mode]["products"]}' for mode in MODES)


def rate_text(m):
    return ' '.join(f'{mode}={m[mode]["hit_rate"]:.2%}' if m[mode]['hit_rate'] is not None else f'{mode}=n/a' for mode in MODES)


def savings_text(m):
    side = m['independent_sides']
    bounds = ' '.join(f'{s}=[{m[s]["saved_build_seconds_lower"]:.6f}, {m[s]["saved_build_seconds_upper"]:.6f}]s' for s in ('L', 'R'))
    return (f'joint saved={m["joint"]["saved_build_seconds"]:.6f}s; {bounds}; independent sides saved='
            f'[{side["saved_build_seconds_lower"]:.6f}, {side["saved_build_seconds_upper"]:.6f}]s')


def print_report(report):
    print('Reference reproduction: ' + ('PASS' if all(report['sanity'].values()) else 'FAIL')
          + ' ' + json.dumps(report['sanity']))
    print('Probe records: ' + ('PASS' if all(report['probe_checks'].values()) else 'FAIL')
          + ' ' + json.dumps(report['probe_checks']))
    for side, v in report['key_validity'].items():
        print(f'{side} key validity: {"PASS" if v["equal_key_different_hash_pairs"] == 0 else "FAIL"}; '
              f'equal-key/different-hash pairs={v["equal_key_different_hash_pairs"]}; '
              f'equal-hash/different-key pairs={v["equal_hash_different_key_pairs"]}')
    print('Products below mean local solves; reference products mean Krylov matvecs. Side hit rates exclude absent sides.')
    print('Joint savings use the measured timer. Separate-side savings are bounds because L/R were not timed separately.')
    p = report['pre_move']
    print(f'Product 0 before first move: Products={p["products"]}, build={p["build_seconds"]:.6f}s; included in cache history.')
    for s in report['sweeps']:
        print(f'Sweep {s["sweep"]} D={s["D"]} move_D={s["move_D"]}{" SATURATED" if s["saturated"] else ""}: '
              f'Products={s["products"]}, distinct joint={s["distinct_joint_layouts"]}, build={s["build_seconds"]:.6f}s')
        print('  unbounded HITS: ' + hit_text(s['unbounded']) + '; ' + savings_text(s['unbounded']))
        print(f'  exact tables: distinct joint={s["distinct_joint_tables"]}; unbounded HITS: ' + hit_text(s['exact_table_unbounded']))
        print('  previous sweep same (dir,r) HITS: ' + hit_text(s['previous_sweep_same_move'])
              + '; ' + savings_text(s['previous_sweep_same_move']))
    w = report['whole_run']
    print(f'Whole run: Products={w["products"]}, distinct joint={w["distinct_joint_layouts"]}, '
          f'build={w["build_seconds"]:.6f}s, probe={w["probe_seconds"]:.6f}s')
    print('Unbounded HITS: ' + hit_text(w['unbounded']) + '; rates ' + rate_text(w['unbounded']) + '; ' + savings_text(w['unbounded']))
    print(f'Exact tables: distinct joint={w["distinct_joint_tables"]}; unbounded HITS: '
          + hit_text(w['exact_table_unbounded']) + '; rates ' + rate_text(w['exact_table_unbounded']))
    print('Largest entries (table bytes only): ' + json.dumps(w['largest_entry_bytes']))
    print('GB=10**9 bytes; each independent side cache gets the full budget; oversize entries bypass without eviction.')
    for row in w['lru']:
        print(f'LRU {row["budget_GB"]:g} GB: HITS {hit_text(row)}; rates {rate_text(row)}; {savings_text(row)}')
    print('Assessment: ' + ('PASS' if report['passed'] else 'FAIL'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('budgets', nargs='?', default='budgets=0.25,0.5,1,2,4,8')
    args = parser.parse_args()
    try:
        budgets = [float(b) for b in args.budgets.removeprefix('budgets=').split(',')]
        if not budgets or any(not math.isfinite(b) or b < 0 for b in budgets):
            raise ValueError('budgets must be finite nonnegative GB')
    except ValueError as exc:
        parser.error(str(exc))
    report = assess(json.loads(args.run.read_text()), json.loads(args.reference.read_text()), budgets)
    print_report(report)
    print(json.dumps(report, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
