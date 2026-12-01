#!/usr/bin/env python3
"""Compare full/save and cached-state measurements (JSON only, standard library)."""
import json
import math
from pathlib import Path
import sys

TOL = 1e-12
MISSING = object()


def field(data, *path):
    for key in path:
        if data is None:
            return None
        if not isinstance(data, dict) or key not in data:
            return MISSING
        data = data[key]
    return data


def per_state(data, *path):
    states = field(data, 'source', 'per_state')
    if not isinstance(states, list) or not states:
        return MISSING
    return [field(state, *path) for state in states]


def momenta(weights):
    """Match momentum coordinates, including all zero weights, independent of order."""
    if not isinstance(weights, list):
        return MISSING
    result = {}
    for entry in weights:
        if not isinstance(entry, dict) or not isinstance(entry.get('k'), list):
            return MISSING
        key = ','.join(map(str, entry['k']))
        if key in result:
            return MISSING
        result[key] = field(entry, 'weight')
    return result


def compare(name, full, reuse, exact=False, absolute_scale=False):
    errors = []; maximum = 0.; absolute = 0.; count = 0

    def walk(a, b, path):
        nonlocal maximum, absolute, count
        if a is MISSING or b is MISSING:
            errors.append(path+': missing or malformed quantity'); return
        if a is None or b is None:
            if a is not None or b is not None:
                errors.append(path+': null mismatch')
            return
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                errors.append(path+': keys differ')
            for key in a.keys() & b.keys():
                walk(a[key], b[key], path+'.'+str(key))
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                errors.append(path+': lengths differ')
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f'{path}[{i}]')
        elif (type(a) in (int, float) and type(b) in (int, float)):
            if not math.isfinite(a) or not math.isfinite(b):
                errors.append(path+': nonfinite value'); return
            diff = abs(b-a)
            scaled = diff if exact or absolute_scale or abs(a) < 1e-300 else diff/abs(a)
            if not math.isfinite(diff) or not math.isfinite(scaled):
                errors.append(path+': nonfinite difference'); return
            maximum = max(maximum, scaled); absolute = max(absolute, diff); count += 1
            if (exact and a != b) or (not exact and scaled > TOL):
                errors.append(f'{path}: difference {scaled:.6g}')
        elif type(a) is not type(b) or a != b:
            errors.append(path+': values differ')

    walk(full, reuse, name)
    result = dict(name=name, passed=not errors, max_difference=maximum,
                  max_absolute_difference=absolute, numeric_values=count,
                  tolerance=0 if exact else TOL, errors=errors)
    print(f'{"PASS" if result["passed"] else "FAIL"} {name}: max difference={maximum:.6g}, '
          f'max absolute={absolute:.6g} ({count} numeric values)')
    for error in errors:
        print('  '+error)
    return result


def timing_table(full, reuse):
    times = [data.get('timing', {}) for data in (full, reuse)]
    memories = [data.get('gpu_memory', {}) for data in (full, reuse)]
    phases = list(dict.fromkeys(key for timing in times for key in timing))
    rows = []
    for phase in phases:
        row = dict(phase=phase)
        for tag, timing, memory in zip(('full', 'reuse'), times, memories):
            row[tag] = dict(seconds=timing.get(phase, 0.),
                            in_use_peak=memory.get(phase, {}).get('in_use_peak'),
                            reserved_peak=memory.get(phase, {}).get('reserved_peak'))
        rows.append(row)
    total = dict(phase='total (sum phases; memory = max phase peak)')
    for tag, timing, memory in zip(('full', 'reuse'), times, memories):
        total[tag] = dict(seconds=sum(timing.values()), **{
            key: max((phase[key] for phase in memory.values() if key in phase), default=None)
            for key in ('in_use_peak', 'reserved_peak')})
    rows.append(total)
    print('\n| phase | full seconds | reuse seconds | full CuPy in-use / reserved peak (bytes) | reuse CuPy in-use / reserved peak (bytes) |')
    print('| --- | ---: | ---: | ---: | ---: |')
    def memory_text(record):
        return ' / '.join(str(record[key]) if record[key] is not None else 'n/a'
                          for key in ('in_use_peak', 'reserved_peak'))
    for row in rows:
        a, b = row['full'], row['reuse']
        print(f'| {row["phase"]} | {a["seconds"]:.6f} | {b["seconds"]:.6f} | '
              f'{memory_text(a)} | {memory_text(b)} |')
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3) or (len(argv) == 3 and not argv[2].startswith('out=')):
        raise SystemExit('usage: check_reuse.py FULL.json REUSE.json [out=reuse_check.json]')
    full, reuse = [json.loads(Path(filename).read_text()) for filename in argv[:2]]
    checks = []

    def check(name, getter, exact=False, absolute_scale=False):
        checks.append(compare(name, getter(full), getter(reuse), exact, absolute_scale))

    check('same torus', lambda d: {k: field(d, 'torus', k) for k in ('T1', 'T2', 'N')}, True)
    check('same rule', lambda d: field(d, 'rule', 'sha256'), True)
    check('same source status', lambda d: field(d, 'status'), True)
    for quantity in ('R', 'w'):
        for component in ('mixture', 'range', 'per_state'):
            check(quantity+'.'+component, lambda d, q=quantity, c=component: field(d, q, c))
    check('w.krylov.mixture', lambda d: field(d, 'w', 'krylov', 'mixture'))
    for quantity in ('norm2', 'norm_over_B'):
        check('source.mixture.'+quantity, lambda d, q=quantity: field(d, 'source', 'mixture', q))
        check('source.per_state.'+quantity, lambda d, q=quantity: per_state(d, q))
    check('singlet.S2', lambda d: field(d, 'singlet', 'S2'), absolute_scale=True)   # values ~1e-17: absolute
    check('triplet.S2', lambda d: field(d, 'triplet_reference', 'S2'))
    check('source.mixture.S2', lambda d: field(d, 'source', 'mixture', 'S2'))
    check('source.per_state.S2', lambda d: per_state(d, 'S2'))
    # These keys are absent for zero sources and in older files; compare their
    # presence as well as values whenever either run reports them.
    for quantity in ('original_S2', 'partner_S2'):
        def spin_components(d, q=quantity):
            states = field(d, 'source', 'per_state')
            return [{q: state[q]} if q in state else {} for state in states] if isinstance(states, list) else MISSING
        check('source.per_state.'+quantity, spin_components)
    check('singlet.momentum_weights', lambda d: momenta(field(d, 'singlet', 'momentum_weights')))
    check('source.mixture.momentum_weights', lambda d: momenta(field(d, 'source', 'mixture', 'momentum_weights')))
    def source_momenta(d):
        weights = per_state(d, 'momentum_weights')
        return [momenta(w) for w in weights] if isinstance(weights, list) else MISSING
    check('source.per_state.momentum_weights', source_momenta)
    check('E_s', lambda d: field(d, 'singlet', 'E_s'))
    check('E_t', lambda d: field(d, 'triplet_reference', 'E_t'))
    check('gap', lambda d: field(d, 'triplet_reference', 'gap'))
    check('singlet degeneracy', lambda d: field(d, 'singlet', 'degeneracy'), True)
    check('triplet degeneracy', lambda d: field(d, 'triplet_reference', 'degeneracy'), True)
    timing = timing_table(full, reuse)
    passed = all(check['passed'] for check in checks)
    report = dict(passed=passed, full=argv[0], reuse=argv[1], tolerance=TOL,
                  difference='relative to full; absolute when abs(full) < 1e-300; degeneracies exact',
                  checks=checks, timing=timing)
    if len(argv) == 3:
        path = Path(argv[2].split('=', 1)[1]); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('\n'+('PASS' if passed else 'FAIL')+' reuse comparison')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
