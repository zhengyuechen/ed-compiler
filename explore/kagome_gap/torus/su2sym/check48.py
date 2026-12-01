#!/usr/bin/env python3
"""the cluster only: compare native results against archived decimal references.

check48.py refs.json state.pkl [...] [device=gpu] [out=check48.json]
refs is {"500": {"T": "...", "E_plus": "..."}, ...}; basename keys
also work. Strings preserve significant trailing zeros. A quantity may instead
be {"value":"...", "atol":"..."}, to explicitly document archive uncertainty.
Without atol, half the last given decimal unit is the strict tolerance (no
silent numerical floor). Failures at the last digits remain visible.
"""
from decimal import Decimal
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import edc_su2_sym as native


def main():
    args = sys.argv[1:]
    kw = dict(a.split('=', 1) for a in args if '=' in a)
    paths = [a for a in args if '=' not in a]
    if len(paths) < 2 or set(kw)-{'device', 'out'}:
        raise SystemExit(__doc__)
    with open(paths[0]) as f:
        refs = json.load(f, parse_float=Decimal, parse_int=Decimal)
    records = []; failed = False; first_failure = None
    for path in paths[1:]:
        with open(path, 'rb') as f:
            S = pickle.load(f)
        assert 3*S['c']*S['L'] == 48, 'check48 requires 48 sites'
        ref = refs.get(Path(path).name, refs.get(str(S['D'])))
        if not ref:
            raise ValueError(f'no reference quantities for {path} / D={S["D"]}')
        rec = native.measure(S, device=kw.get('device', 'gpu')); rec['file'] = str(path)
        records.append(rec); failed |= not rec['all_checks_pass']; comparisons = {}
        for name, spec in ref.items():
            if isinstance(spec, dict):
                target = Decimal(str(spec['value'])); tol = Decimal(str(spec['atol'])) if 'atol' in spec else Decimal('0.5')*Decimal(10)**target.as_tuple().exponent
            else:
                target = Decimal(str(spec)); tol = Decimal('0.5')*Decimal(10)**target.as_tuple().exponent
            if name in ('T', 'P', 'PT'):
                actual = rec['expect'][name]
            elif name in ('E', 'H'):
                actual = rec['H_zipper']
            else:
                actual = rec[name]
            diff = Decimal(str(actual))-target if actual is not None else None
            ok = diff is not None and abs(diff) <= tol
            comparisons[name] = dict(actual=actual, reference=str(target), difference=str(diff), tolerance=str(tol), **{'pass': ok})
            print(f'{"PASS" if ok else "FAIL"} {Path(path).name} {name}: actual={actual!r} reference={target} difference={diff} tolerance={tol}', flush=True)
            if not ok and first_failure is None:
                first_failure = f'{path}: {name}'
            failed |= not ok
        rec['archive_comparisons'] = comparisons
        print('FULL_PRECISION '+repr(rec), flush=True)
        with open(kw.get('out', 'check48.json'), 'w') as f:
            json.dump(records, f, indent=2, allow_nan=False)
    print(f'{"FAIL" if failed else "PASS"} check48; first differing quantity: {first_failure}', flush=True)
    return int(failed)


if __name__ == '__main__':
    try:
        result = main()
    except Exception as exc:
        print(f'FAIL check48 first differing quantity or execution error: {exc!r}', flush=True)
        raise
    sys.exit(result)
