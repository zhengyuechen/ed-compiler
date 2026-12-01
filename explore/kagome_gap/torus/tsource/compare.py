#!/usr/bin/env python3
"""Read measurement/recovery JSON rows; print Markdown and machine-readable JSON."""
import json
from pathlib import Path
import sys


def main():
    files = [x for x in sys.argv[1:] if not x.startswith('out=')]
    options = dict(x.split('=', 1) for x in sys.argv[1:] if x.startswith('out='))
    if len(files) < 2:
        raise SystemExit('usage: compare.py RESULT.json RESULT.json [...] [out=table.json]')
    rows = []
    for filename in files:
        data = json.loads(Path(filename).read_text())
        row = data.get('row', data.get('regression', {}).get('row'))
        if row is None:
            raise ValueError(f'{filename}: no comparison row ({data.get("status", "unknown")})')
        rows.append(dict(row, file=filename))
    columns = ['torus', 'N', 'E_s', 'singlet_degeneracy', 'gap', 'triplet_degeneracy',
               'norm2', 'momentum', 'region', 'R_L', 'w_min', 'w_krylov_difference', 'coverage', 'status']
    print('| '+' | '.join(columns)+' |')
    print('| '+' | '.join(['---']*len(columns))+' |')
    def fmt(value):
        if value is None:
            return 'unavailable'
        if isinstance(value, float):
            return f'{value:.12g}'
        return str(value).replace('|', '\\|').replace('\n', ' ')
    for row in rows:
        print('| '+' | '.join(fmt(row.get(k)) for k in columns)+' |')
    print(json.dumps(rows, indent=2, allow_nan=False))
    if 'out' in options:
        path = Path(options['out']); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
