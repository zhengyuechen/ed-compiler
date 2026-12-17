"""Single-writer JSONL checkpoints for the conserved-magnetization FTLM driver."""
import hashlib
import json
import os
from pathlib import Path


def unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate JSON property')
    return row


def stream_origin(run, nup, block):
    """One consecutive range per block, including schedules longer than 64 chains."""
    stride = max(64, max(r for _, r in run['schedule']))
    start = (100000*nup + block + 10000000*run['seed']) * stride
    if not 0 <= block < 100000 or not 0 <= nup < 100 or not 0 <= start <= 2**64-stride:
        raise ValueError('random stream address out of range')
    return start


def validate(row, run):
    """Reject valid JSON with inconsistent payload, even when a checksum was recomputed."""
    for k in ('N', 'nup', 'block', 'mult', 'dim'):
        if type(row.get(k)) is not int or row[k] < int(k in ('N', 'mult')):
            raise ValueError('invalid block dimensions')
    lower = (run['N']+1)//2
    n, dim = row['nup'], row['dim']
    if (not lower <= n <= run['N'] or row['N'] != run['N'] or row['J'] != run['J'] or
            row.get('alpha', 1.) != run['alpha'] or row.get('nosym', False) != run['nosym'] or
            row.get('seed', 0) != run['seed']):
        raise ValueError('inconsistent record metadata')
    disorder = None if 'sigma' not in row else [row['sigma'], row['draw'], row['draw_seed']]
    if disorder != run['disorder'] or digest([row.get('bonds'), row.get('u')]) != run['realization']:
        raise ValueError('inconsistent disorder realization')
    if dim <= run['dense']:
        if len(row.get('eigs', [])) != dim or any(k in row for k in ('alphas', 'betas', 'R', 'NL')):
            raise ValueError('invalid dense spectrum')
    else:
        if row.get('stream_start') != stream_origin(run, n, row['block']):
            raise ValueError('wrong random stream')
        R = [r for m, r in run['schedule'] if m <= n-lower][-1]
        length = min(dim, run['NL'])
        if 'eigs' in row or row.get('R') != R or row.get('NL') != length:
            raise ValueError('inconsistent sampling schedule')
        for k in ('alphas', 'betas'):
            if len(row.get(k, [])) != R or any(len(chain) != length for chain in row[k]):
                raise ValueError('truncated Lanczos chains')


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def identity(args, model, vectors, J, schedule, nosym, disorder):
    # Fingerprint the assembled operator, including changes inside files with the same name.
    bonds = [[int(i), int(j), float(x), float(z)] for (i, j), (x, z) in sorted(model.bonds.items())]
    root = Path(__file__).resolve().parents[2]
    paths = ['bench/ftlm/thermo_run.py', 'bench/ftlm/thermo_records.py', 'src/edc/__init__.py',
             'src/edc/ed/sub.py', 'src/edc/ed/glayout.py', 'src/edc/lattice/clusters.py', 'src/edc/hubbard/sym.py']
    code = digest({p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths})
    files = {k: hashlib.sha256(Path(getattr(args, k)).read_bytes()).hexdigest()
             for k in ('couplings', 'zz', 'bond_scale') if getattr(args, k)}
    disorder = disorder or {}
    return dict(version=2, code=code, inputs=files, precision='fp64',
                realization=digest([disorder.get('bonds'), disorder.get('u')]), kind=args.kind, periods=vectors, N=model.n, J=J, alpha=args.alpha,
                operator=digest([bonds, model.h.tolist()]), nosym=nosym,
                disorder=None if args.disorder is None else [args.disorder, args.draw, args.draw_seed],
                seed=args.seed, schedule=[list(p) for p in schedule], NL=args.NL, dense=args.dense,
                device=args.device, engine=args.engine, layout_min=args.layout_min, real_form=args.real_form)


def encode(record, run):
    validate(record, run)
    row = dict(record, run=run)
    row['sha256'] = digest(row)
    return json.dumps(row, allow_nan=False) + '\n'


def read_records(paths, expected=None):
    """Validate before deduplication. Only post-processing can read legacy-only inputs."""
    paths = list(paths)
    common = expected
    legacy = False
    for path in paths:
        with open(path) as source:
            for index, line in enumerate(source, 1):
                if not line.strip():
                    raise ValueError(f'{path}:{index}: empty checkpoint row')
                loc = f'{path}:{index}'
                if not line.endswith('\n'):
                    raise ValueError(f'{loc}: unterminated checkpoint, recover complete lines into a new --out')
                try:
                    row = json.loads(line, object_pairs_hook=unique)
                except ValueError as error:
                    raise ValueError(f'{loc}: invalid JSON checkpoint, preserve the file and recover complete lines') from error
                if not isinstance(row, dict):
                    raise ValueError(f'{loc}: expected a record')
                if 'run' in row or 'sha256' in row:
                    run = row.get('run')
                    if not isinstance(run, dict) or run.get('version') != 2:
                        raise ValueError(f'{loc}: unknown FTLM record format')
                    if row.get('sha256') != digest({k: v for k, v in row.items() if k != 'sha256'}):
                        raise ValueError(f'{loc}: FTLM checksum mismatch')
                elif expected is not None:
                    raise ValueError(f'{loc}: legacy FTLM output cannot be resumed safely, use a fresh --out')
                else:
                    legacy = True
                    digest(row)
                    # Old files omit periods, some bonds and solver settings. Preserve legacy-only reads.
                    run = {key: row.get(key, default) for key, default in
                           [('N', None), ('J', None), ('alpha', 1.), ('seed', 0), ('nosym', False),
                            ('sigma', None), ('draw', None), ('draw_seed', None), ('bond_scale', None),
                            ('couplings_file', None), ('couplings_n', None)]}
                if common is None:
                    common = run
                if common != run:
                    diff = sorted(k for k in set(common) | set(run) if common.get(k) != run.get(k))
                    raise ValueError(f'{loc}: incompatible FTLM run ({", ".join(diff)}), use separate files per run')
                if legacy and len(paths) != 1:
                    raise ValueError('incompatible FTLM run: cannot authenticate legacy shards')
                if not legacy:
                    validate(row, run)
                yield row, os.fspath(path)
