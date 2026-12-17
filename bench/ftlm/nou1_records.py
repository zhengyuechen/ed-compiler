"""Integrity checks for field-dependent block runs and their exported shards."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def identity(args, meta, combos, bonds, nblocks, kernel):
    # Include the physical bond directions and the code interpreting their phases.
    settings = {k: v for k, v in vars(args).items()
                if k not in ('out', 'blocks', 'blocks_out', 'largest', 'list_blocks',
                             'bench', 'bench_only', 'hz', 'lzpm', 'vectors')}
    code = [hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (Path(__file__).with_name('nou1_ftlm.py'), kernel)]
    return dict(format='field-blocks-v1', settings=settings, model=meta, nblocks=nblocks,
                fields=[list(c) for c in combos], code=code,
                operator=digest([meta, bonds, combos]))


def check_paths(outputs, checkpoint):
    paths = outputs + ([checkpoint] if checkpoint else [])
    seen = set()
    for p in paths:
        key = os.path.realpath(p)
        if os.path.exists(p):
            st = os.stat(p)
            key = st.st_dev, st.st_ino
        if key in seen:
            raise ValueError('output paths collide, use a distinct path per field and checkpoint')
        seen.add(key)


def seal(data):
    return dict(data, sha256=digest(data))


def validate(row):
    if not isinstance(row, dict) or 'run' not in row or row['run'].get('format') != 'field-blocks-v1':
        raise ValueError('unverified legacy block file, start a fresh run')
    if row.get('sha256') != digest({k: v for k, v in row.items() if k != 'sha256'}):
        raise ValueError('field-block checksum mismatch')
    if [row['hz'], row['lzpm']] not in row['run']['fields']:
        raise ValueError('field outside the declared grid')


def check_group(run, info, vectors, lz):
    b = info['block']
    if not 0 <= b < run['nblocks'] or info['mult'] < 1 or info['levels'] < 0:
        raise ValueError('invalid block metadata')
    cfg = run['settings']
    if any(v['block'] != b or v['mult'] != info['mult'] for v in vectors):
        raise ValueError('wrong block or multiplicity')
    if cfg['dense']:
        if len(vectors) != 1 or any(len(vectors[0][k]) != info['levels'] for k in ('eigs', 'm1', 'm2')):
            raise ValueError('invalid dense block')
        return
    R = max(cfg['R'] * (info['mult'] if cfg['R_mult'] else 1), cfg['R_min'])
    groups = {None: info['levels']}
    if cfg['stratify_m'] and not (cfg['u1_ref'] and lz == 0):
        groups = {n: d for n, d in enumerate(info['levels_n']) if d}
    expected = {(n, i) for n in groups for i in range(R)}
    for v in vectors:
        n = v.get('nsel')
        key = (n, v['r'])
        if key not in expected or v['Rg'] != R or v['Dg'] != groups[n]:
            raise ValueError('unexpected or duplicate chain')
        expected.remove(key)
        if not v['theta'] or any(len(v[k]) != len(v['theta']) for k in ('w', 'aM', 'aM2')):
            raise ValueError('invalid spectral arrays')
    if expected:
        raise ValueError('missing chains')


def checkpoint(path, run):
    if not path:
        return None, {}
    done = {}
    f = open(path, 'a+', encoding='utf8')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        for line in f:
            if not line.endswith('\n'):
                raise ValueError('unterminated field block, recover to a fresh path')
            row = json.loads(line)
            validate(row)
            if row['run'] != run:
                raise ValueError('incompatible field-block run')
            key = row['block'], row['hz'], row['lzpm']
            if key in done or row['info']['block'] != key[0]:
                raise ValueError('duplicate or misplaced field block')
            check_group(run, row['info'], row['vectors'], key[2])
            done[key] = row
    except BaseException:
        f.close()
        raise
    return f, done


def append(f, run, info, vectors, hz, lz):
    check_group(run, info, vectors, lz)
    row = seal(dict(run=run, block=info['block'], hz=hz, lzpm=lz, info=info, vectors=vectors))
    f.write(json.dumps(row, allow_nan=False) + '\n')
    f.flush()
    os.fsync(f.fileno())


def export(path, data):
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, mode='w', delete=False) as tmp:
        try:
            json.dump(data, tmp, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def merge(recs):
    """Preserve partial status. Each input must cover disjoint complete blocks."""
    recs = list(recs)
    if not recs:
        raise ValueError('no shards')
    first = recs[0]
    seen, blocks, vectors = set(), [], []
    for rec in recs:
        validate(rec)
        run = rec['run']
        if any(rec[k] != first[k] for k in ('run', 'hz', 'lzpm', 'kind')):
            raise ValueError('incompatible field-block shards')
        cfg = run['settings']
        kind = 'dense' if cfg['dense'] else 'ftlm'
        fields = dict(run['model'], kind=kind, nblocks=run['nblocks'])
        if kind == 'ftlm':
            fields.update({k: cfg[k] for k in ('seed', 'R', 'NL', 'R_mult', 'R_min', 'u1_ref', 'stratify_m')})
        if any(rec[k] != v for k, v in fields.items()):
            raise ValueError('metadata does not match run')
        key = 'blocks_data' if kind == 'dense' else 'vectors_data'
        by_block = {}
        for v in rec[key]:
            by_block.setdefault(v['block'], []).append(v)
        for info in rec['blocks']:
            b = info['block']
            if b in seen:
                raise ValueError('duplicate field block')
            seen.add(b)
            group = by_block.pop(b, [])
            check_group(run, info, group, rec['lzpm'])
            blocks.append(info)
            vectors.extend(group)
        if by_block:
            raise ValueError('orphan vectors')
    out = dict(first, blocks=blocks, complete=len(seen) == first['nblocks'])
    out[key] = vectors
    if out['complete'] and sum(b['mult'] * b['levels'] for b in blocks) != out['D']:
        raise ValueError('block dimensions do not exhaust the trace')
    out.pop('sha256')
    out.pop('seconds', None)
    return seal(out)
