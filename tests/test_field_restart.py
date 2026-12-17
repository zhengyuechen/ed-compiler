"""Production field-block checkpoints, explicit recovery and disjoint shard joins."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ft = Path(__file__).resolve().parents[1] / 'bench' / 'ftlm'
sys.path.insert(0, str(ft))
from nou1_post import merge
from nou1_records import seal
from recover_checkpoint import recover


def refuses(fn, *args):
    try:
        fn(*args)
    except (FileExistsError, ValueError, BlockingIOError) as ex:
        print('rejected', str(ex)[:90])
    else:
        raise AssertionError('unexpected success')


def run(name, *extra, error=None):
    out = d / (name + '.json')
    path = d / 'check'
    before = path.read_bytes() if path.exists() else None
    p = subprocess.run([sys.executable, str(ft / 'nou1_ftlm.py'), '3,0,0,3', '--sym', 'all',
                        '--device', device, '--R', '2', '--NL', '10', '--blocks', '0',
                        '--out', str(out), '--blocks-out', str(path), *map(str, extra)],
                       text=True, capture_output=True)
    if error:
        assert p.returncode != 0 and error in p.stderr, p.stderr
        assert path.read_bytes() == before
        print('refused', extra, error)
        return
    assert not p.returncode, p.stderr
    return json.loads(out.read_text())


device = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    path = d / 'check'
    first = run('a')
    prefix = path.read_bytes()
    assert run('copy')['vectors_data'] == first['vectors_data'] and path.read_bytes() == prefix
    for k, v in [('seed', 2), ('R', 3), ('NL', 9), ('hz', 1), ('alpha', 0.6), ('lzpm', 0.2)]:
        run('bad', '--' + k, v, error='incompatible field-block')
    run('bad', '--out', path, error='paths collide')
    run('bad', '--hz', '0,1', '--out', d / 'x{lzpm}', error='paths collide')
    second = run('b', '--blocks', '1')
    assert len(merge([first, second])['blocks']) == 2
    refuses(merge, [first, first])
    refuses(merge, [first, dict(second, seed=5)])
    damaged = dict(second)
    damaged.pop('sha256')
    damaged['vectors_data'] = []
    refuses(merge, [first, seal(damaged)])
    full = path.read_bytes()
    path.write_bytes(full[:-8])
    run('bad', error='unterminated')
    assert recover(path, d / 'fixed')['verified_records'] == 1
    assert (d / 'fixed').read_bytes() == prefix
    refuses(recover, path, d / 'fixed')
    path.write_bytes(prefix + prefix)
    run('bad', error='duplicate')
    refuses(recover, path, d / 'dupes')
    path.write_bytes(prefix + b'{oops}\n' + prefix)
    refuses(recover, path, d / 'badfile')
    for flags in [('--dense',), ('--u1-ref',), ('--stratify-m', '--lzpm', '0.2')]:
        path.unlink()
        row = run('more', *flags)
        assert len(merge([row])['blocks']) == 1
        run('reuse', *flags)
print('test_field_restart: ok', device)
