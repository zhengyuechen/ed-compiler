"""Recover the verified newline-terminated prefix of an FTLM file to a new path."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile

if __package__:
    from . import nou1_records
    from .thermo_records import read_records
else:
    import nou1_records
    from thermo_records import read_records


def recover(source, target):
    # A newline commits a block. An interrupted final write cannot be assumed complete,
    # even if the fragment happens to be a JSON value. Never edit the source or overwrite.
    target = Path(target)
    with open(source, 'rb') as inp, tempfile.TemporaryDirectory(dir=target.parent) as d:
        fcntl.flock(inp, fcntl.LOCK_SH | fcntl.LOCK_NB)
        path = Path(d) / 'verified'
        lost, count = 0, 0
        with path.open('xb') as out:
            for line in inp:
                if not line.endswith(b'\n'):
                    lost = len(line)
                    break
                if not line.strip():
                    raise ValueError('empty checkpoint row')
                if not count:
                    first = json.loads(line)
                out.write(line)
                count += 1
            out.flush()
            os.fsync(out.fileno())
        if not count:
            raise ValueError('no complete rows, restart in a fresh file')
        run = first.get('run')
        if not isinstance(run, dict):
            raise ValueError('cannot authenticate legacy checkpoints')
        if run.get('format') == 'field-blocks-v1':
            f, done = nou1_records.checkpoint(path, run)
            f.close()
        else:
            done = set()
            for row, _ in read_records([path], expected=run):
                key = row['nup'], row['block']
                if key in done:
                    raise ValueError('duplicate checkpoint block')
                done.add(key)
        if len(done) != count:
            raise ValueError('not all checkpoint rows could be verified')
        os.link(path, target)
    return dict(verified_records=count, discarded_tail_bytes=lost)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('target')
    args = parser.parse_args()
    print(json.dumps(recover(args.source, args.target)))
