#!/usr/bin/env python3
"""After a failed CI run: one GitHub error annotation per failed check of bench/regression.py, with the tail of its log,
so the cause is readable from the run page (and the public annotations API) without downloading the job log.

    python tests/ci_annotate.py ci.json"""
import json
import os
import sys


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'ci.json'
    log = out[:-5] + '.log'
    if not os.path.exists(out):
        print('::error title=regression::no %s written' % out)
        return
    res = json.load(open(out))['results']
    text = open(log).read() if os.path.exists(log) else ''
    sections = {}
    for part in text.split('\n===== ')[1:]:
        head, _, body = part.partition('\n')
        sections[head.split(' [')[0]] = body
    for r in res:
        if r['status'] in ('pass', 'missing'):
            continue
        tail = sections.get(r['name'], '').rstrip().splitlines()[-40:]
        msg = '%s after %s s, exit %s%%0A' % (r['status'], r.get('seconds'), r.get('exit')) + '%0A'.join(
            line.replace('%', '%25').replace('\r', '') for line in tail)
        print('::error title=%s::%s' % (r['name'], msg))


if __name__ == '__main__':
    main()
