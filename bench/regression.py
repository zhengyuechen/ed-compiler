#!/usr/bin/env python3
"""Regression run of ed-compiler on one GPU node: every test script, the SU(2) ED and SU(2) DMRG checks, and a few
known energies.  Each check runs in its own process with a time limit; the summary is a table and a JSON file.

usage: python bench/regression.py [out.json] [--only name,name] [--skip name,name] [--quick] [--list]
--quick: only the checks marked quick (a few minutes in all).

A check passes when its process exits with 0 and, if it has an expectation, the expected number is found in the
output within the tolerance.  Run it before every merge into main and compare with the last run on main."""
import json, os, re, subprocess, sys, time, glob

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

# (name, command relative to the repository root, time limit in s, quick, expectation or None)
# expectation: (regex with one group, value, absolute tolerance)
CHECKS = []
for f in sorted(glob.glob(os.path.join(HERE, 'tests', 'test_*.py'))):
    n = os.path.basename(f)[:-3]
    CHECKS.append((n, [PY, os.path.join('tests', os.path.basename(f))], 3600,
                   n in ('test_edc', 'test_lattice', 'test_glayout', 'test_uexc_gpu', 'test_dmrg'), None))
CHECKS.append(('check_package', [PY, os.path.join('tests', 'check_package.py')], 600, True, None))
CHECKS += [
    ('su2ed/brute_force', [PY, 'test_proto.py'], 1800, False, (r'kagome 18b triplet gap ([-0-9.]+)', 0.284567178, 1e-8), 'explore/su2ed'),
    ('su2ed/gpu_vs_proto', [PY, 'run_gpu.py', 'check'], 1800, True, None, 'explore/su2ed'),
    ('su2ed/kagome36d_E0', [PY, 'run_gpu.py', 'energy', '2', '2', '-2', '4'], 1800, False,
     (r'lowest levels S = 0 .*?\[\s*([-0-9.]+)', -15.781555118990687, 1e-9), 'explore/su2ed'),
    ('su2dmrg/far_dev_check', [PY, 'far_dev_check.py'], 3600, True, None, 'explore/kagome_gap/torus'),
]


NEEDS_GPUS = {'test_sub_multi': 2}          # checks that need more than one card (skipped on a one-card job)


def gpu_count():
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for l in out.splitlines() if l.startswith('GPU '))
    except Exception:
        return 0


def norm(c):
    return c if len(c) == 6 else c + (None,)


def run(check, log):
    name, cmd, limit, quick, expect, sub = norm(check)
    cwd = os.path.join(HERE, sub) if sub else HERE
    if not os.path.exists(os.path.join(cwd, cmd[1])):
        return dict(name=name, status='missing', seconds=0.0)
    t0 = time.time()
    try:
        path = [os.path.join(HERE, 'src'), HERE] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(path))                                  # the modules live in src/
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=limit, env=env)
        out, code = p.stdout + p.stderr, p.returncode
        status = 'pass' if code == 0 else 'FAIL'
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
        code, status = None, 'TIMEOUT'
    dt = time.time() - t0
    got = None
    if status == 'pass' and expect:
        m = re.search(expect[0], out, re.S)
        if not m:
            status = 'FAIL (no value)'
        else:
            got = float(m.group(1))
            if abs(got - expect[1]) > expect[2]:
                status = f'FAIL (value {got} vs {expect[1]})'
    with open(log, 'a') as f:
        f.write(f'\n===== {name} [{status}] {dt:.1f} s, exit {code}\n{out[-20000:]}\n')
    return dict(name=name, status=status, seconds=round(dt, 1), exit=code, value=got)


def main():
    args = sys.argv[1:]
    out = next((a for a in args if a.endswith('.json')), 'regression.json')
    only = skip = None
    if '--only' in args:
        only = set(args[args.index('--only') + 1].split(','))
    if '--skip' in args:
        skip = set(args[args.index('--skip') + 1].split(','))
    quick = '--quick' in args
    if '--list' in args:
        for c in CHECKS:
            print(norm(c)[0])
        return
    log = out[:-5] + '.log'
    open(log, 'w').close()
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ''
    commit = commit or (open(os.path.join(HERE, 'COMMIT')).read().strip() if os.path.exists(os.path.join(HERE, 'COMMIT')) else '?')
    res = []
    t0 = time.time()
    ngpu = gpu_count()
    for c in CHECKS:
        c = norm(c)
        if (only and c[0] not in only) or (skip and c[0] in skip) or (quick and not c[3]):
            continue
        if NEEDS_GPUS.get(c[0], 0) > ngpu:                                  # only the listed multi-card checks are skipped
            r = dict(name=c[0], status='missing', seconds=0.0, note=f'needs {NEEDS_GPUS[c[0]]} GPUs, job has {ngpu}')
            res.append(r); print(f'{"skipped":>8s}  {0.0:8.1f} s  {c[0]} ({r["note"]})', flush=True); continue
        r = run(c, log)
        res.append(r)
        print(f'{r["status"]:>8s}  {r["seconds"]:8.1f} s  {r["name"]}', flush=True)
    bad = [r for r in res if r['status'] not in ('pass', 'missing')]
    print(f'\n{len(res) - len(bad)} of {len(res)} checks pass ({sum(r["status"] == "missing" for r in res)} missing), '
          f'{time.time() - t0:.0f} s; commit {commit}', flush=True)
    json.dump(dict(commit=commit, host=os.uname().nodename, results=res, total_s=time.time() - t0), open(out, 'w'), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
