#!/usr/bin/env python3
"""Check the package the way a user meets it: a set of files equal to the declared manifest, imported with nothing
else from this checkout on the path — or, with --installed, whatever `pip install` actually left behind.

    check_package.py [--installed] [--verbose]

1. `pyproject.toml`'s `packages` against the package directories under src/ (every directory of src/edc with Python
   files), in both directions.  A declared package with no directory is a broken package; a directory that is not
   declared holds modules users do not get, which is how ten of the engines here went missing from a release once.
2. The declared packages copied alone into a temporary directory (with `edc/vendor/`, the OpenMP runtime `edc` loads
   on macOS), and every module of them imported there in a fresh interpreter.  A module that needs something the
   manifest does not declare fails at this step, and only at this step: in the checkout it imports fine.
3. `--installed`: the same import sweep over the installed package `edc`, which is what a user has after
   `pip install ed-compiler`.

The ten GPU modules import CuPy at module level and need the `[gpu]` extra (`pip install 'ed-compiler[gpu]'`).  A
`ModuleNotFoundError: cupy` for one of them is reported as GPU-only, not as a failure; any other error is.

Exit status is 0 only when the manifest and the import sweep agree with the files.  Needs no network and no build
backend: two seconds, safe to run in a pre-commit hook or before tagging a release.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # the checkout
SRC = os.path.join(HERE, 'src')
# research tools that import explore/ and gapcert/ of a checkout: they do not import from an installed package alone
CHECKOUT_ONLY = {'edc.dmrg.su2_sym', 'edc.ed.star', 'edc.ed.triplet_source'}


def declared(path='pyproject.toml'):
    """The packages list of pyproject.toml, in file order.  Parsed rather than imported: no tomllib on 3.9."""
    text = open(os.path.join(HERE, path)).read()
    m = re.search(r'^packages\s*=\s*\[(.*?)\]', text, re.S | re.M)
    if not m:
        raise SystemExit('check_package: pyproject.toml has no packages list')
    return re.findall(r'"([^"]+)"', m.group(1))


def on_disk():
    """The package directories under src/: every directory of src/edc holding a Python file or the vendored runtime."""
    out = []
    for d, _, files in os.walk(os.path.join(SRC, 'edc')):
        if '__pycache__' in d:
            continue
        if any(f.endswith('.py') for f in files) or os.path.basename(d) == 'vendor':
            out.append(os.path.relpath(d, SRC).replace(os.sep, '.'))
    return sorted(out)


def modules_of(root, packages):
    """Dotted names of every module of the given packages below root (a directory that holds edc/)."""
    mods = []
    for pkg in packages:
        d = os.path.join(root, *pkg.split('.'))
        for f in sorted(glob.glob(os.path.join(d, '*.py'))):
            name = os.path.basename(f)[:-3]
            mods.append(pkg if name == '__init__' else pkg + '.' + name)
    return mods


def import_in(folder, modules, verbose=False):
    """Import each module in its own interpreter with `folder` on the path and nothing else.  Returns (ok, gpu_only,
    failures)."""
    env = dict(os.environ, PYTHONPATH=folder, PYTHONDONTWRITEBYTECODE='1',
               EDC_CACHE=os.path.join(folder, '.edc_cache'))
    ok, gpu, bad = [], [], []
    for m in modules:
        r = subprocess.run([sys.executable, '-c', 'import '+m], cwd=folder, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode == 0:
            ok.append(m)
            if verbose:
                print('  ok      ', m)
            continue
        tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''
        if 'No module named' in tail and ("'cupy'" in tail or "'cupyx'" in tail):
            gpu.append(m)
            if verbose:
                print('  gpu-only', m)
        elif m in CHECKOUT_ONLY and 'No module named' in tail:
            gpu.append(m + ' (needs the checkout)')
            if verbose:
                print('  checkout', m)
        else:
            bad.append((m, tail))
            print('  FAILED  ', m, ':', tail)
    return ok, gpu, bad


def need_deps():
    """The sweep imports every module in a fresh interpreter of this same Python, so numpy and scipy have to be there.
    Say so instead of reporting 33 import failures."""
    missing = [m for m in ('numpy', 'scipy') if subprocess.run([sys.executable, '-c', 'import '+m], stdout=subprocess.DEVNULL,
                                                              stderr=subprocess.DEVNULL).returncode != 0]
    if missing:
        raise SystemExit('check_package: this Python has no ' + ' and '.join(missing)
                         + '; run it with the interpreter the package is installed in (or with --installed after pip install)')


def main():
    ap = argparse.ArgumentParser(description='manifest and import check for the published package')
    ap.add_argument('--installed', action='store_true', help='check the installed package instead of this checkout')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    need_deps()
    if a.installed:
        sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) not in (os.path.realpath(HERE), os.path.realpath(SRC))]
        try:
            import edc
        except ImportError:
            raise SystemExit('check_package: no installed edc found from this Python (the script\'s own directory is '
                             'not on the path in this mode)')
        root = os.path.dirname(os.path.dirname(os.path.abspath(edc.__file__)))
        mods = modules_of(root, [p for p in declared() if p != 'edc.vendor'])
        print('installed package:', root, '--', len(mods), 'modules')
        ok, gpu, bad = import_in(root, mods, a.verbose)
        print(json.dumps(dict(installed=True, root=root, modules=len(mods), importable=len(ok),
                              gpu_only=gpu, failures=[m for m, _ in bad])))
        return 1 if bad else 0

    want, have = sorted(declared()), on_disk()
    problems = []
    for m in sorted(set(want)-set(have)):
        problems.append('declared but no directory: '+m)
    for m in sorted(set(have)-set(want)):
        problems.append('package not declared: '+m)
    print('manifest:', len(want), 'declared,', len(have), 'package directories' + ('' if not problems else ' -- '+'; '.join(problems)))

    tmp = tempfile.mkdtemp(prefix='edc-pkg-')
    try:
        for pkg in want:                                          # the declared packages alone: their files, not subdirectories
            src, dst = os.path.join(SRC, *pkg.split('.')), os.path.join(tmp, *pkg.split('.'))
            if pkg == 'edc.vendor':
                shutil.copytree(src, dst); continue
            os.makedirs(dst, exist_ok=True)
            for f in glob.glob(os.path.join(src, '*.py')):
                shutil.copy2(f, dst)
        mods = modules_of(tmp, [p for p in want if p != 'edc.vendor'])
        ok, gpu, bad = import_in(tmp, mods, a.verbose)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('import sweep:', len(ok), 'importable,', len(gpu), 'gpu-only (need the [gpu] extra),', len(bad), 'failed')
    if gpu:
        print('  gpu-only:', ' '.join(gpu))
    print(json.dumps(dict(declared=len(want), packages=len(have), modules=len(ok) + len(gpu) + len(bad), importable=len(ok), gpu_only=gpu,
                          failures=[m for m, _ in bad], manifest_problems=problems)))
    return 1 if (bad or problems) else 0


if __name__ == '__main__':
    sys.exit(main())
