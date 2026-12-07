#!/usr/bin/env python3
"""Regression check of the full-sector thermodynamics (bench/ftlm/thermo_run.py + thermo_post.py) for the XXZ model in a field
along z: the symmetry-block exact spectrum against brute force over the whole 2^N space (triangular 9, odd N; triangular 12
with alpha = 0.1 and with a J2 shell).  CPU only, about a minute."""
import os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [('triangular', '3,0,0,3', '1', '0.6'), ('triangular', '2,2,-2,4', '1', '0.1'), ('triangular', '2,2,-2,4', '1,0.15', '0.6')]
with tempfile.TemporaryDirectory() as work:
    for kind, vec, J, alpha in CASES:
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'bench', 'ftlm', 'check_thermo_xxz.py'), kind, vec, J, alpha, '--brute',
                            '--device', 'cpu', '--work', work], capture_output=True, text=True)
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-2000:], flush=True)
        assert r.returncode == 0, f'{kind} {vec} J={J} alpha={alpha}: brute force and symmetry blocks disagree'
print('test_thermo_xxz: ok')
