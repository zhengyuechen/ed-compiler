#!/usr/bin/env python3
"""bench/ftlm/thermo_post.py --fix on nosym blocks: a synthetic block of 60 levels whose lowest level is 3-fold degenerate
(as a level of a symmetric cluster in a nosym run) and Lanczos chains from random start vectors.  Every chain finds that
level once; --fix would give it weight 1 instead of 3.  Checks: by default --fix leaves the nosym block as without --fix
and says so on stderr; --fix-nosym gives weight 1 (the error it is for); a block of a symmetric run (no 'nosym', the
level not degenerate) is fixed as before.  CPU, ~1 s."""
import os, sys, json, io, contextlib, tempfile
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'bench', 'ftlm'))
import thermo_post as tp

rng = np.random.default_rng(5)
N = 8; D = 60; R = 40; DEG = 3; E0 = -2.0


def block(levels):
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    return (Q*levels) @ Q.T


def lanczos(H, v, nl):
    v = v/np.linalg.norm(v); vp = np.zeros_like(v); A, B = [], []; b = 0.0
    for _ in range(nl):
        u = H @ v - b*vp; a = v @ u; u -= a*v; b = np.linalg.norm(u); A.append(a); B.append(b)
        vp, v = v, u/b
    return A, B


def write(H, **extra):
    r = dict(nup=4, block=0, dim=D, mult=1, N=N, J=[1.0], real=True, R=R, **extra)
    ch = [lanczos(H, rng.standard_normal(D), 30) for _ in range(R)]
    r['alphas'] = [c[0] for c in ch]; r['betas'] = [c[1] for c in ch]
    path = tempfile.mktemp(suffix='.jsonl', dir=tmp)
    with open(path, 'w') as f:
        f.write(json.dumps(r) + '\n')
    return path


def weight_E0(dat):
    Ms, Es, Ws = dat.flat('all')
    return Ws[np.abs(Es - E0) < 1e-6].sum()


def load(path, **kw):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        dat = tp.load([path], allow_missing=True, **kw)
    return dat, err.getvalue()


tmp = tempfile.mkdtemp(prefix='thermo_post_nosym_')
deg = np.concatenate([np.full(DEG, E0), np.linspace(0.0, 1.0, D - DEG)])
f_nosym = write(block(deg), nosym=True)

off, msg_off = load(f_nosym)
on, msg_on = load(f_nosym, fix=True)
forced, msg_forced = load(f_nosym, fix=True, fix_nosym=True)
w_off, w_on, w_forced = weight_E0(off), weight_E0(on), weight_E0(forced)
print(f'nosym block, weight of the {DEG}-fold lowest level: exact {DEG}, fix off {w_off:.3f}, --fix {w_on:.3f}, '
      f'--fix --fix-nosym {w_forced:.3f}')
print('stderr with --fix:', msg_on.strip())
assert msg_off == '' and msg_forced == '', (msg_off, msg_forced)
assert 'left out 1 nosym blocks' in msg_on and f_nosym in msg_on, msg_on
assert on.fixed_levels == 0 and on.unfixed == [(4, 0)] and forced.fixed_levels >= 1
assert abs(w_on - w_off) < 1e-12                                       # --fix leaves the nosym block alone
assert abs(w_forced - 1.0) < 1e-12                                     # forced: the degenerate level counted once
assert abs(w_off - DEG) < 1.2, w_off                                   # typicality: 3 within its spread (~0.4 at R = 40)
T = np.array([0.05]); S = {k: d.thermo(T)[0]['S'][0]*N for k, d in (('off', off), ('on', on), ('forced', forced))}
print(f"S(T = 0.05): exact ln {DEG} = {np.log(DEG):.4f}, fix off {S['off']:.4f}, --fix {S['on']:.4f}, --fix-nosym {S['forced']:.4f}")
assert abs(S['forced']) < 1e-6 and abs(S['on'] - S['off']) < 1e-12

# a symmetric run: the lowest level is not degenerate inside its block and --fix gives it weight 1 as before
f_sym = write(block(np.concatenate([[E0], np.linspace(0.0, 1.0, D - 1)])))
sym, msg_sym = load(f_sym, fix=True)
print(f'symmetric block with --fix: {sym.fixed_levels} fixed levels, weight of the lowest level {weight_E0(sym):.6f}')
assert msg_sym == '' and sym.unfixed == [] and sym.fixed_levels >= 1 and abs(weight_E0(sym) - 1.0) < 1e-12
print('test_thermo_post_nosym: ok')
