"""QCDMRG(mom_map=...): bonds labelled by a quotient of the momentum group, the MPO unchanged.

(I) the identity map (the model's own group, phi = arange) gives the same sweeps as mom_map=None, number for number.
(Q) quotients against dense ED: the lowest level of the quotient sector (n_up, n_down, qbar) is the lowest over the
momenta q with phi(q) = qbar, with and without the S^2 penalty; DMRG within 1e-8 of it, <H> + lambda <S^2> within 1e-11
of the DMRG energy.  Quotients: 'trivial' (no momentum label), 'kx' (the first factor), and k_x mod 2 when L_x is even
(a nontrivial quotient whose labels are not all 0, so wrong add/neg tables of the quotient group show up).
(R) a map that is not a homomorphism is refused.
(C) after a sweep with White's correction (alpha > 0), no label of any cut holds more states than its Hilbert-space bound
sp.cap (the smaller of the two sides), with and without a quotient.

    PYTHONPATH=src:tests [EDC_QCDMRG_DATA=<directory of tiny_*.npz>] python tests/test_qcdmrg_mommap.py
"""
import glob
import os
import sys
import time

import numpy as np

from edc.qcdmrg.engine import QCDMRG, momentum_map
from edc.qcdmrg.model import load_npz
from test_qcdmrg_tiny import synthetic, dense_sector, check, FAIL, SCHEDULE


def lowest(model, nu, nd, qs, penalty):
    best = np.inf
    for q in qs:
        fock, H, S2 = dense_sector(model, nu, nd, int(q))
        if fock.n:
            best = min(best, float(np.linalg.eigvalsh(H + penalty*S2)[0]))
    return best


def kx_mod2(mom):
    kx = np.unravel_index(np.arange(mom.n), mom.shape)[0]
    return ((2,), (kx % 2).astype(np.int64))


def gate_identity(name, model, nu, nd, q):
    print(f'(I) {name} ({nu}, {nd}, q {q})', flush=True)
    a = QCDMRG(model, nu, nd, q, seed=3); a.init_random(M=4); Ea = a.run(SCHEDULE, etol=1e-13)
    b = QCDMRG(model, nu, nd, q, seed=3, mom_map=(model.mom.shape, np.arange(model.mom.n))); b.init_random(M=4)
    Eb = b.run(SCHEDULE, etol=1e-13)
    check(f'{name}: identity map, |E - E(None)|', abs(Ea - Eb), 1e-300)
    check(f'{name}: identity map, sweep energies', max(abs(x['E'] - y['E']) for x, y in zip(a.log, b.log)) +
          float(len(a.log) != len(b.log)), 1e-300)


def gate_quotient(name, model, nu, nd, spec, label, penalty, q=0):
    phi, bar = momentum_map(model.mom, spec)
    qbar = int(phi[q])
    qs = np.flatnonzero(phi == qbar)
    E_ed = lowest(model, nu, nd, qs, penalty)
    t0 = time.time()
    eng = QCDMRG(model, nu, nd, q, penalty=penalty, seed=1, mom_map=spec)
    eng.init_random(M=4)
    E = eng.run(SCHEDULE, etol=1e-13)
    Eh, s2 = eng.energy(), eng.s2()
    print(f'(Q) {name} ({nu}, {nd}) {label} qbar {qbar} (q in {qs.tolist()}) penalty {penalty}: E {E:.12f} ED {E_ed:.12f} '
          f'({time.time()-t0:.1f} s)', flush=True)
    check(f'{name} {label} pen {penalty}: |E_DMRG - min_q E_ED|', abs(E - E_ed), 1e-8)
    check(f'{name} {label} pen {penalty}: |<H> + lambda <S^2> - E_DMRG|', abs(Eh + penalty*s2 - E), 1e-11)


def gate_cap(name, model, nu, nd, spec):
    eng = QCDMRG(model, nu, nd, 0, seed=2, mom_map=spec)
    eng.init_random(M=4)
    eng.run([(64, 1, 1e-4), (256, 1, 1e-4)], etol=1e-13)
    sp, over = eng.space, 0
    for c, b in enumerate(eng.bonds):
        i = np.searchsorted(sp.allowed[c], b.codes)
        over = max(over, int(np.max(b.dims - sp.cap[c][i], initial=0)))
    check(f'{name} {spec if isinstance(spec, str) or spec is None else "map"}: states above sp.cap after alpha > 0', over,
          0.5)


def gate_refuse(model):
    bad = np.arange(model.mom.n) % 2 if model.mom.n % 2 else (np.arange(model.mom.n) + 1) % 2
    try:
        momentum_map(model.mom, ((2,), bad))
    except ValueError:
        print('  PASS (R) a map that is not a homomorphism is refused', flush=True)
        return
    FAIL.append(('(R) non-homomorphism accepted', 1.0)); print('  FAIL (R) non-homomorphism accepted', flush=True)


def main():
    t0 = time.time()
    cases = [('synthetic 2x2x2 K=8', synthetic(13, (2, 2, 2), 8), 3, 3),
             ('synthetic 3x1x2 K=7', synthetic(12, (3, 1, 2), 7), 3, 2),
             ('synthetic 2x2x1 K=6', synthetic(11, (2, 2, 1), 6), 3, 3)]
    data = os.environ.get('EDC_QCDMRG_DATA')
    for fn in sorted(glob.glob(os.path.join(data, 'tiny_L4_w3_core0_q0_up*.npz'))) if data else []:
        model, sec, _ = load_npz(fn)
        cases.append((os.path.basename(fn)[:-4], model, sec['n_up'], sec['n_down']))
    gate_refuse(cases[0][1])
    for name, model, nu, nd in cases:
        gate_identity(name, model, nu, nd, 0)
        gate_cap(name, model, nu, nd, None)
        gate_cap(name, model, nu, nd, 'trivial')
        specs = [('trivial', 'trivial'), ('kx', 'kx')]
        if model.mom.shape[0] % 2 == 0:
            specs.append((kx_mod2(model.mom), 'kx mod 2'))
        for spec, label in specs:
            for q in ([0, 1] if label == 'kx mod 2' else [0]):
                q_model = int(np.flatnonzero(momentum_map(model.mom, spec)[0] == q)[0]) if label == 'kx mod 2' else 0
                for penalty in (0.0, 0.3):
                    gate_quotient(name, model, nu, nd, spec, label, penalty, q=q_model)
    print(f'{len(FAIL)} failures ({time.time()-t0:.0f} s)', flush=True)
    for f in FAIL:
        print('  ', f)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
