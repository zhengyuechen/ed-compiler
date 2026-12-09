#!/usr/bin/env python3
"""edc.qcdmrg against the exact Tier 2 references (N_c = 16 active-space exports with ref_* fields: Lanczos energies of
every total S and of the sector, n_f(k)).

A target is the sector ground state of the file ('sector', no penalty: ref_sector_E[0], ref_nf_k) or the lowest state of
total S (in the sector S_z = S of the same q and electron number, with the penalty lambda S^2 so that S = S_z is the
lowest: ref_lowest_E_by_S, ref_nf_k_by_S measured on |S, M = S>).  The integrals do not depend on n_up, so any S_z of the
file's q is the same model.  For every M of the ladder: 2 sweeps with White's correction alpha = 1e-3, 2 with 1e-5,
then alpha = 0 sweeps until E changes by less than etol (at most --closing); after each M: the Davidson energy, <H>,
<S^2>, the largest discarded weight of the last sweep, eta_max, n_f, the time, and the differences to the reference.
Start: the determinant of lowest sum of eps in the sector (an orbital search over the lowest orbitals), or a random MPS.

    python bench/dmrg/qcdmrg/tier2.py --npz FILE --target sector|S [--M 100,200,400] [--start det|random]
        [--penalty 0.5] [--json out.json]
"""
import argparse
import itertools
import json
import time

import numpy as np

from edc.qcdmrg.model import load_npz
from edc.qcdmrg.engine import QCDMRG


def lowest_det(model, nu, nd, q, window=12):
    """(up, down) of lowest eps_up + eps_down with total momentum q, both from the `window` lowest orbitals."""
    o = np.argsort(model.eps, kind='stable')[:max(window, nu, nd)]
    mom = model.mom

    def combos(n):
        cs = np.array(list(itertools.combinations(o.tolist(), n)), dtype=np.int64).reshape(-1, n)
        k = np.zeros(len(cs), dtype=np.int64)
        for j in range(n):
            k = mom.add[k, model.kp[cs[:, j]]]
        return cs, k, model.eps[cs].sum(axis=1) if n else np.zeros(len(cs))
    cu, ku, eu = combos(nu)
    cd, kd, ed = combos(nd)
    tot = mom.add[ku[:, None], kd[None, :]]
    e = np.where(tot == q, eu[:, None] + ed[None, :], np.inf)
    i, j = np.unravel_index(np.argmin(e), e.shape)
    if not np.isfinite(e[i, j]):
        raise ValueError('no determinant of momentum q among the lowest orbitals; raise window')
    return sorted(cu[i].tolist()), sorted(cd[j].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--target', default='sector')
    ap.add_argument('--M', default='100,200,400')
    ap.add_argument('--start', default='det', choices=['det', 'random'])
    ap.add_argument('--penalty', type=float, default=0.5)
    ap.add_argument('--closing', type=int, default=8)
    ap.add_argument('--etol', type=float, default=1e-10)
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--pulse', action='store_true', help='perturbation pulse test (alpha 1e-4) after every M')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    model, sec, z = load_npz(a.npz)
    ne, q = sec['n_up'] + sec['n_down'], sec['q']
    refS = np.asarray(z['ref_S']).astype(int).tolist()
    if a.target == 'sector':
        nu, nd, pen = sec['n_up'], sec['n_down'], 0.0
        Eref = float(np.asarray(z['ref_sector_E'])[0]); nfref = np.asarray(z['ref_nf_k'])
    else:
        S = int(a.target)
        nu, nd, pen = ne//2 + S, ne//2 - S, a.penalty
        assert nu + nd == ne and nd >= 0, 'S too large for the electron number'
        Eref = float(np.asarray(z['ref_lowest_E_by_S'])[refS.index(S)]); nfref = np.asarray(z['ref_nf_k_by_S'])[refS.index(S)]
    eng = QCDMRG(model, nu, nd, q, penalty=pen, seed=a.seed)
    sp = eng.space
    nsec = max(len(x) for x in sp.allowed)
    t0 = time.time()
    if a.start == 'det':
        det = lowest_det(model, nu, nd, q)
        eng.init_determinants([det])
    else:
        det = None
        eng.init_random(M=2)
    print(f'{a.npz.split("/")[-1]} target {a.target}: sector ({nu}, {nd}) q {q}, penalty {pen}, K {model.K}, N_sec {nsec}, '
          f'D_W max {max(eng.mpo.DW)}, start {a.start} {det if det else ""}, reference E {Eref:.12f}', flush=True)
    rows = []
    for M in [int(x) for x in a.M.split(',')]:
        t1 = time.time()
        eng.run([(M, 2, 1e-3), (M, 2, 1e-5)], tol=a.tol)
        E = eng.run([(M, a.closing, 0.0)], etol=a.etol, tol=a.tol)
        if a.pulse:
            pr = eng.pulse(M, closing=a.closing, etol=a.etol, tol=a.tol)
            E = pr['E_after']
            print(f'  M {M} pulse: E {pr["E_before"]:.12f} -> {pr["E_after"]:.12f}, drop {pr["drop"]:+.2e}, last change '
                  f'{pr["dE_last"]:.1e}, drop/disc {pr["drop_over_disc"]:.2f}: {pr["verdict"]}', flush=True)
        last = eng.log[-1]
        Eh, s2 = eng.energy(), eng.s2()
        nf = eng.rdm1()[1]
        row = dict(M=M, E=E, H=Eh, S2=s2, dE=Eh - Eref, dE_dav=E - pen*s2 - Eref, disc=last['disc'],
                   eta_max=last['eta_max'], eta_top=last['eta_top'], D=last['D'], n_act_max=max(last['n_act']),
                   n_eff2_mid=last['n_eff2'][model.K//2], extra=last['multiplet_extra'], res=last['res'], its=last['its'],
                   nf_err=float(np.max(np.abs(nf - nfref))), nf_tot_err=float(abs(nf.sum() - nfref.sum())),
                   sweeps=len(eng.log), seconds=time.time() - t1, pulse=eng.pulses[-1] if a.pulse else None)
        rows.append(row)
        print(f'  M {M}: <H> {Eh:.12f}  <H> - E_ref {Eh - Eref:+.3e}  <S^2> {s2:.3e}  disc {last["disc"]:.2e}  eta_max '
              f'{last["eta_max"]:.1e}  bond {last["D"]}  labels {row["n_act_max"]}  multiplet extra {row["extra"]}  '
              f'n_f max err {row["nf_err"]:.1e}  Davidson res {last["res"]:.1e} its {last["its"]}  sweeps {len(eng.log)}  '
              f'({row["seconds"]:.0f} s)', flush=True)
    print(f'total {time.time()-t0:.0f} s', flush=True)
    if a.json:
        json.dump(dict(npz=a.npz, target=a.target, sector=[nu, nd, q], penalty=pen, start=a.start, det=det, n_sec=nsec,
                       E_ref=Eref, rows=rows, log=[{k: v for k, v in r.items() if k not in ('n_act', 'n_eff2')}
                                                   for r in eng.log]), open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
