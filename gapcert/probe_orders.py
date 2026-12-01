#!/usr/bin/env python3
"""Moment-ratio upper bounds of one symmetry block from stored Lanczos coefficients: how they depend on the rounding floor, the number of
Lanczos steps, the Krylov partners (H - E0)^s u and the order of the negative moments.

    probe_orders.py SINGLES.json COMBINED.json a b out.json

SINGLES.json holds the single runs of probes a and b, COMBINED.json the run started from u_a + u_b or u_b + u_a (one ground state, same E0).
Conventions as bench/probe_cross.py of the analysis line (patch edc_probe_cross): every start vector is real; unnormalised moments
m_k = total * sum_n share_n (E_n - E0)^k over the Ritz poles of the run with share > floor; cross moments x_k = [m_k(a+b) - m_k(a) - m_k(b)]/2.
A vector (H - E0)^s u_a needs no run: <(H-E0)^s u_a|(H-E0)^k|(H-E0)^t u_b> = m_{k+s+t} (a = b) or x_{k+s+t}.
Bound of the moment pair (j, j-1): lowest generalised eigenvalue of (M_j, M_{j-1}) on the span of the vectors (diagonal scaling, then the
span where M_{j-1} is numerically non-singular, eigenvalues of M_{j-1} below 1e-13 of its largest dropped).  In exact arithmetic with all
poles kept it is an upper bound of the lowest level the vectors reach; sqrt(m0/m-2), sqrt(m1/m-1) are the square roots of the (0,-2), (1,-1) values.
"""
import sys, json, math
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh


def poles(p, E0, steps):
    m = min(steps, p['steps'])
    th, U = eigh_tridiagonal(np.array(p['alphas'][:m]), np.array(p['betas'][:m-1]))
    return th - E0, U[0]**2


def moments(p, E0, steps, floor, ks):
    x, w = poles(p, E0, steps); keep = w > floor; xk, wk = x[keep], w[keep]
    info = dict(kept=int(keep.sum()), dropped=int((~keep).sum()), dropped_share=float(w[~keep].sum()), lowest_kept=float(xk.min()),
                lowest_kept_share=float(wk[np.argmin(xk)]))
    bad = xk.min() <= 1e-6                                             # a pole at E0 (ground state, rounding) survived: negative moments meaningless
    info['pole_at_E0_kept'] = bool(bad)
    return {k: (float('nan') if (bad and k < 0) else float(p['total']*np.sum(wk*xk**k))) for k in ks}, info


def block(single, comb, a, b, E0, steps, floor, ks):
    ma, ia = moments(single[a], E0, steps, floor, ks); mb, ib = moments(single[b], E0, steps, floor, ks)
    mab, iab = moments(comb, E0, steps, floor, ks)
    x = {k: (mab[k] - ma[k] - mb[k])/2 for k in ks}
    return {a: ma, b: mb}, {(a, b): x}, dict(a=ia, b=ib, combined=iab)


def matrices(vectors, mom, cross, ks):
    n = len(vectors); M = {}
    for k in ks:
        A = np.full((n, n), np.nan)
        for i, (na, sa) in enumerate(vectors):
            for j, (nb, sb) in enumerate(vectors):
                kk = k + sa + sb
                y = mom[na] if na == nb else (cross[(na, nb)] if (na, nb) in cross else cross[(nb, na)])
                if kk in y:
                    A[i, j] = y[kk]
        M[k] = A
    return M


def gbound(M, j, i):
    A, B = M[j], M[i]
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return float('nan')
    d = 1/np.sqrt(np.abs(np.diag(B))); A, B = d[:, None]*A*d[None, :], d[:, None]*B*d[None, :]
    w, V = np.linalg.eigh((B + B.T)/2); Q = V[:, w > 1e-13*w.max()]
    return float(eigh(Q.T @ ((A + A.T)/2) @ Q, Q.T @ ((B + B.T)/2) @ Q, eigvals_only=True)[0])


SIX = (('m-2/m-3', -2, -3, False), ('m-1/m-2', -1, -2, False), ('sqrt(m0/m-2)', 0, -2, True), ('m0/m-1', 0, -1, False),
       ('sqrt(m1/m-1)', 1, -1, True), ('m1/m0', 1, 0, False))


def six(M):
    out = {}
    for nm, j, i, sq in SIX:
        g = gbound(M, j, i); out[nm] = math.sqrt(g) if sq and g == g and g > 0 else g
    return out


if __name__ == '__main__':
    fs, fc, a, b, out = sys.argv[1:6]
    S = json.load(open(fs)); C = json.load(open(fc)); E0 = S['E0']; assert abs(C['E0'] - E0) < 1e-9
    single = {p['probe']: p for p in S['probes']}; comb = next(p for p in C['probes'] if p['probe'] in (f'{a}+{b}', f'{b}+{a}'))
    FLOORS = (1e-8, 1e-9, 1e-10, 1e-11, 1e-12); STEPS = (300, 400); KS = tuple(range(-14, 12))
    data = {(st, fl): block(single, comb, a, b, E0, st, fl, KS) for st in STEPS for fl in FLOORS}
    res = dict(E0=E0, probes=[a, b], floors=FLOORS, steps=STEPS, info={}, floor_sweep={}, partners={}, orders={})
    for (st, fl), (mom, cr, info) in data.items():
        res['info'][f'{st} {fl:.0e}'] = info
    # (1) the six bounds of {a, b, (H-E0) a} against the floor and the number of steps
    V3 = [(a, 0), (b, 0), (a, 1)]
    for (st, fl), (mom, cr, info) in data.items():
        res['floor_sweep'][f'{st} {fl:.0e}'] = six(matrices(V3, mom, cr, KS))
    # (2) fixed moment pairs, more Krylov partners
    sets = {'a': [(a, 0)], 'a + (H-E0)a': [(a, 0), (a, 1)], 'a + 2 partners': [(a, 0), (a, 1), (a, 2)], 'a + 3 partners': [(a, s) for s in range(4)],
            'a + 4 partners': [(a, s) for s in range(5)],
            'a, b': [(a, 0), (b, 0)], 'a, b + (H-E0)a': V3, 'a, b + (H-E0)a, (H-E0)b': [(a, 0), (b, 0), (a, 1), (b, 1)],
            'a, b + 2 partners each': [(n, s) for s in range(3) for n in (a, b)], 'a, b + 3 partners each': [(n, s) for s in range(4) for n in (a, b)]}
    for nm, V in sets.items():
        res['partners'][nm] = {f'{st} {fl:.0e}': six(matrices(V, *data[(st, fl)][:2], KS)) for st in STEPS for fl in FLOORS}
    # (3) fixed vectors, higher negative order: m_j / m_{j-1}, j = 1, 0, ..., -12
    for nm in ('a', 'a, b', 'a, b + (H-E0)a'):
        V = sets[nm]; res['orders'][nm] = {}
        for st in STEPS:
            for fl in FLOORS:
                M = matrices(V, *data[(st, fl)][:2], KS)
                res['orders'][nm][f'{st} {fl:.0e}'] = {f'm{j}/m{j-1}': gbound(M, j, j-1) for j in range(1, -13, -1)}
    json.dump(res, open(out, 'w'), indent=1)
    ref = res['floor_sweep']['400 1e-10']
    print('(1) six bounds of', a, b, f'(H-E0) {a}; 400 steps, floor 1e-10:', ', '.join(f'{k} {v:.10f}' for k, v in ref.items()))
    for key, v in res['floor_sweep'].items():
        print(f'  {key:10s}', ' '.join(f'{v[k] - ref[k]:+.2e}' for k in ref), '| lowest kept poles', {n: f"{i['lowest_kept']:.6f}" for n, i in res['info'][key].items()},
              'kept', {n: i['kept'] for n, i in res['info'][key].items()})
