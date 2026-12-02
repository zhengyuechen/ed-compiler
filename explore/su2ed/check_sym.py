#!/usr/bin/env python3
"""Compact symmetric sectors (su2ed_sym) against the momentum sector and the lift reference (su2ed_pg).

kagome 12, S = 0, 1, 2, every momentum, every real 1D irrep of the little group: the compact matrix J^T H J (from the
restricted-input product and the fold) is symmetric, equals the explicit J^T H J, J is an isometry, the compact size
equals the rank of the reference projector, and every level lies in the momentum spectrum.  kagome 18b and 24 at Gamma
(and 18b at every momentum for S = 0): the same for the lowest levels by dense diagonalisation of the compact matrix."""
import sys, time
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_sym as SY

CL = {'12': ((2, 0), (0, 2)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2))}


def one_d_real(chars, G):
    v = [complex(chars[g]) if not isinstance(chars[g], (list, tuple, np.ndarray)) else None for g in G]
    if any(x is None for x in v) or abs(v[0] - 1) > 1e-12:
        return None
    return 'real' if all(abs(x.imag) < 1e-12 for x in v) else 'complex'


def run(name, spins, Ks='all', ref_rank=False, full=False):
    A1, A2 = CL[name]
    E0 = S.KagomeSU2(A1, A2, Stot=0)
    P = E0.part
    PG0 = PGm.PointGroup(E0, log=lambda *x: None)
    AB = AD.AdaptedBasis(E0, PG0, log=lambda *x: None)
    Apart = AB.reduced()
    for St in spins:
        for K in (range(P.nk) if Ks == 'all' else [P.zero]):
            t0 = time.time()
            E = AD.KagomeSU2A(A1, A2, K=K, Stot=St, part=P, Apart=Apart)
            if E.dim == 0:
                continue
            PG = PGm.PointGroup(E, log=lambda *x: None)
            H = E.dense(); evk = np.linalg.eigvalsh(H)
            tab = E.cl.irrep_table(P.ks[K], PG.little)
            parts, skipped, worst, herm, iso, tot = [], [], 0.0, 0.0, 0.0, 0
            for ir, chars in tab.items():
                kind = one_d_real(chars, PG.little)
                if kind != 'real':
                    skipped.append(f'{ir}({kind or "2D"})'); continue
                SS = SY.SymSector(E, AB, chars, PG=PG, log=lambda *x: None)
                n = SS.n; tot += n
                if n == 0:
                    parts.append(f'{ir}:0'); continue
                Hs = np.stack([SS.matvec(np.eye(n)[:, i]) for i in range(n)], axis=1)
                herm = max(herm, float(np.abs(Hs - Hs.T).max()))
                ev = np.linalg.eigvalsh((Hs + Hs.T) / 2)
                worst = max(worst, max(float(np.abs(evk - e).min()) for e in ev))
                if full:
                    L = np.stack([SS.lift(np.eye(n)[:, i]) for i in range(n)], axis=1)
                    iso = max(iso, float(np.abs(L.T @ L - np.eye(n)).max()), float(np.abs(L.T @ H @ L - Hs).max()))
                note = ''
                if ref_rank:
                    PGr = PGm.PointGroup(S.KagomeSU2(A1, A2, K=K, Stot=St, part=P), log=lambda *x: None)
                    Er = PGr.E
                    SR = PGm.SymmetricSector(Er, PGr, chars, log=lambda *x: None)
                    Q = np.stack([SR.project(np.eye(SR.n, dtype=complex)[:, i]) for i in range(SR.n)], axis=1)
                    r = int(np.sum(np.linalg.svd(Q, compute_uv=False) > 1e-8))
                    assert r == n, (ir, r, n)
                    note = '=ref'
                parts.append(f'{ir}:{n}{note}')
            print(f'{name} S={St} K={K}: dim {E.dim}; {" ".join(parts)} (skipped {" ".join(skipped) or "none"}); '
                  f'symmetric {herm:.1e}; levels in momentum spectrum {worst:.1e}' + (f'; isometry/J^T H J {iso:.1e}' if full else '')
                  + f'; {time.time() - t0:.1f} s', flush=True)
            assert herm < 1e-10 and worst < 1e-9 and iso < 1e-10


which = sys.argv[1].split(',') if len(sys.argv) > 1 else ['12', '18b']
if '12' in which:
    run('12', (0, 1, 2), ref_rank=True, full=True)
if '18b' in which:
    run('18b', (0,), ref_rank=False, full=False)
    run('18b', (1,), Ks='gamma')
if '24' in which:
    run('24', (0,), Ks='gamma')
print('ok')
