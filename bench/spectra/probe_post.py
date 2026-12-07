#!/usr/bin/env python3
"""Tables and benchmark numbers from probe_run.py outputs.

    probe_post.py <summary.json> [--bench benchmarks.json] <probes_*.json> ...

Per probe, from the Lanczos coefficients stored in the file (alphas, betas of the run started from O|0>/sqrt(W)):
  total weight W = <0|O^+ O|0>;
  lowest level with weight: the lowest pole whose share of W exceeds 1e-10 (levels of other symmetry enter by rounding
    with shares near 1e-20), and its share;
  first level above one per cent: the lowest pole whose share is at least 0.01, its share, and whether it is a
    converged level (energy within 1e-4 and share within 2 % of the values at three quarters of the steps);
  first maximum of the broadened spectrum: A(w)/W with a Gaussian of width SIGMA on every pole, first local maximum
    of height >= 1, at all steps and at three quarters of them (for probes without a converged level above 1 %);
  the share below fixed energies above E0, at all steps and at three quarters of them.
--bench writes these numbers with the inputs of every run (cluster, sector, pattern) and the first NCOEF Lanczos
coefficients: the coefficients are moments of H in the state O|0> and do not depend on the basis in which they are
computed, so another implementation of the same probe can be compared with them step by step."""
import sys, json, argparse
import numpy as np
from scipy.linalg import eigh_tridiagonal

FLOOR = 1e-10
STRONG = 0.01
SIGMA = 0.012
CUTS = (0.2, 0.25, 0.3, 0.5, 1.0)
NCOEF = 60


def poles(A, B, E0, m):
    th, U = eigh_tridiagonal(np.array(A[:m]), np.array(B[:m-1]))
    out = []
    for x, w in zip(th-E0, U[0]**2):
        if out and abs(x-out[-1][0]) < 1e-7:
            out[-1][1] += float(w)
        else:
            out.append([float(x), float(w)])
    return out


def broadened_first_max(A, B, E0, m, sigma=SIGMA, height=1.0, wmax=1.5):
    th, U = eigh_tridiagonal(np.array(A[:m]), np.array(B[:m-1]))
    x = th-E0; wt = U[0]**2; w = np.linspace(0, wmax, 6001)
    a = (wt[None, :]*np.exp(-0.5*((w[:, None]-x[None, :])/sigma)**2)).sum(axis=1)/(sigma*np.sqrt(2*np.pi))
    i = next(i for i in range(1, len(w)-1) if a[i] > a[i-1] and a[i] >= a[i+1] and a[i] >= height)
    return [float(w[i]), float(a[i])]


def describe(d, p):
    m = p['steps']; m3 = 3*m//4; E0 = d['E0']
    full = [q for q in poles(p['alphas'], p['betas'], E0, m) if q[1] > FLOOR]
    part = [q for q in poles(p['alphas'], p['betas'], E0, m3) if q[1] > FLOOR]
    def match(q):
        r = min(part, key=lambda t: abs(t[0]-q[0]))
        dE, ds = abs(r[0]-q[0]), abs(r[1]-q[1])/q[1]
        return dict(energy=q[0], share=q[1], energy_change=dE, share_change=ds, converged=bool(dE < 1e-4 and ds < 0.02))
    low = match(full[0])
    strong = [match(q) for q in full if q[1] >= STRONG][:4]
    th, U = eigh_tridiagonal(np.array(p['alphas'][:m]), np.array(p['betas'][:m-1]))
    return dict(probe=p['probe'], kind=p['kind'], total=p['total'], steps=m, lowest=low, first_above_one_per_cent=strong[0], next_above_one_per_cent=strong[1:],
                broadened_first_maximum={str(m): broadened_first_max(p['alphas'], p['betas'], E0, m), str(m3): broadened_first_max(p['alphas'], p['betas'], E0, m3)},
                levels=[q for q in full[:8]],
                cumulative={str(c): [sum(w for x, w in pl if x < c) for pl in (full, part)] for c in CUTS},
                mean_energy=float((U[0]**2*(th-E0)).sum()), overlap_with_ground_state=p['overlap_with_ground_state'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('files', nargs='+'); ap.add_argument('--bench', default='')
    a = ap.parse_args()
    out, bench = [], []
    for f in a.files:
        d = json.load(open(f))
        print(f"{f}: N = {d['N']}, momentum {d['momentum']}, {d['dim']} states, E0 = {d['E0']:.9f} (residual {d['residual']:.1e})")
        for p in d['probes']:
            r = describe(d, p); r['file'] = f.split('/')[-1]; out.append(r)
            lo, st = r['lowest'], r['first_above_one_per_cent']; m = r['steps']
            same = abs(st['energy']-lo['energy']) < 1e-9
            print(f"  {r['probe']:>8}: total {r['total']:.5f}; lowest level with weight {lo['energy']:.6f}, share {100*lo['share']:.4f} %; first level above 1 %: "
                  + ('the same' if same else f"{st['energy']:.6f}, share {100*st['share']:.2f} %" + ('' if st['converged'] else f" (not converged: energy moves by {st['energy_change']:.1e}, share by {100*st['share_change']:.0f} %)"))
                  + f"; first maximum of the broadened spectrum {r['broadened_first_maximum'][str(m)][0]:.4f} ({r['broadened_first_maximum'][str(3*m//4)][0]:.4f} at {3*m//4} steps)")
            print('            share below ' + ', '.join(f"{c}: {100*r['cumulative'][str(c)][0]:.1f} % ({100*r['cumulative'][str(c)][1]:.1f} %)" for c in CUTS) + f'   (in brackets: {3*m//4} steps)')
            bench.append(dict(r, inputs=dict(cluster=d['cluster'], N=d['N'], nup=d['nup'], J2=d['J2'], momentum=d['momentum'], q_over_pi=d['q_over_pi'],
                                             translations_kept=d['translations'], states=d['dim'], pattern=p['pattern'], pattern_rows=p['rows']),
                              E0=d['E0'], ground_state_residual=d['residual'], alphas=p['alphas'][:NCOEF], betas=p['betas'][:NCOEF]))
    json.dump(out, open(a.out, 'w'))
    if a.bench:
        json.dump(dict(definitions=dict(floor=FLOOR, strong=STRONG, sigma=SIGMA, coefficients=NCOEF,
                                        note='alphas[n], betas[n]: Lanczos coefficients of the run started from O|0>/sqrt(total); poles are eigenvalues of the tridiagonal matrix minus E0, shares the squared first components of its eigenvectors'),
                       probes=bench), open(a.bench, 'w'), indent=1)
        print('wrote', a.bench)
