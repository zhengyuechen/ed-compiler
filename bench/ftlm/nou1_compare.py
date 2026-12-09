#!/usr/bin/env python3
"""Compare nou1_ftlm.py / nou1_obs.py outputs.
  nou1_compare.py vectors A.json B.json [--n K]  the same vectors (the first K of each with --n) in two runs (e.g. CPU and GPU, or the full space and --sym
                                            none): per vector max |d theta|, max |d w|, and the relative deviation of the
                                            Krylov estimates of Z, M, M^2 at T = 0.2, 0.5, 1, 3 (a vector in one N_up
                                            sector, --stratify-m, against at least Z_b(T) / D_b (N/2)^p, Z_b the
                                            stratified estimate of the block trace from B's vectors, D_b its levels)
  nou1_compare.py stat A.json B.json [--exact C.json] [--T 0.2,...]
                                            independent estimates (e.g. symmetry blocks against the full space): per T
                                            C, S, M/N, chi per site of each with jackknife sigma, |A - B| / sigma_AB and
                                            |X - exact| / sigma_X; the largest of them, and how many exceed 2 sigma"""
import sys, json, argparse
import numpy as np
import nou1_post as Q

def vectors(a, b, n=None):
    A, B = json.load(open(a)), json.load(open(b)); va, vb = A['vectors_data'][:n], B['vectors_data'][:n]
    assert len(va) == len(vb), f'{len(va)} vs {len(vb)} vectors'
    dth = dw = dk = 0.0; N = A['N']; strat = {}
    for v in vb:
        if 'nsel' in v:
            strat.setdefault(v['block'], []).append(v)
    def zfloor(v, e0, T):
        if 'nsel' not in v:
            return 0.0
        recs = strat[v['block']]; Db = sum({u['nsel']: u['Dg'] for u in recs}.values())
        Zb = sum(u['Dg']/u['Rg']*float(np.exp(-(np.array(u['theta']) - e0)/T) @ np.array(u['w'])) for u in recs)
        return Zb/Db
    for x, y in zip(va, vb):
        assert ('block' not in x or 'block' not in y or (x['block'], x['r'], x.get('nsel')) == (y['block'], y['r'], y.get('nsel'))), 'different vectors'
        tx, ty = np.array(x['theta']), np.array(y['theta'])
        if tx.shape == ty.shape:
            dth = max(dth, float(np.max(np.abs(tx - ty)))); dw = max(dw, float(np.max(np.abs(np.array(x['w']) - np.array(y['w'])))))
        else:
            dth = dw = float('inf')
        e0 = min(tx.min(), ty.min())
        for T in (0.2, 0.5, 1.0, 3.0):
            k = [np.array([np.exp(-(np.array(v['theta']) - e0)/T) @ np.array(v[f]) for f in ('w', 'aM', 'aM2')]) for v in (x, y)]
            p = np.array([1.0, N/2, (N/2)**2]); den = np.maximum(np.maximum(np.abs(k[1]), 1e-3*abs(k[1][0])*p), zfloor(y, e0, T)*p)
            dk = max(dk, float(np.max(np.abs(k[0] - k[1])/den)))
    print(f'{len(va)} vectors: max |d theta| {dth:.2e}, max |d w| {dw:.2e}, Krylov Z, M, M^2 at T 0.2-3: max relative deviation {dk:.2e}')
    return dth, dw, dk

def _est(rec, T):
    th, jt = Q.thermo(rec, T); mg, jm = Q.magnet(rec, T)
    full = np.array([th[2], th[3], mg[0], mg[2]])
    if jt is None:
        return full, np.zeros_like(full)
    jk = np.concatenate([jt[:, 2:4], jm[:, [0, 2]]], axis=1); R = len(jk)
    return full, np.sqrt((R - 1)/R*((jk - jk.mean(0))**2).sum(0))

def stat(a, b, exact=None, T=None):
    T = np.array(T or [0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0])
    ra, rb = json.load(open(a)), json.load(open(b)); fa, sa = _est(ra, T); fb, sb = _est(rb, T)
    fe = _est(json.load(open(exact)), T)[0] if exact else None
    names = ('C', 'S', 'M/N', 'chi')
    print(f'A = {a}\nB = {b}' + (f'\nexact = {exact}' if exact else ''))
    print('    T   ' + '  '.join(f'{n:>10s}(A) {n:>10s}(B) {"|A-B|/s":>8s}' + (f' {"|A-x|/s":>8s} {"|B-x|/s":>8s}' if exact else '') for n in names))
    z = []; ze = []
    for i, t in enumerate(T):
        row = f'{t:6.3f} '
        for q in range(4):
            s = np.hypot(sa[q, i], sb[q, i]); d = abs(fa[q, i] - fb[q, i])/s if s > 0 else (0.0 if fa[q, i] == fb[q, i] else np.inf); z.append(d)
            row += f'  {fa[q, i]:14.8f} {fb[q, i]:14.8f} {d:8.2f}'
            if exact:
                da = abs(fa[q, i] - fe[q, i])/sa[q, i] if sa[q, i] > 0 else np.inf; db = abs(fb[q, i] - fe[q, i])/sb[q, i] if sb[q, i] > 0 else np.inf
                ze += [da, db]; row += f' {da:8.2f} {db:8.2f}'
        print(row)
    z = np.array(z); print(f'A vs B: largest |A - B| / sigma {z.max():.2f}; {int((z > 2).sum())} of {len(z)} beyond 2 sigma (5 % expected by chance)')
    if exact:
        ze = np.array(ze); print(f'vs exact: largest |X - exact| / sigma_X {ze.max():.2f}; {int((ze > 2).sum())} of {len(ze)} beyond 2 sigma')
    return z, (np.array(ze) if exact else None)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('vectors', 'stat')); ap.add_argument('A'); ap.add_argument('B')
    ap.add_argument('--exact'); ap.add_argument('--T'); ap.add_argument('--n', type=int)
    a = ap.parse_args()
    if a.mode == 'vectors':
        vectors(a.A, a.B, a.n)
    else:
        stat(a.A, a.B, a.exact, [float(x) for x in a.T.split(',')] if a.T else None)
