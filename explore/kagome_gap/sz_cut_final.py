#!/usr/bin/env python3
"""Kagome gap stage 4.4: stored 128-spin K = 1 states and their Ritz levels against the 104-spin B-type level.
Run in results/2026-11-24_stage4/physics/sz_cut:

    sz_cut_final.py szritz_128_K1_NN.json [ritz=ritz128_K1_MM.json] [out=file.md] key [key ...]

States are addressed by name (key = a substring of the file name; key' = its mirror image, name + _M).  Old space: A, A',
C, random, random', N, N' (seven) and with T, T' (the sweep-30 state of the orthogonal search; nine).
Per key: weight inside the old seven-/nine-state spaces, span{T, T'}, span{C}; central bond (10): mean, variance minus
the singlet Ritz state; d_TV to the 104 reference (level 0 of {B, B', A, A'}; bonds 6-11 against 8-13) at the central
bond and averaged over the six bonds; S_z of the central 32 spins; left-half S_z; the same for the equal-weight
probability mixture with the mirror image and, when the mirror image is in the file, for the two normalised
combinations state +- image.  With ritz=: every level of that subspace (states matched by name): gap, weight of
span{key, key'} for the first key and of its new directions (key and key' minus their projections on the old nine-state
space;), and the same central quantities."""
import sys, json
import numpy as np
args = sys.argv[1:]; T = json.load(open(args[0])); opt = dict(a.split('=', 1) for a in args[1:] if '=' in a and a.split('=')[0] in ('ritz', 'out')); keys = [a for a in args[1:] if not (a.startswith('ritz=') or a.startswith('out='))]
A = json.load(open('szritz_104_K1.json')); rzA = json.load(open('../../104_BL/bl_K1.json')); SG = json.load(open('szritz_128_S.json'))['ritz'][0]; Sg = SG['cuts']; ES = SG['level']
S = np.array(T['S']); names = T['names']; k = len(names); W = [{int(m): np.array(M) for m, M in Wr.items()} for Wr in T['W']]; left = np.concatenate([[0], np.cumsum(T['layer_sizes'])]); n = len(T['layer_sizes'])
SA = np.array(rzA['S']); HA = np.array(rzA['H']); w, U = np.linalg.eigh(SA); X = U/np.sqrt(w); _, C = np.linalg.eigh(X.T @ HA @ X); ref = (X @ C)[:, 0]
WA = [{int(m): np.array(M) for m, M in Wr.items()} for Wr in A['W']]; leftA = np.concatenate([[0], np.cumsum(A['layer_sizes'])])
L = []


def say(x=''):
    print(x); L.append(x)


def dist(Wl, lf, v, r):
    q = {m - lf[r]/2.0: float(v @ M @ v) for m, M in Wl[r].items()}; t = sum(q.values()); return {s: x/t for s, x in q.items()}


mean = lambda d: sum(s*x for s, x in d.items())
tv = lambda p, q: 0.5*sum(abs(p.get(s, 0) - q.get(s, 0)) for s in set(p) | set(q))
REF = [dist(WA, leftA, ref, 8 + t) for t in range(-2, 4)]


def find(key):
    m = [i for i, x in enumerate(names) if key in x and not x.endswith('_M')]; assert len(m) == 1, (key, m); return m[0]


def image(i):
    return names.index(names[i] + '_M') if names[i] + '_M' in names else None


def weight(idx, v):
    t = S[idx, :] @ v; return float(t @ np.linalg.solve(S[np.ix_(idx, idx)], t))/float(v @ S @ v)


def central(v, mix=False):
    ds = [dist(W, left, v, 10 + t) for t in range(-2, 4)]
    if mix:                                                            # equal-weight probabilities of the state and its mirror image
        dm = [{1.0 - s: x for s, x in dist(W, left, v, n - (10 + t)).items()} for t in range(-2, 4)]; ds = [{s: 0.5*(p.get(s, 0) + q.get(s, 0)) for s in set(p) | set(q)} for p, q in zip(ds, dm)]
    d = [tv(p, q) for p, q in zip(ds, REF)]; mu = mean(ds[2]); var = sum((s - mu)**2*x for s, x in ds[2].items())
    c32 = (mean(dist(W, left, v, 13)) - mean(dist(W, left, v, 8))); c32 = c32 if not mix else 0.5*(c32 + (mean(dist(W, left, v, n - 8)) - mean(dist(W, left, v, n - 13))))
    half = (mean(dist(W, left, v, 10)) + mean(dist(W, left, v, 11)))/2
    return f'{mu:.4f} | {var - Sg[10]["var"]:+.6f} | {d[2]:.6f} | {np.mean(d):.6f} | {c32:.6f} | {("0.5000" if mix else f"{half:.4f}")}'


old7 = [find(x) for x in ('K1_A_4683348', 'K1_C_', 'K1_random_', 't128_B_4685286')]; old7 = sorted(old7 + [image(i) for i in old7 if image(i) is not None]); tt = [find('o128_B_4685752')]; tt += [image(tt[0])]; old9 = sorted(old7 + tt); cc = [find('K1_C_')]
say(f'104 reference: level 0 of {{B, B\', A, A\'}}; central 32 spins {mean(dist(WA, leftA, ref, 11)) - mean(dist(WA, leftA, ref, 6)):.6f}'); say()
say("| state | weight in the old seven | old nine | span{T, T'} | span{C} |"); say('|---|---|---|---|---|')
for key in keys:
    a = find(key); e = np.zeros(k); e[a] = 1; say(f'| {names[a]} | {weight(old7, e):.8f} | {weight(old9, e):.8f} | {weight(tt, e):.8f} | {weight(cc, e):.8f} |')
say(); say('| state | mean S_z left of the central bond | central dV | d_TV, central bond | d_TV, six bonds | central 32 spins | left half |'); say('|---|---|---|---|---|---|---|')
for key in keys:
    a = find(key); e = np.zeros(k); e[a] = 1; say(f'| {names[a]} | {central(e)} |'); say(f'| {names[a]}, equal-weight mixture with its mirror image | {central(e, True)} |'); b = image(a)
    if b is not None:
        for sg, nm in ((1.0, '+'), (-1.0, '-')):
            v = np.zeros(k); v[a] = 1; v[b] = sg; v = v/np.sqrt(v @ S @ v); say(f'| {names[a]} {nm} mirror image (overlap of the two {S[a, b]:+.5f}) | {central(v)} |')
if 'ritz' in opt:
    rz = json.load(open(opt['ritz'])); idx = [names.index(x) for x in rz['names']]; Sr = np.array(rz['S']); H = np.array(rz['H']); assert np.abs(Sr - S[np.ix_(idx, idx)]).max() < 1e-9, np.abs(Sr - S[np.ix_(idx, idx)]).max()
    w, U = np.linalg.eigh(Sr); keep = w > 1e-6; X = U[:, keep]/np.sqrt(w[keep]); lev, Cc = np.linalg.eigh(X.T @ H @ X); V = X @ Cc; f = [find(keys[0])]; f += [image(f[0])]
    say(); say(f'Levels of {opt["ritz"]} ({len(idx)} states; S agrees to {np.abs(Sr - S[np.ix_(idx, idx)]).max():.1e}); F = {names[f[0]]}'); say()
    Rm = []                                                            # F and F' minus their projections on the old nine-state space
    for a in f:
        c = np.zeros(k); c[a] = 1.0; c[old9] -= np.linalg.solve(S[np.ix_(old9, old9)], S[old9, a]); Rm.append(c)
    Rm = np.array(Rm).T; GR = Rm.T @ S @ Rm; say(f'weight of F, F\' outside the old nine-state space: {GR[0, 0]:.6f}, {GR[1, 1]:.6f}; new = the span of these two remainders'); say()
    def wnew(v):
        t = Rm.T @ S @ v; return float(t @ np.linalg.solve(GR, t))
    say("| level | E | gap | weight of the new directions | weight of span{F, F'} | span{T, T'} | old seven | mean | central dV | d_TV, central bond | d_TV, six bonds | central 32 spins | left half |"); say('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for j in range(len(lev)):
        v = np.zeros(k); v[idx] = V[:, j]; say(f'| {j} | {lev[j]:.7f} | {lev[j]-ES:.6f} | {wnew(v):.4f} | {weight(f, v):.4f} | {weight(tt, v):.4f} | {weight(old7, v):.4f} | {central(v)} |')
if 'out' in opt:
    open(opt['out'], 'w').write('\n'.join(L) + '\n')
