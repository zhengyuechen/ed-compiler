#!/usr/bin/env python3
"""One DMRG state of a kagome YC cylinder, and what it looks like bond by bond.

For the lowest state of a sector (S_z, K): the energy, then for every bond between layers the Schmidt values of every
label (number of up spins and momentum of everything to the left), and from the label weights the magnetisation of every
layer: <S_z of the left part> at a bond is sum_labels (m - n_left/2) * weight(label), and a layer holds the difference
between its two bonds.  The Schmidt values per (m, k) are what the SU(2) count needs: a multiplet of spin S shows up as
the same value in m = -S .. S.

Usage: state_profile.py Lx c D nup K out.npz [tail] [seed]"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, edc.dmrg.layer as ed

Lx, c, D, nup, K, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
tail = len(sys.argv) > 7 and sys.argv[7] == 'tail'; seed = int(sys.argv[8]) if len(sys.argv) > 8 else 0
lat = ed.kagome_cylinder(Lx, c, tail=tail); model = ed.Model(lat, Delta=1.0)
E, eng, info = ed.ground_state(model, D, nup=nup, K=K, seed=seed)
print(f'{lat.name} N={lat.N} nup={nup} K={K} D={D} seed={seed}: E = {E:.10f} | {info["time"]:.1f} s | products {info["products"]}', flush=True)
n = eng.n; rec = dict(E=E, D=D, nup=nup, K=K, N=lat.N, seconds=info['time'], products=info['products'], layer_sizes=[len(y) for y in lat.layers])
mleft = []
for r in range(n):                                                     # centre at layer r: Schmidt values of bond r from the blocks of M[r]
    p = eng.plan[r]; b = eng.bond[r]; M = eng.M[r]; ms, ks, sv = [], [], []
    for i in np.nonzero((p.DL > 0) & (p.C > 0))[0]:
        s = np.linalg.svd(M[p.Moff[i]:p.Moff[i+1]].reshape(p.DL[i], p.C[i]), compute_uv=False)
        ms += [int(b.m[i])]*len(s); ks += [int(b.k[i])]*len(s); sv += s.tolist()
    ms, ks, sv = np.array(ms), np.array(ks), np.array(sv); w = sv**2; w /= w.sum()
    rec[f'm{r}'] = ms; rec[f'k{r}'] = ks; rec[f's{r}'] = sv; mleft.append(float((ms*w).sum()))
    if r < n-1:
        eng.move_right(r, D, 0.0)
mleft.append(float(nup)); nl = np.concatenate([[0], np.cumsum(rec['layer_sizes'])])
rec['sz_layer'] = np.diff(mleft) - np.diff(nl)/2.0                    # <S_z> of every layer
np.savez_compressed(out, **rec)
print('  <S_z> per layer:', ' '.join(f'{x:+.3f}' for x in rec['sz_layer']), '| sum', f'{rec["sz_layer"].sum():+.4f}', flush=True)
