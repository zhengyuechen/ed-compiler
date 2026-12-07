#!/usr/bin/env python3
"""What total spin on the bonds would save in one product of the layer DMRG: a count on real Schmidt spectra.

Input: a state written by state_profile.py (S_z = 0, Heisenberg), i.e. the Schmidt values of every bond by label
(number of up spins, momentum).  A multiplet of spin j of the left part appears with the same value in S_z = -j .. j,
so the number of multiplets with spin j and momentum k is  N(S_z = j, k) - N(S_z = j + 1, k), counted above a cut.

Model of one product with the effective Hamiltonian of a layer (the stacked form of edc.dmrg.layer.py; dense multiply-adds):
    left half   sum over left labels i   of  D_i * WL_i * C_i      WL_i: summed sizes of the source labels of all terms
    right half  sum over right labels j  of  R_j * WR_j * D_j      C_i, R_j: columns / rows of the layer tensor
    block Hamiltonians                       D_i^2 C_i + R_j D_j^2
With labels (S_z, k): a term changes S_z by a fixed amount, and a layer state adds its S_z.
With labels (j, k): the three components of a coupling become one reduced term that joins j' = j-1, j, j+1, and a layer
multiplet of spin j_s joins j_b = |j - j_s| .. j + j_s (every allowed j_b is a separate set of columns).
The recoupling coefficients (6j symbols) multiply whole slabs and are not counted.

Usage: su2_count.py state.npz [cut_factor]     --check: compare the (S_z, k) model with the engine's own counter"""
import sys, os, ctypes
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, edc.dmrg.layer as ed
from collections import defaultdict


def tri(tj, ts):
    return range(abs(tj-ts), tj+ts+1, 2)


def cost(nL, nR, lay, tL, tR, c, su2):
    """nL, nR: {(t, k): size} with t = 2 S_z or 2 j; lay: list of (t_s, k_s) layer states or multiplets;
    tL, tR: terms as (2 dm, dk) for S_z labels, or dk alone (rank-1 reduced terms) for SU(2)."""
    g = lambda d, t, k: d.get((t, k % c), 0) if (t >= 0 or not su2) else 0
    def src(d, t, k, terms):
        if su2:
            return sum(g(d, t2, k-dk) for dk in terms for t2 in tri(t, 2) if not (t == 0 and t2 == 0))
        return sum(g(d, t-dm, k-dk) for dm, dk in terms)
    left = right = hl = hr = size = 0
    for (t, k), D in nL.items():
        C = sum(g(nR, tb, k+ks) for ts, ks in lay for tb in (tri(t, ts) if su2 else (t+ts,)))
        left += D*src(nL, t, k, tL)*C; hl += D*D*C; size += D*C
    for (t, k), D in nR.items():
        R = sum(g(nL, ta, k-ks) for ts, ks in lay for ta in (tri(t, ts) if su2 else (t-ts,)))
        right += R*src(nR, t, k, tR)*D; hr += R*D*D
    return dict(left=left, right=right, blocks=hl+hr, total=left+right+hl+hr, size=size)


def labels(d, r, cut):
    nl = int(d['layer_sizes'][:r].sum()); tz = 2*d[f'm{r}'] - nl; k = d[f'k{r}']; s = d[f's{r}']; cnt = defaultdict(int)
    for a, b in zip(tz[s > cut].tolist(), k[s > cut].tolist()):
        cnt[(a, b)] += 1
    return dict(cnt)


def multiplets(cnt):
    out = {}; bad = 0
    for (t, k), n in cnt.items():
        if t >= 0:
            m = n - cnt.get((t+2, k), 0); bad += max(0, -m)
            if m > 0:
                out[(t, k)] = m
    return out, bad


def layer_labels(kd):
    tz = (2*kd.sm - kd.n).tolist(); k = kd.sk.tolist(); st = list(zip(tz, k)); cnt = defaultdict(int)
    for q in st:
        cnt[q] += 1
    mult = []
    for (t, kk), n in cnt.items():
        if t >= 0:
            mult += [(t, kk)]*(n - cnt.get((t+2, kk), 0))
    return st, mult


def drop_k(d):
    out = defaultdict(int)
    for (t, k), n in d.items():
        out[(t, 0)] += n
    return dict(out)


if __name__ == '__main__' and sys.argv[1] == '--check':
    lat = ed.kagome_cylinder(4, 3, tail=True); model = ed.Model(lat); E, eng, info = ed.ground_state(model, 200)
    for r in (4, 5):
        for q in range(r):
            eng.move_right(q, 200, 0.0) if q >= getattr(eng, '_at', 0) else None
        eng._at = r; p = eng.plan[r]; bl, br = eng.bond[r], eng.bond[r+1]; kd = model.kinds[model.site_kind[r]]; nl = int(lat.offset[r]); c = lat.c
        nL = {(int(2*m-nl), int(k)): int(D) for m, k, D in zip(bl.m, bl.k, bl.dims) if D}
        nR = {(int(2*m-nl-kd.n), int(k)): int(D) for m, k, D in zip(br.m, br.k, br.dims) if D}
        sL, sR = model.lstack(r), model.rstack(r+1); st, _ = layer_labels(kd)
        mdl = cost(nL, nR, st, list(zip((2*sL.dm).tolist(), sL.dk.tolist())), list(zip((2*sR.dm).tolist(), sR.dk.tolist())), c, False)
        cc = (ctypes.c_double*2)(); eng.lib.counts(cc, 1); n = p.size; U = np.empty(n); oU = np.empty(n); out = np.zeros(n); _p = lambda a: a.ctypes.data
        eng.lib.heff(p.ref, _p(eng.LH[r]), _p(eng.GL[r]), _p(eng.RH[r+1]), _p(eng.GR[r+1]), _p(eng.Q[r]), _p(eng.P[r+1]), _p(eng.M[r]), _p(out), _p(U), _p(oU))
        eng.lib.counts(cc, 0)
        print(f'layer {r} ({kd.n} spins): tensor size {p.size} (model {mdl["size"]}) | dense multiply-adds: engine {cc[0]:.4e}, model {mdl["total"]:.4e} '
              f'(left {mdl["left"]:.3e}, right {mdl["right"]:.3e}, blocks {mdl["blocks"]:.3e})')
    sys.exit()

if __name__ == '__main__':
    d = np.load(sys.argv[1]); fac = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5; sizes = d['layer_sizes'].tolist(); n = len(sizes); c = 3 if max(sizes) == 6 else max(sizes)//2
    Lx = (n+1)//2; lat = ed.kagome_cylinder(Lx, c, tail=(n % 2 == 0)); model = ed.Model(lat)
    print(f'{lat.name}, N = {lat.N}, D = {int(d["D"])}, E = {float(d["E"]):.8f}; cut = {fac} x smallest kept Schmidt value of each bond')
    for r in sorted({2*((n//2)//2), 2*((n//2)//2)+1}):                 # a ring and a layer of single spins in the middle
        cutL = fac*d[f's{r}'].min(); cutR = fac*d[f's{r+1}'].min(); kd = model.kinds[model.site_kind[r]]
        zL, zR = labels(d, r, cutL), labels(d, r+1, cutR); (jL, b1), (jR, b2) = multiplets(zL), multiplets(zR); st, mult = layer_labels(kd)
        sL, sR = model.lstack(r), model.rstack(r+1)
        tzL = list(zip((2*sL.dm).tolist(), sL.dk.tolist())); tzR = list(zip((2*sR.dm).tolist(), sR.dk.tolist()))
        tjL = [dk for dm, dk in tzL if dm == 0]; tjR = [dk for dm, dk in tzR if dm == 0]
        rows = [('S_z', cost(drop_k(zL), drop_k(zR), [(t, 0) for t, k in st], [(a, 0) for a, b in tzL], [(a, 0) for a, b in tzR], 1, False)),
                ('S_z, k', cost(zL, zR, st, tzL, tzR, c, False)),
                ('j', cost(drop_k(jL), drop_k(jR), [(t, 0) for t, k in mult], [0]*len(tjL), [0]*len(tjR), 1, True)),
                ('j, k', cost(jL, jR, mult, tjL, tjR, c, True))]
        print(f'\nlayer {r} ({kd.n} spins; {len(st)} states = {len(mult)} multiplets; terms {len(tzL)} + {len(tzR)} -> reduced {len(tjL)} + {len(tjR)})')
        print(f'  bond {r}: {sum(zL.values())} states = {sum(jL.values())} multiplets (largest label {max(zL.values())} / {max(jL.values())}; multiplets by 2j: '
              f'{dict(sorted(drop_k(jL).items()))}); bond {r+1}: {sum(zR.values())} = {sum(jR.values())}; broken multiplets at the cut: {b1+b2}')
        base = rows[1][1]['total']
        for name, v in rows:
            print(f'  labels {name:7s}: multiply-adds {v["total"]:.3e} (left {v["left"]:.2e}, right {v["right"]:.2e}, blocks {v["blocks"]:.2e}) | '
                  f'tensor {v["size"]:.3e} numbers | against (S_z, k): {base/v["total"]:.2f} x fewer multiply-adds, {rows[1][1]["size"]/v["size"]:.2f} x smaller tensor')
