#!/usr/bin/env python3
"""Kagome gap stage 4: the distribution of the total S_z of the part of the cylinder left of every bond, for saved states.

    sz_cut.py ENGINE_DIR Lx c out.json state.npz [state.npz ...]
    sz_cut.py check [out.json]        host engine of this checkout: YC4, 22 spins, against the state vector

Bond r lies between layers r - 1 and r; its labels (m, k) count the up spins m of layers 0 ... r-1.  The weights of the
labels (edc_dmrg_state.bond_weights; nothing is truncated, the stored state is not changed) are therefore the
distribution of  S_z^L(r) = m - (spins left of r)/2.  Output per state and bond: spins on the left, mean and variance of
S_z^L, and the probability of every value above 1e-9.

What the variance separates.  Let V0(r) be the variance in the singlet at the same bond (the fluctuation of the
background: every singlet pair cut by the bond gives +-1/2).  If the triplet is that background plus
    one object with S_z = 1 that is left of r with probability p:      mean = p,            variance = V0 + p(1 - p);
    two objects with S_z = 1/2, left of r with probabilities p1, p2,
    independent of each other:                                          mean = (p1 + p2)/2,  variance = V0 + [p1(1-p1) + p2(1-p2)]/4.
At a bond with mean 1/2 the excess variance is 1/4 for one S_z = 1 object, 0 for two S_z = 1/2 objects on the two sides
of the bond, and at most 1/8 for two independent S_z = 1/2 objects.  Assumption: the background fluctuates as in the
singlet and independently of the objects; bonds far from the magnetisation (mean 0 or 1) test it (excess should be 0)."""
import sys, os, json
import numpy as np


def cuts(eng, st):
    """Per bond r = 0 ... n: (spins left, {S_z^L: probability}, mean, variance)."""
    w = st.bond_weights(eng); sizes = [len(y) for y in eng.model.lat.layers]; left = np.concatenate([[0], np.cumsum(sizes)]); out = []
    for r in range(eng.n + 1):
        m = np.asarray(eng.bond[r].m, dtype=float); p = np.asarray(w[r], dtype=float); sz = m - left[r]/2.0; d = {}
        for s, q in zip(sz, p):
            d[float(s)] = d.get(float(s), 0.0) + float(q)
        mean = sum(s*q for s, q in d.items()); var = sum((s - mean)**2*q for s, q in d.items())
        out.append(dict(bond=r, spins_left=int(left[r]), mean=mean, var=var, total=sum(d.values()), dist={f'{s:g}': q for s, q in sorted(d.items()) if q > 1e-9}))
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
        import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_vector as vec
        lat = ed.kagome_cylinder(4, 2); model = ed.Model(lat); N = lat.N; res = []
        off = np.concatenate([[0], np.cumsum([len(y) for y in lat.layers])]).astype(int)
        for nup, K, sweeps in ((N//2 + 1, 0, 3), (N//2 + 1, 1, 3), (N//2, 0, 2)):   # few sweeps at small D: any state of the engine will do
            eng = ed.DMRG(model, nup, K, seed=1)
            for s in range(sweeps):
                eng.sweep(24, 1e-2, 1e-5)
            v = vec.to_vector(eng); P = np.abs(v)**2; P = P/P.sum(); codes = vec.sector_states(N, nup); c = cuts(eng, st); worst = 0.0
            for r, q in enumerate(c):
                up = np.array([bin(int(s) & ((1 << int(off[r])) - 1)).count('1') for s in codes]); sz = up - off[r]/2.0
                ex = {}
                for s in np.unique(sz):
                    ex[f'{s:g}'] = float(P[sz == s].sum())
                keys = set(ex) | set(q['dist']); worst = max([worst] + [abs(ex.get(k, 0.0) - q['dist'].get(k, 0.0)) for k in keys])
                assert abs(q['total'] - 1) < 1e-10 and abs(q['mean'] - float(P @ sz)) < 1e-10 and abs(q['var'] - float(P @ sz**2 - (P @ sz)**2)) < 1e-10, (r, q['mean'], float(P @ sz))
            assert worst < 1e-8, worst                                 # probabilities below 1e-9 are not written
            z = np.array(st.layer_sz(eng)); assert np.abs(np.diff([q['mean'] for q in c]) - z).max() < 1e-10
            res.append(dict(nup=nup, K=K, largest_difference_of_a_probability=worst, var=[q['var'] for q in c], mean=[q['mean'] for q in c])); print(nup, K, 'largest difference', worst, flush=True)
        if len(sys.argv) > 2:
            json.dump(res, open(sys.argv[2], 'w'), indent=1)
        print('ok'); sys.exit()
    V = sys.argv[1]; sys.path.insert(0, V)
    import edc_dmrg as ed, edc_dmrg_state as st
    Lx, c, out, files = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:]; model = ed.Model(ed.kagome_cylinder(Lx, c)); res = []
    for f in files:
        eng = st.load_state(f, model, environments=False); q = cuts(eng, st)
        res.append(dict(file=os.path.abspath(f), energy=eng.loaded['energy'], nup=int(eng.bond[eng.n].m[0]), K=int(eng.bond[eng.n].k[0]), layer_sizes=[len(y) for y in model.lat.layers], cuts=q))
        print(os.path.basename(f), 'E', eng.loaded['energy'], 'mean', ' '.join(f'{x["mean"]:+.3f}' for x in q), 'var', ' '.join(f'{x["var"]:.3f}' for x in q), flush=True)
        json.dump(dict(lattice=f'kagome cylinder YC{2*c}, {Lx} rings', states=res), open(out, 'w'), indent=1)
    print('wrote', out)
