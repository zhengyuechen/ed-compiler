#!/usr/bin/env python3
"""Kagome gap stage 4: the distribution of the total S_z left of every bond in the Ritz states of a subspace of saved
states (the combinations whose energies and symmetric profiles are reported), cross terms between the states included.

    sz_cut_ritz.py ENGINE_DIR Lx c ritz.json out.json state.npz [state.npz ...]     files = the states of ritz.json, same order
    sz_cut_ritz.py ENGINE_DIR Lx c none out.json state.npz [...]                    without a subspace file: overlaps, pair elements, single states
    ... out.json prior=old_out.json state.npz [...]                                 pairs of states named in old_out.json are copied from it
    sz_cut_ritz.py check                                                            host engine of this checkout, YC4 22 spins

P_m(r) = projector on "m up spins in the layers left of bond r".  The label m of bond r is that number in both states, so
with the overlap of a and b split at bond r into a left and a right part per label i (edc_dmrg_combine.mixed_layer_sz),
    <a|P_m(r)|b> = sum over labels i with m_i = m of <OL[r]_i, OR[r]_i>,        sum over m = <a|b>.
For the Ritz state k with coefficients v (columns of ritz_vectors, v^T S v = 1):  P_k(S_z^L = m - spins left / 2) = v^T W_m(r) v.
Output: W for every pair, bond and m; per Ritz state (the lowest five) and per single state: distribution, mean, variance
at every bond.  Checks written: max |sum_m W - S| against the S of ritz.json, and the layer profile of each Ritz state
from the means against ritz_layer_sz."""
import sys, os, json
import numpy as np


def mixed_cut(eng, s, cb, np_=np):
    """{m: <a|P_m(r)|b>} for every bond r = 0 ... n; b = the state held by eng (tensors), a = the Stored state s."""
    xp = cb._xp(eng); n = eng.n
    for r in range(n):
        s.grow_left(eng, r, eng.M[r])
    for r in range(n-1, 0, -1):
        s.grow_right(eng, r, eng.M[r])
    s.OR[0] = None; out = []
    ov = float(sum(float(xp.sum(s.OL[n][i])) for i in range(len(s.OL[n])) if s.OL[n][i].size))
    for r in range(n+1):
        d = {}
        if r == 0:
            d[0] = ov
        elif r == n:
            for i in range(len(s.OL[n])):
                if s.OL[n][i].size:
                    m = int(eng.bond[n].m[i]); d[m] = d.get(m, 0.0) + float(xp.sum(s.OL[n][i]))
        else:
            L, R = s.OL[r], s.OR[r]
            for i in range(len(L)):
                if L[i].size:
                    m = int(eng.bond[r].m[i]); d[m] = d.get(m, 0.0) + float(xp.sum(L[i]*R[i]))
        out.append(d)
    return out, ov


def pair_table(model, files, ed, st, cb, Stored, log=print, prior=None):
    """W[r][m] = m x m matrix of <a|P_m(r)|b> over the states."""
    k = len(files); h0 = st.read_head(files[0]); eng = ed.DMRG(model, h0['nup'], h0['K']); xp = cb._xp(eng); stored = [Stored(eng, f, 0.0, xp) for f in files]
    W = [dict() for r in range(eng.n+1)]; S = np.zeros((k, k))
    names = [os.path.basename(f)[:-4] for f in files]; pi = {i: prior['names'].index(nm) for i, nm in enumerate(names) if prior and nm in prior['names']}
    for b in range(k):
        todo = [a for a in range(b+1) if not (a in pi and b in pi)]
        for a in range(b+1):                                           # pairs of an earlier output (prior=): copied
            if a in pi and b in pi:
                S[a, b] = S[b, a] = prior['S'][pi[a]][pi[b]]
                for r in range(eng.n+1):
                    for m, M in prior['W'][r].items():
                        W[r].setdefault(int(m), np.zeros((k, k))); W[r][int(m)][a, b] = W[r][int(m)][b, a] = M[pi[a]][pi[b]]
        if not todo:
            continue
        f = np.load(files[b], allow_pickle=False); st.install(eng, [f[f'd{r}'] for r in range(eng.n+1)], [f[f'M{r}'] for r in range(eng.n)], 0, environments=False)
        for a in todo:
            cut, ov = mixed_cut(eng, stored[a], cb); S[a, b] = S[b, a] = ov
            for r, d in enumerate(cut):
                for m, x in d.items():
                    W[r].setdefault(m, np.zeros((k, k))); W[r][m][a, b] = W[r][m][b, a] = x
            log(f'<{a}|P_m|{b}>: overlap {ov:+.8f}', flush=True)
    return W, S, [len(y) for y in model.lat.layers]


def dists(W, sizes, v):
    left = np.concatenate([[0], np.cumsum(sizes)]); out = []
    for r, Wr in enumerate(W):
        d = {m - left[r]/2.0: float(v @ M @ v) for m, M in Wr.items()}; tot = sum(d.values()); mean = sum(s*q for s, q in d.items())/tot
        var = sum((s - mean)**2*q for s, q in d.items())/tot
        out.append(dict(bond=r, spins_left=int(left[r]), total=tot, mean=mean, var=var, dist={f'{s:g}': q/tot for s, q in sorted(d.items()) if abs(q) > 1e-9}))
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
        import tempfile, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_combine as cb, edc_dmrg_vector as vec
        from edc_dmrg_excited import Stored
        lat = ed.kagome_cylinder(4, 2); model = ed.Model(lat); N = lat.N; off = np.concatenate([[0], np.cumsum([len(y) for y in lat.layers])]).astype(int); tmp = tempfile.mkdtemp()
        for nup, K in ((N//2 + 1, 0), (N//2 + 1, 1)):
            files, vs = [], []
            for seed in (1, 2, 3):                                     # three different, not converged states of one sector
                eng = ed.DMRG(model, nup, K, seed=seed)
                for s in range(seed):
                    eng.sweep(16, 1e-2, 1e-4)
                f = os.path.join(tmp, f's{nup}_{K}_{seed}.npz'); st.save_state(eng, f); files.append(f); v = vec.to_vector(eng); vs.append(v/np.linalg.norm(v))
            W, S, sizes = pair_table(model, files, ed, st, cb, Stored, log=lambda *a, **k: None)
            pr = dict(names=[os.path.basename(f)[:-4] for f in files[:2]], S=S[:2, :2].tolist(), W=[{str(m): M[:2, :2].tolist() for m, M in Wr.items()} for Wr in W])
            W2, S2, _ = pair_table(model, files, ed, st, cb, Stored, log=lambda *a, **k: None, prior=pr)
            assert np.abs(S2 - S).max() < 1e-13 and all(np.abs(W2[r][m] - W[r][m]).max() < 1e-13 for r in range(len(W)) for m in W[r]), 'prior= reuse changes the result'
            Sx = np.array([[np.vdot(a, b) for b in vs] for a in vs]); assert np.abs(Sx.imag).max() < 1e-10 and np.abs(S - Sx.real).max() < 1e-10, np.abs(S - Sx.real).max()
            c = np.array([0.7, -0.5, 0.3]); c = c/np.sqrt(c @ S @ c); psi = sum(x*v for x, v in zip(c, vs)); P = np.abs(psi)**2; assert abs(P.sum() - 1) < 1e-10
            codes = vec.sector_states(N, nup); worst = 0.0
            for r, q in enumerate(dists(W, sizes, c)):
                sz = np.array([bin(int(s) & ((1 << int(off[r])) - 1)).count('1') for s in codes]) - off[r]/2.0
                ex = {f'{s:g}': float(P[sz == s].sum()) for s in np.unique(sz)}
                worst = max([worst] + [abs(ex.get(k, 0.0) - q['dist'].get(k, 0.0)) for k in set(ex) | set(q['dist'])]); assert abs(q['total'] - 1) < 1e-10
            print(nup, K, 'overlaps of the three states', np.round(S[np.triu_indices(3, 1)], 4).tolist(), 'largest difference of a probability', worst, flush=True); assert worst < 1e-8
        print('ok'); sys.exit()
    V = sys.argv[1]; sys.path.insert(0, V)
    import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_combine as cb
    from edc_dmrg_excited import Stored
    Lx, c, rz, out, files = int(sys.argv[2]), int(sys.argv[3]), (None if sys.argv[4] == 'none' else json.load(open(sys.argv[4]))), sys.argv[5], sys.argv[6:]
    prior = next((json.load(open(x[6:])) for x in files if x.startswith('prior=')), None); files = [x for x in files if not x.startswith('prior=')]
    names = [os.path.basename(f)[:-4] for f in files]; assert rz is None or names == rz['names'][:len(names)], (names, rz['names'])
    model = ed.Model(ed.kagome_cylinder(Lx, c)); W, S, sizes = pair_table(model, files, ed, st, cb, Stored, prior=prior); k = len(files)
    if rz is None:                                                     # no subspace file yet: overlaps, pair matrix elements and the single states only
        res = dict(names=names, layer_sizes=sizes, S=S.tolist(), W=[{str(m): M.tolist() for m, M in Wr.items()} for Wr in W], single=[])
        for a in range(k):
            e = np.zeros(k); e[a] = 1.0; res['single'].append(dict(name=names[a], cuts=dists(W, sizes, e)))
        json.dump(res, open(out, 'w')); print('overlaps'); print(np.array2string(S, precision=5, suppress_small=True, max_line_width=250)); print('wrote', out); sys.exit()
    S0 = np.array(rz['S'])[:k, :k]; H0 = np.array(rz['H'])[:k, :k]; w, U = np.linalg.eigh(S0); keep = w > 1e-6; X = U[:, keep]/np.sqrt(w[keep]); lev, C = np.linalg.eigh(X.T @ H0 @ X); vecs = X @ C
    res = dict(names=names, layer_sizes=sizes, S=S.tolist(), S_difference_from_ritz_file=float(np.abs(S - S0).max()), levels=lev.tolist(), vectors=vecs.tolist(),
               W=[{str(m): M.tolist() for m, M in Wr.items()} for Wr in W], ritz=[], single=[])
    for j in range(min(5, len(lev))):
        q = dists(W, sizes, vecs[:, j]); res['ritz'].append(dict(level=float(lev[j]), cuts=q))
        print(f'Ritz state {j}: {lev[j]:.8f}  mean ' + ' '.join(f'{x["mean"]:+.3f}' for x in q) + '  var ' + ' '.join(f'{x["var"]:.3f}' for x in q), flush=True)
    for a in range(k):
        e = np.zeros(k); e[a] = 1.0; res['single'].append(dict(name=names[a], cuts=dists(W, sizes, e)))
    if 'ritz_layer_sz' in rz and len(rz['names']) == k:
        res['profile_difference_from_ritz_file'] = float(max(np.abs(np.diff([x['mean'] for x in res['ritz'][j]['cuts']]) - np.array(rz['ritz_layer_sz'][j])).max() for j in range(len(res['ritz']))))
    json.dump(res, open(out, 'w')); print('max |S - S(ritz file)|', res['S_difference_from_ritz_file'], 'profile difference', res.get('profile_difference_from_ritz_file')); print('wrote', out)
