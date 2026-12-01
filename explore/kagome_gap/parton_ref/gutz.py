"""Exact Gutzwiller projection of the U(1) Dirac mean-field states on small kagome tori, and overlaps with
exact eigenvectors.   Spin basis: bit i = 1 means site i is down.   |sigma> = prod_i c^dag_{i sigma_i}|0> (site order).
<sigma| prod_a c^dag_{alpha_a up} prod_b c^dag_{beta_b dn}|0> = eps(sigma) det[alpha(U)] det[beta(D)],
eps = (-1)^{#pairs (d,u) with d<u}."""
import sys, json, time, itertools
import numpy as np, scipy.linalg as la
from scipy.sparse.linalg import LinearOperator, eigsh
import mf, ed

def orbitals(tor, m1, m2):
    x, rank, bidx = mf.ansatz(tor); h = np.zeros((tor.N, tor.N))
    for b, k in bidx.items():
        s = (-1) ** (int(x[k]) + m1 * tor.wrap[b][0] + m2 * tor.wrap[b][1])
        h[b[0], b[1]] -= s; h[b[1], b[0]] -= s
    return la.eigh(h)

def site_lists(states, N):
    """Arrays of up-site and down-site indices (ascending) and the reordering sign for each configuration."""
    bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)
    ndown = int(bits[0].sum()); nup = N - ndown
    order = np.argsort(bits, axis=1, kind='stable')           # ups (0) first, in site order, then downs
    U = order[:, :nup].astype(np.int16); D = order[:, nup:].astype(np.int16)
    downs_before = np.cumsum(bits, axis=1) - bits             # number of downs with smaller site index
    par = ((downs_before * (1 - bits)).sum(axis=1)) & 1
    return U, D, 1.0 - 2.0 * par

def projected_gs(Phi, n, U, D, eps, chunk=100000):
    occ = Phi[:, :n]; out = np.empty(len(eps))
    for a in range(0, len(eps), chunk):
        out[a:a + chunk] = np.linalg.det(occ[U[a:a + chunk]]) * np.linalg.det(occ[D[a:a + chunk]])
    return out * eps

def ph_factors(Phi, n, U, D, eps, chunk=50000, seed=1):
    """UP[sigma,l] = eps * det[occ + {l}](U),  DOWN[sigma,k] = (signed) det[occ - {k}](D); psi_{k->l} = UP*DOWN.
    Cofactors from det(M) * M^{-1}; where M is exactly singular all the wanted minors vanish, so they are set to 0."""
    N = Phi.shape[0]; occ = Phi[:, :n]; un = Phi[:, n:]; rng = np.random.default_rng(seed)
    v = rng.standard_normal(N); r = rng.standard_normal(n)
    UP = np.empty((len(eps), N - n)); DOWN = np.empty((len(eps), n))
    sgn_k = (-1.0) ** (n - 1 + np.arange(n))
    def cof(M, pick):
        d = np.linalg.det(M); bad = np.abs(d) < 1e-11
        if bad.any(): M = M.copy(); M[bad] = np.eye(M.shape[1])
        out = d[:, None] * pick(np.linalg.inv(M)); out[bad] = 0.0
        return out
    for a in range(0, len(eps), chunk):
        Uc = U[a:a + chunk]; Dc = D[a:a + chunk]
        M = np.concatenate([occ[Uc], v[Uc][:, :, None]], axis=2)                       # (c, n+1, n+1)
        UP[a:a + chunk] = np.einsum('ca,cal->cl', cof(M, lambda X: X[:, n, :]), un[Uc]) * eps[a:a + chunk, None]
        B = np.concatenate([occ[Dc], np.broadcast_to(r, (len(Dc), 1, n))], axis=1)     # (c, n, n), last row r
        DOWN[a:a + chunk] = cof(B, lambda X: X[:, :, n - 1]) * sgn_k[None, :]
    return UP, DOWN

def span_weights(G, O):
    gw, gv = la.eigh(G); keep = gw > 1e-10 * gw[-1]; Tm = gv[:, keep] / np.sqrt(gw[keep])
    return Tm, [float(np.sum((Tm.T @ O[:, m]) ** 2)) for m in range(O.shape[1])]

def analyse(name, T1, T2, ntrip=4, ntrunc=6):
    t0 = time.time(); tor = mf.KTorus(T1, T2); N = tor.N; n = N // 2; nun = N - n
    s0 = ed.Sec(N, n, tor.bonds); nlow = 8 if N <= 18 else 4; w0, v0 = s0.lowest(k=nlow); gs = v0[:, 0]
    spin0 = [s0.splus_norm2(v0[:, m], n) for m in range(nlow)]
    U0, D0, e0 = site_lists(s0.st, N)
    rec = dict(name=name, T1=list(T1), T2=list(T2), N=N, E0=float(w0[0]), low_Sz0_levels=[float(x - w0[0]) for x in w0], low_Sz0_SS1=spin0, sectors=[]); data = []
    for (m1, m2) in itertools.product((0, 1), repeat=2):
        eps_k, Phi = orbitals(tor, m1, m2); gapmf = eps_k[n] - eps_k[n - 1]
        srec = dict(sector=[m1, m2], mf_gap=float(gapmf), mf_E_per_site=float(2 * eps_k[:n].sum() / N)); rec['sectors'].append(srec)
        if gapmf < 1e-8: srec['open_shell'] = True; continue
        psi = projected_gs(Phi, n, U0, D0, e0); nrm = np.linalg.norm(psi)
        if nrm < 1e-12: srec['projected_norm_zero'] = True; continue
        psi /= nrm; Eproj = float(psi @ s0.matvec(psi))
        srec.update(E_proj_per_site=Eproj / N, E_proj_minus_E0=Eproj - float(w0[0]), gs_overlap2=float((psi @ gs) ** 2), overlap2_with_low_Sz0_states=[float(x) for x in (v0.T @ psi) ** 2]); data.append(dict(srec=srec, psi=psi, eps=eps_k, Phi=Phi, Eproj=Eproj))
    if data:
        S = np.array([d['psi'] for d in data]); _, wt = span_weights(S @ S.T, (S @ gs)[:, None])
        rec['gs_weight_in_span_of_sectors'] = wt[0]
        _, wl = span_weights(S @ S.T, S @ v0); rec['low_Sz0_states_weight_in_span_of_sectors'] = wl
    del s0, U0, D0, e0
    s1 = ed.Sec(N, n - 1, tor.bonds); w1, v1 = s1.lowest(k=ntrip)                    # S^z = +1 sector
    rec['gap'] = float(w1[0] - w0[0]); rec['triplet_levels'] = [float(x - w0[0]) for x in w1]
    rec['triplet_SS1_minus2'] = [s1.splus_norm2(v1[:, m], n - 1) for m in range(ntrip)]
    low = [m for m in range(ntrip) if abs(w1[m] - w1[0]) < 1e-7]; rec['lowest_level_degeneracy'] = len(low)
    U1, D1, e1 = site_lists(s1.st, N)
    for d in data:
        d['UP'], d['DOWN'] = ph_factors(d['Phi'], n, U1, D1, e1)
    nb = nun * n; ns = len(data); Gall = np.zeros((ns * nb, ns * nb)); Oall = np.zeros((ns * nb, ntrip))
    for a in range(0, s1.dim, 50000):
        X = np.concatenate([(d['UP'][a:a + 50000, :, None] * d['DOWN'][a:a + 50000, None, :]).reshape(-1, nb) for d in data], axis=1)
        Gall += X.T @ X; Oall += X.T @ v1[a:a + 50000]
    Tall, wall = span_weights(Gall, Oall); rec['triplet_weights_in_union_ph_space'] = wall
    from math import comb
    rec['union_ph_rank'] = int(Tall.shape[1]); rec['dim_S1'] = comb(N, n - 1) - comb(N, n - 2)
    rec['random_baseline_weight'] = rec['union_ph_rank'] / rec['dim_S1']
    rec['lowest_level_weight_union'] = float(np.mean([wall[m] for m in low]))
    if N <= 18:
        Fall = np.zeros_like(Gall); cols = [(q, l, k) for q in range(ns) for l in range(nun) for k in range(n)]
        for c, (q, l, k) in enumerate(cols):
            y = s1.matvec(data[q]['UP'][:, l] * data[q]['DOWN'][:, k])
            Fall[:, c] = np.concatenate([(d['UP'].T @ (d['DOWN'] * y[:, None])).ravel() for d in data])
        ev = la.eigvalsh(Tall.T @ ((Fall + Fall.T) / 2) @ Tall); rec['union_ph_lowest_minus_ED_E0'] = [float(x - w0[0]) for x in ev[:4]]
    for q, d in enumerate(data):
        srec = d['srec']; eps_k = d['eps']; G = Gall[q * nb:(q + 1) * nb, q * nb:(q + 1) * nb]; O = Oall[q * nb:(q + 1) * nb]
        _, wts = span_weights(G, O)
        homo = [k for k in range(n) if abs(eps_k[k] - eps_k[n - 1]) < 1e-8]; lumo = [l for l in range(nun) if abs(eps_k[n + l] - eps_k[n]) < 1e-8]
        idx = [l * n + k for l in lumo for k in homo]
        try: _, whl = span_weights(G[np.ix_(idx, idx)], O[idx])
        except Exception: whl = [0.0] * ntrip
        # variational triplet energy in a truncated particle-hole space (ntrunc highest occupied x ntrunc lowest empty)
        tk = list(range(max(0, n - ntrunc), n)); tl = list(range(min(ntrunc, nun))); tidx = [l * n + k for l in tl for k in tk]
        F = np.zeros((len(tidx), len(tidx)))
        for c, (l, k) in enumerate([(l, k) for l in tl for k in tk]):
            y = s1.matvec(d['UP'][:, l] * d['DOWN'][:, k]); F[:, c] = (d['UP'][:, tl].T @ (d['DOWN'][:, tk] * y[:, None])).ravel()
        Gt = G[np.ix_(tidx, tidx)]; gw, gv = la.eigh(Gt); keep = gw > 1e-10 * gw[-1]; Tm = gv[:, keep] / np.sqrt(gw[keep])
        ev = la.eigvalsh(Tm.T @ ((F + F.T) / 2) @ Tm)
        srec.update(weight_lowest_level_full_ph=float(np.mean([wts[m] for m in low])), weights_full_ph=wts,
                    homo_deg=len(homo), lumo_deg=len(lumo), weight_lowest_level_homo_lumo=float(np.mean([whl[m] for m in low])),
                    trunc_ph_lowest_minus_ED_E0=float(ev[0] - w0[0]), trunc_ph_lowest_minus_Eproj=float(ev[0] - d['Eproj']))
        print(name, 'sector', srec['sector'], json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in srec.items() if a not in ('weights_full_ph', 'sector', 'overlap2_with_low_Sz0_states')}), flush=True)
    rec['seconds'] = round(time.time() - t0)
    print(name, 'SUMMARY', json.dumps({a: rec[a] for a in ('gap', 'low_Sz0_levels', 'low_Sz0_SS1', 'low_Sz0_states_weight_in_span_of_sectors', 'triplet_levels', 'lowest_level_degeneracy', 'triplet_weights_in_union_ph_space', 'union_ph_rank', 'dim_S1', 'random_baseline_weight', 'union_ph_lowest_minus_ED_E0', 'seconds') if a in rec}), flush=True)
    return rec

if __name__ == '__main__':
    CL = {'12': ((2, 0), (0, 2)), '18a': ((2, -1), (0, 3)), '18b': ((2, -2), (-2, -1)), '24': ((1, 2), (-3, 2)), '24c': ((2, 0), (0, 4)), '24x1': ((1, 1), (0, 8))}
    names = sys.argv[1:]; res = []
    for nm in names:
        res.append(analyse(nm, *CL[nm])); json.dump(res, open('gutz_%s.json' % '_'.join(names), 'w'), indent=1)
