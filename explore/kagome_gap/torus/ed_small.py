#!/usr/bin/env python3
"""Kagome gap stage 6 (periodic tori): exact diagonalisation of small tori, for the questions
  (1) energy, total spin and momentum of the lowest levels with S_z = 0 and S_z = 1;
  (2) how much of the weight of a local spin probe acting on the ground state lies on the lowest triplet level.

    ed_small.py p,q,r,s out.json [nev=24]

Basis: all states of fixed S_z (no symmetry used, so nothing is assumed about the sectors); scipy eigsh, lowest nev levels.
Total spin from <S^2>.  Momentum: inside every degenerate level the translations by a1 and a2 are diagonalised; a momentum
is written (k1, k2) with the eigenvalue of the translation by a_j equal to exp(2 pi i k_j).
Probes O = sum_i c_i S^+_i (a local spin flip; O|0> has S = 1, S_z = 1 when the ground state |0> is a singlet): one site; the
sum over an up triangle; the sum and the alternating sum over a hexagon; sum and difference on a bond.  Share of a level =
sum over its states |<n|O|0>|^2 / <0|O^+ O|0>, read in the sector S_z = 1; the same number holds for S^z in place of S^+."""
import sys, json, itertools
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from torus_geom import torus

p, q, r, s = map(int, sys.argv[1].split(',')); out = sys.argv[2]; kw = dict(a.split('=') for a in sys.argv[3:]); nev = int(kw.get('nev', 24))
t = torus((p, q), (r, s)); N = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]; T1, T2 = t['translate_a1'], t['translate_a2']


def sector(nup):
    states = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); states.sort()
    return states, {int(x): k for k, x in enumerate(states)}


def hamiltonian(states):
    n = len(states); diag = np.zeros(n); rows, cols = [], []
    for i, j in bonds:
        bi, bj = (states >> i) & 1, (states >> j) & 1; diag += np.where(bi == bj, 0.25, -0.25)
        flip = np.nonzero(bi != bj)[0]; rows.append(flip); cols.append(np.searchsorted(states, states[flip] ^ ((1 << i) | (1 << j))))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.full(len(rows), 0.5), (rows, cols)), shape=(n, n)) + sp.diags(diag)


def permute(states, perm):                                            # the image of site i is site perm[i]: basis state -> basis state
    img = np.zeros_like(states)
    for i in range(N):
        img |= ((states >> i) & 1) << perm[i]
    return np.searchsorted(states, img)


def sz(states, i):
    return ((states >> i) & 1) - 0.5


def levels(nup):
    states, _ = sector(nup); H = hamiltonian(states); k = min(nev, len(states) - 2)
    if len(states) <= 6000:
        w, v = np.linalg.eigh(H.toarray()); w, v = w[:k], v[:, :k]
    else:
        w, v = sla.eigsh(H, k=k, which='SA', tol=1e-12, ncv=max(4*k, 80)); o = np.argsort(w); w, v = w[o], v[:, o]
    return states, H, w, v


def total_spin(states, vec):                                          # <S^2> = <S_z^2> + <S_z> + <S^- S^+>
    m = bin(int(states[0])).count('1') - N/2; acc = 0.0
    for i in range(N):
        for j in range(N):
            bi, bj = (states >> i) & 1, (states >> j) & 1
            if i == j:
                acc += float(vec[bi == 0] @ vec[bi == 0])
            else:
                idx = np.nonzero((bi == 1) & (bj == 0))[0]            # S^-_i S^+_j |..1_i..0_j..> = |..0_i..1_j..>
                tgt = np.searchsorted(states, states[idx] ^ ((1 << i) | (1 << j))); acc += float(vec[tgt] @ vec[idx])
    return m*m + m + acc


def groups(w, tol=1e-8):
    g, cur = [], [0]
    for k in range(1, len(w)):
        if w[k] - w[cur[-1]] < tol: cur.append(k)
        else: g.append(cur); cur = [k]
    return g + [cur]                                                  # the last group may be cut by nev


def momenta(states, V):
    P1, P2 = permute(states, T1), permute(states, T2)
    def mat(P):                                                       # <a|T|b>: T|x> = |P x>
        TV = np.zeros_like(V); TV[P] = V; return V.T @ TV
    M1, M2 = mat(P1), mat(P2); rng = np.random.default_rng(1); c = rng.normal(size=2) + 1j*rng.normal(size=2)
    ev, U = np.linalg.eig(c[0]*M1 + c[1]*M2); res = []
    for k in range(len(ev)):
        u = U[:, k]; res.append((float(np.angle(u.conj() @ M1 @ u/(u.conj() @ u))/(2*np.pi)) % 1.0, float(np.angle(u.conj() @ M2 @ u/(u.conj() @ u))/(2*np.pi)) % 1.0))
    res = [(round(a, 4) % 1.0, round(b, 4) % 1.0) for a, b in res]; cnt = {}
    for m in res: cnt[m] = cnt.get(m, 0) + 1
    return [dict(k=list(m), states=n) for m, n in sorted(cnt.items())]


res = dict(name=t['name'], N=N, T1=[p, q], T2=[r, s], sectors={})
keep = {}
for nup in (N//2, N//2 + 1):
    states, H, w, v = levels(nup); g = groups(w)[:-1][:8]; lv = []
    for idx in g:
        V = v[:, idx]; lv.append(dict(E=float(w[idx[0]]), degeneracy_in_this_Sz=len(idx), S2=[round(total_spin(states, V[:, k]), 6) for k in range(min(len(idx), 3))], momenta=momenta(states, V)))
    res['sectors'][f'Sz={nup - N//2}'] = lv; keep[nup] = (states, w, v, g)
    print(f'S_z = {nup - N//2}: ' + '; '.join(f'{l["E"]:.9f} x{l["degeneracy_in_this_Sz"]} S(S+1)={l["S2"][0]:.3f} k={[tuple(m["k"]) for m in l["momenta"]]}' for l in lv[:6]), flush=True)
states, w, v, g = keep[N//2]; E0 = w[0]; psi0 = v[:, 0]; assert len(g[0]) == 1, 'degenerate ground level: the probe shares below would depend on the state chosen'
trip = next(l for l in res['sectors']['Sz=1'] if abs(l['S2'][0] - 2) < 1e-3); Et = trip['E']
res['E0'] = float(E0); res['lowest_triplet'] = trip; res['gap'] = float(Et - E0)
cell = t['cell']; sub = t['sublattice']
site0 = next(i for i in range(N) if sub[i] == 0); c0 = cell[site0]; up = [i for i in range(N) if cell[i] == c0]
nb = {i: set() for i in range(N)}
for i, j in bonds: nb[i].add(j); nb[j].add(i)
def find_hexagon():                                                   # a closed loop of six sites, consecutive ones bonded, the others not
    def grow(path):
        if len(path) == 6:
            return path if path[0] in nb[path[-1]] and all(path[a] not in nb[path[b]] for a in range(6) for b in range(a + 2, 6) if (a, b) != (0, 5)) else None
        for x in sorted(nb[path[-1]]):
            if x not in path and all(x not in nb[y] for y in path[:-1] if not (len(path) == 5 and y == path[0])):
                got = grow(path + [x])
                if got: return got
        return None
    return grow([site0])
hexa = find_hexagon(); j0 = sorted(nb[site0])[0]
probes = {'one site': {site0: 1.0}, 'up triangle (sum)': {i: 1.0 for i in up}, 'bond (difference)': {site0: 1.0, j0: -1.0}, 'bond (sum)': {site0: 1.0, j0: 1.0}}
if hexa: probes['hexagon (sum)'] = {i: 1.0 for i in hexa}; probes['hexagon (alternating)'] = {i: (-1.0)**k for k, i in enumerate(hexa)}
res['probes'] = {}; st1, w1, v1, g1 = keep[N//2 + 1]
for name, c in probes.items():                                        # O = sum c_i S^+_i takes |0> into the sector S_z = 1, where the triplet is the lowest level
    phi = np.zeros(len(st1))
    for i, x in c.items():
        src = np.nonzero(((states >> i) & 1) == 0)[0]; np.add.at(phi, np.searchsorted(st1, states[src] | (1 << i)), x*psi0[src])
    W = float(phi @ phi); amp = v1.T @ phi; rows = []
    for idx in g1[:12]:
        sh = float((amp[idx]**2).sum()/W) if W > 1e-14 else 0.0
        if sh > 1e-12: rows.append(dict(E_above_ground=float(w1[idx[0]] - E0), share=sh))
    tl = next((x['share'] for x in rows if abs(x['E_above_ground'] - (Et - E0)) < 1e-7), 0.0)
    res['probes'][name] = dict(sites=len(c), W=W, share_of_lowest_triplet=tl, levels=rows)
    print(f'probe {name:22s} <O+ O> = {W:.6f}  share of the lowest triplet level = {tl:.6f}  lowest levels with weight: ' + ', '.join(f'{x["E_above_ground"]:.6f} ({x["share"]:.4f})' for x in rows[:5]), flush=True)
# The one-site probe on every site: O = S^+_i, denominator <0|S^-_i S^+_i|0> (= 1/2 for a singlet ground state), numerator
# summed over all states of the lowest triplet level in the sector S_z = 1.
lvl = v1[:, g1[0]]; per = []
for i in range(N):
    phi = np.zeros(len(st1)); src = np.nonzero(((states >> i) & 1) == 0)[0]; np.add.at(phi, np.searchsorted(st1, states[src] | (1 << i)), psi0[src])
    W = float(phi @ phi); a = lvl.T @ phi; per.append(dict(site=i, cell=cell[i], sublattice=sub[i], denominator=W, numerator=float(a @ a), share=float(a @ a)/W, amplitudes=a.tolist()))
res['one_site_all'] = per; cls = {}
for x in per: cls.setdefault(round(x['share'], 12), []).append(x['site'])
res['one_site_classes'] = [dict(share=k, sites=v_) for k, v_ in sorted(cls.items())]
print(f'one-site probe on every site: states of the lowest triplet level summed: {len(g1[0])}; classes by share: ' + '; '.join(f'{len(v_)} sites with share {k:.12f} (sites {v_})' for k, v_ in sorted(cls.items())), flush=True)
# Selection rules: every automorphism g of the bond graph that leaves the probed site in place commutes with S^+_site, so
# <n|S^+|0> = <n|g^-1 S^+ g|0> vanishes unless n and the ground state have the same eigenvalue of g.
if kw.get('rule', '0') == '1':
    import networkx as nx
    gr = nx.Graph(); gr.add_edges_from(bonds); auts = [[m[i] for i in range(N)] for m in nx.algorithms.isomorphism.GraphMatcher(gr, gr).isomorphisms_iter()]
    def apply(st, perm, V):
        P = permute(st, perm); out_ = np.zeros_like(V); out_[P] = V; return out_
    det = p*s - q*r; off = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]
    def canon(x, y): return ((x*s - y*r)*(1 if det > 0 else -1) % abs(det), (p*y - q*x)*(1 if det > 0 else -1) % abs(det))
    lab = {(canon(*cell[i]), sub[i]): i for i in range(N)}
    def c2_about(i0):                                                 # the rotation by 180 degrees about site i0, from the geometry
        r0 = np.array(cell[i0], float) + off[sub[i0]]; out_ = [None]*N
        for i in range(N):
            rr = 2*r0 - (np.array(cell[i], float) + off[sub[i]]); a_ = next(a for a in range(3) if np.allclose(((rr - off[a]) + 0.5) % 1, 0.5, atol=1e-9))
            c = np.round(rr - off[a_]).astype(int); out_[i] = lab[(canon(int(c[0]), int(c[1])), a_)]
        return out_
    orbits = []; left = set(range(N))                                 # classes of sites under all automorphisms of the bond graph
    while left:
        i = min(left); orb = sorted({a[i] for a in auts}); orbits.append(orb); left -= set(orb)
    res['bond_graph_automorphisms'] = len(auts); res['site_orbits_under_automorphisms'] = orbits; res['one_site_selection_rules'] = []
    print(f'bond graph: {len(auts)} automorphisms; orbits of sites: {orbits}')
    for orb in orbits:
        i0 = orb[0]; c2 = c2_about(i0); stab = [a for a in auts if a[i0] == i0]; rules = []
        for perm in stab:
            if perm == list(range(N)): continue
            lam0 = float(psi0 @ apply(states, perm, psi0)); ev = np.linalg.eigvals(lvl.T @ apply(st1, perm, lvl)); ev = ev[np.lexsort((ev.imag, ev.real))]
            order = next(k for k in range(1, 49) if (np.linalg.matrix_power(np.eye(N)[perm], k) == np.eye(N)).all())
            rules.append(dict(permutation=perm, is_C2_about_the_site=perm == c2, order=order, fixed_sites=[i for i in range(N) if perm[i] == i], ground_state_eigenvalue=round(lam0, 9),
                              lowest_triplet_level_eigenvalues=[[round(float(z.real), 9), round(float(z.imag), 9)] for z in ev], forbids=bool(abs(abs(lam0) - 1) < 1e-6 and np.abs(ev - lam0).min() > 1e-6)))
        res['one_site_selection_rules'].append(dict(representative=i0, cell=cell[i0], sublattice=sub[i0], sites=orb, share=per[i0]['share'], stabiliser_order=len(stab), operations=rules))
        print(f'site {i0} (cell {cell[i0]}, sublattice {sub[i0]}; class of {len(orb)} sites, share {per[i0]["share"]:.12f}): {len(stab)} automorphisms keep it in place')
        for x in rules:
            evs = ', '.join(f'{a:+.3f}{b:+.3f}i' for a, b in x['lowest_triplet_level_eigenvalues'])
            print(f"    {'C2 about the site' if x['is_C2_about_the_site'] else 'other           '} order {x['order']}, fixed sites {x['fixed_sites']}; ground state {x['ground_state_eigenvalue']:+.3f}; lowest triplet level: {evs}; forbids: {x['forbids']}")
json.dump(res, open(out, 'w'), indent=1); print('gap', res['gap'], 'wrote', out)
