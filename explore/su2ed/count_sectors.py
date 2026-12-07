#!/usr/bin/env python3
"""Exact sizes of total-spin sectors of kagome tori by character counting (no basis is built).

For a site permutation g the trace on the S_z = M subspace is the number of configurations it fixes with N/2 + M up
spins: the coefficient of x^(N/2+M) in prod over cycles c of (1 + x^|c|).  g commutes with SU(2), so its trace on the
space of spin-S multiplets is F(g, S) - F(g, S+1).  Multiplets of momentum k:  n = (1/Nc) sum_T exp(-i k.T) tr(T);
copies of irrep lambda of the little group:  m = (1/(Nc |P_k|)) sum_{T, p in P_k} exp(-i k.T) chi_lambda(p) tr(T p).
For a one-dimensional irrep m is the length of the stored vector; for a two-dimensional one, the length of one row.
    python explore/su2ed/count_sectors.py           (prints a JSON line per cluster)"""
import sys, os, json, cmath, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'bench'))
import edc.lattice.clusters as L
import corr_tools as ct

CL = {'36d': ((2, 2), (-2, 4)), '42b': ((2, 3), (-4, 1)), '48': ((4, 0), (0, 4))}


def fixed_counts(perm, N):
    seen = [False]*N; poly = [1]
    for s in range(N):
        if seen[s]:
            continue
        c = 0; t = s
        while not seen[t]:
            seen[t] = True; t = perm[t]; c += 1
        new = [0]*(len(poly)+c)
        for d, v in enumerate(poly):
            new[d] += v; new[d+c] += v
        poly = new
    return poly                                  # poly[n_up] = fixed configurations with n_up up spins


def run(name, smax, irreps_up_to):
    cl = L.LatticeCluster('kagome', *CL[name]); N, Nc = cl.N, cl.Nc
    G = ct.space_group(cl)
    polys = [(fixed_counts(p, N), (i, j), nm) for p, (i, j), nm in G]
    tr = lambda poly, S: (poly[N//2+S] if N//2+S < len(poly) else 0) - (poly[N//2+S+1] if N//2+S+1 < len(poly) else 0)
    out = dict(cluster=name, N=N, cells=Nc, group_order=len(G), stars=[])
    if irreps_up_to >= 0:
        stars = ct.stars(cl)
    else:                                        # momentum stars only (corr_tools' irrep tables assume mirrors)
        key = lambda k: tuple(round((float(v) % (2*math.pi))/(2*math.pi)*4*Nc) % (4*Nc) for v in k)
        seen, stars = set(), []
        for k in cl.momenta():
            if key(k) in seen:
                continue
            orbit = {key(cl.act_k(o, k)) for o in cl.point_ops()}; seen |= orbit
            stars.append(dict(name='k%d' % len(stars), k=tuple(float(v) for v in k), size=len(orbit), little=cl.little_group(k)))
        assert sum(s['size'] for s in stars) == Nc
    for st in stars:
        k = st['k']; lg = set(st['little']); rec = dict(name=st['name'], k_over_pi=[x/math.pi for x in k], size=st['size'],
                                                       little_order=len(lg), S={})
        for S in range(smax+1):
            n = sum(cmath.exp(-1j*(k[0]*i+k[1]*j))*tr(po, S) for po, (i, j), nm in polys if nm == 'E')/Nc
            e = dict(momentum=int(round(n.real)))
            if S <= irreps_up_to:
                for lam, chi in st['table'].items():
                    m = sum(cmath.exp(-1j*(k[0]*i+k[1]*j))*chi[st['cls'][nm]]*tr(po, S) for po, (i, j), nm in polys if nm in lg)/(Nc*len(lg))
                    e[lam] = int(round(m.real)); assert abs(m.imag) < 1e-6 and abs(m.real-round(m.real)) < 1e-6, (lam, m)
            rec['S'][S] = e
        out['stars'].append(rec)
    return out


if __name__ == '__main__':
    for name, smax, irr in (('36d', 18, 3), ('42b', 21, -1), ('48', 24, 3)):
        print(json.dumps(run(name, smax, irr)), flush=True)
