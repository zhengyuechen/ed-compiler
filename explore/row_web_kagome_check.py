#!/usr/bin/env python3
"""Kagome ring-of-rows prototype against the S_z engine on the same torus (L1 = 2 cells wide, Ly rows): the lowest levels of
the rows sector (total spin 0, momentum 0) must appear among the levels of the S_z-engine sectors at momentum 0.
Also prints the sizes: rows sector dimension and non-zeros per column for both row bases; S_z-basis dimension with the
translations only.  Usage: row_web_kagome_check.py Ly"""
import sys, os, json, math, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, edc_lattices as L, edc_hubbard_sym as hs, edc_sub
Ly = int(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); N = 6*Ly
rows = {}
for rb in ('energy', 'trimer'):
    out = subprocess.run([sys.executable, os.path.join(here, 'row_web_kagome.py'), '2', str(Ly), 'kagome', '0'], capture_output=True, text=True, env=dict(os.environ, ROWBASIS=rb)).stdout
    rows[rb] = json.loads(out.strip().splitlines()[-1])
cl = L.LatticeCluster('kagome', (2, 0), (0, Ly)); nup = N//2; levels = []; dim0 = 0
for k, ir, fl, pops, mult in hs.sectors(cl, nup, N-nup):
    if abs(k[0]) > 1e-9 or abs(k[1]) > 1e-9:
        continue
    e = edc_sub.SubEngine(cl.heisenberg(1.0), nup, cl, k, ir, fl, device='cpu', point_ops=pops)
    if e.dim == 0:
        continue
    dim0 += e.dim
    E = e.ground_energy(tol=1e-13, nev=min(6, e.dim))[0]
    levels += [float(x) for x in np.atleast_1d(E)]
levels = np.array(sorted(levels))
r = rows['trimer']['sector']; low = r['lowest']
match = [float(np.min(np.abs(levels-x))) for x in low[:2]]
print(json.dumps(dict(N=N, rows_lowest=low[:3], distance_to_nearest_sz_level=match, sz_lowest_at_k0=[float(x) for x in levels[:4]],
                      rows_sector_dim=r['dim'], rows_group=r['group'],
                      nnz_per_column={rb: round(rows[rb]['sector']['nnz_per_column_mean'], 1) for rb in rows},
                      nnz={rb: rows[rb]['sector']['nnz'] for rb in rows}, real={rb: rows[rb]['sector']['real'] for rb in rows},
                      sz_dim_translations_only=round(math.comb(N, N//2)/(2*Ly)), sz_dim_k0_all_irreps_and_flips=int(dim0),
                      sz_entries_translations_only=round(math.comb(N, N//2)/(2*Ly)*(N+1)), singlets_total=rows['trimer']['singlet_dim'])))
