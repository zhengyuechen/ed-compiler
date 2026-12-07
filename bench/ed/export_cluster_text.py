#!/usr/bin/env python3
"""Write a kagome torus as plain text for other codes: N, the nearest-neighbour bonds (0-based), and the site permutations
of the chosen symmetry group (p[a] = image of site a).

    python bench/ed/export_cluster_text.py A1x A1y A2x A2y group out.txt      group: translations | space
"""
import sys, os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, os.path.join(_ROOT, 'bench', 'spectra'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edc.lattice.clusters as L, corr_tools as ct
a = sys.argv[1:]
cl = L.LatticeCluster('kagome', (int(a[0]), int(a[1])), (int(a[2]), int(a[3])))
G = ct.space_group(cl)
perms = [p for p, t, name in G if a[4] == 'space' or name == 'E']
bonds = [tuple(int(v) for v in b) for b in cl.bonds(1)]
with open(a[5], 'w') as f:
    f.write(f'{cl.N}\n{len(bonds)}\n')
    f.writelines(f'{i} {j}\n' for i, j in bonds)
    f.write(f'{len(perms)}\n')
    f.writelines(' '.join(str(int(v)) for v in p) + '\n' for p in perms)
print(f'{a[5]}: N={cl.N}, {len(bonds)} bonds, {len(perms)} permutations')
