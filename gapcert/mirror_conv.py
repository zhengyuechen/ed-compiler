#!/usr/bin/env python3
"""Which edc point operation is the layer engine's reflection lat.P, and what is its character on the exact ground state?.

    mirror_conv.py ROOT ENGINE_DIR TORUS_DIR c L t edc_a1 edc_a2 out.json [device=gpu] [solve=1]

ROOT: ed-compiler root (edc, edc.lattice.clusters, edc.cli); ENGINE_DIR: frozen layer engine (edc.dmrg.layer); TORUS_DIR: torus_layers.
1. Sites of kagome_torus(c, L, t) (cell (x, y), sublattice 0, 1, 2 at offsets 0, a1/2, a2/2) mapped to the sites of the edc cluster
   with periodic vectors edc_a1, edc_a2 (basis (1/2, 0), (0, 1/2), (1/2, 1/2)): edc position = torus position + (1/2, 1/2).
2. lat.P as a permutation of edc sites; the edc element (point operation x translation) equal to it; its class.
3. With solve=1: lowest level of every one-dimensional irrep of the full little group at Gamma (S_z = 0, spin flip +1) through edc.cli;
   the irrep holding the ground state, and the character of lat.P's element in it (Gamma: translations carry no phase).
"""
import sys, os, json, math, subprocess, tempfile
from fractions import Fraction as Fr
ROOT, ENG, TOR = sys.argv[1], sys.argv[2], sys.argv[3]
for p in (ROOT, ENG, TOR):
    sys.path.insert(0, p)
import numpy as np
import edc.lattice.clusters as el
import edc.dmrg.layer as ed
import big_layers
big_layers.enable(ed, 12)
from torus_layers import kagome_torus

c, L, t = (int(v) for v in sys.argv[4:7]); A1 = tuple(int(v) for v in sys.argv[7].replace(':', ',').split(',')); A2 = tuple(int(v) for v in sys.argv[8].replace(':', ',').split(','))
out = sys.argv[9]; kw = dict(a.split('=') for a in sys.argv[10:]); device = kw.get('device', 'gpu'); solve = kw.get('solve', '1') == '1'
lat = kagome_torus(c, L, t, ed=ed); cl = el.LatticeCluster('kagome', A1, A2); assert cl.N == lat.N
n = 2*L; rank = [v for k in range(L) for v in (k, n - 1 - k)]
off = {0: (Fr(0), Fr(0)), 1: (Fr(1, 2), Fr(0)), 2: (Fr(0), Fr(1, 2))}
tor2edc = {}
for r, ys in enumerate(lat.layers):
    lay = rank[r]; y = lay // 2
    for a, p in enumerate(ys):
        if lay % 2 == 0:
            u = (Fr(p) - Fr(y, 2)) % c; s, x = (0, u) if u.denominator == 1 else (1, u - Fr(1, 2))
        else:
            s, x = 2, (Fr(p) - Fr(y, 2) - Fr(1, 4)) % c
        X, Y = Fr(x) + off[s][0] + Fr(1, 2), Fr(y) + off[s][1] + Fr(1, 2)
        tor2edc[(r, a)] = cl._site_at(X, Y)
assert sorted(tor2edc.values()) == list(range(cl.N))
# bonds must map onto bonds (the two clusters are the same graph)
eb = {tuple(sorted(b)) for b in cl.bonds(1)}
tb = {tuple(sorted((tor2edc[(l, a)], tor2edc[(l, b)]))) for l, bl in enumerate(lat.intra) for a, b, J in bl} | \
     {tuple(sorted((tor2edc[(l, a)], tor2edc[(l + 1, b)]))) for l, bl in enumerate(lat.inter) for a, b, J in bl} | \
     {tuple(sorted((tor2edc[(l, a)], tor2edc[(l + 2, b)]))) for l, bl in enumerate(lat.far) for a, b, J in bl}
assert eb == tb, 'the torus and the edc cluster are not the same graph under this site map'
Pperm = [None]*cl.N
for (r, a), s in tor2edc.items():
    Pperm[s] = tor2edc[(r, lat.P[r][a])]
match = []
for name in cl.point_ops():
    base = cl.point_perm(name)
    for j in range(cl.m):
        for i in range(cl.n1):
            perm = []
            for s0 in range(cl.N):
                s1 = base[s0]
                for _ in range(j):
                    s1 = cl.ty[s1]
                for _ in range(i):
                    s1 = cl.tx[s1]
                perm.append(s1)
            if perm == Pperm:
                match.append(dict(op=name, tx=i, ty=j, matrix=cl.ops[name].tolist()))
res = dict(torus=lat.name, edc_cluster=[A1, A2], N=cl.N, lat_P_equals=match, point_ops=cl.point_ops())
print('lat.P equals edc element(s):', match, flush=True)
assert match, 'lat.P is not an element of the edc space group'
if solve:
    table = cl.irrep_table((0.0, 0.0)); res['gamma_irreps'] = {k: {o: [v.real, v.imag] for o, v in ch.items()} for k, ch in table.items()}
    res['levels'] = {}
    for ir, ch in table.items():
        spec = f"lattice kagome a1={A1[0]},{A1[1]} a2={A2[0]},{A2[1]}\ncouplings J1=1\nsector Sz=0 k=0,0 irrep={ir} flip=+1\nsolve device={device}\n"
        with tempfile.NamedTemporaryFile('w', suffix='.edc', delete=False) as f:
            f.write(spec); fn = f.name
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'edc/cli.py'), fn], capture_output=True, text=True); os.unlink(fn)
        line = [l for l in r.stdout.splitlines() if l.strip().startswith('{')]
        if not line:
            print(ir, 'failed:', r.stderr[-800:], flush=True); res['levels'][ir] = dict(error=r.stderr[-2000:]); continue
        d = json.loads(line[-1]); E = d.get('E'); E = E[0] if isinstance(E, list) else E
        chi = ch[match[0]['op']]
        res['levels'][ir] = dict(E=E, dim=d.get('dim'), character_of_lat_P=[chi.real, chi.imag])
        print(f'{ir}: E = {E}, dim {d.get("dim")}, characters {dict((o, round(v.real, 3)) for o, v in ch.items())}; lat.P ({match[0]["op"]}) -> {chi.real:+.0f}', flush=True)
    ok = [ir for ir, v in res['levels'].items() if 'E' in v and v['E'] is not None]
    g = min(ok, key=lambda ir: res['levels'][ir]['E']); res['ground_irrep'] = g; res['ground_lat_P'] = res['levels'][g]['character_of_lat_P']
    print(f'ground state in {g}: E = {res["levels"][g]["E"]}; character of lat.P = {res["ground_lat_P"][0]:+.0f}', flush=True)
json.dump(res, open(out, 'w'), indent=1)
