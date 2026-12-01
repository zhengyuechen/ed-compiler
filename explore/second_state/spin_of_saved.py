#!/usr/bin/env python3
"""<S^2> of saved states of the layer DMRG (files of edc_dmrg_state), without running DMRG again.

    spin_of_saved.py PACKAGE_DIR [gpu] file.npz [file.npz ...]

PACKAGE_DIR holds reuse_spin.py of the outside package "kagome_yc_reuse" (total_spin: S^2 = M(M+1) + |S+ psi|^2,
contracted along the layer chain; checked here against full vectors).  The lattice is rebuilt from the head of the file
(kagome YC cylinder without a last layer: N = c (3 Lx - 1)); the file's lattice hash must agree.  In the S_z = M sector
S^2 >= M(M+1); the weight outside total spin S = M is at most (S^2 - M(M+1)) / (2 (M+1))."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); sys.path.insert(0, sys.argv[1])
import numpy as np, edc_dmrg as ed, edc_dmrg_state as st, reuse_spin

args = sys.argv[2:]; gpu = bool(args) and args[0] == 'gpu'; files = args[1:] if gpu else args
if gpu:
    import edc_dmrg_gpu3 as e3; cls = e3.DMRGGPU3
else:
    cls = ed.DMRG
models = {}; out = []
for f in files:
    h = st.read_head(f); N, c = h['N'], h['c']; Lx, rem = divmod(N//c + 1, 3)
    tail = rem != 0
    if tail:
        Lx = N//(3*c)
    key = (Lx, c, tail)
    if key not in models:
        models[key] = ed.Model(ed.kagome_cylinder(Lx, c, tail=tail))
    eng = st.load_state(f, models[key], cls=cls, environments=False); r = reuse_spin.total_spin(eng); M = r['Sz']
    row = dict(file=os.path.basename(f), lattice=h['lattice'], N=N, nup=h['nup'], K=h['K'], D=max(h['bond_sizes']), E=h['energy'], S2=r['S2'], minimal=M*(M+1), excess=r['spin_excess'],
               higher_spin_weight_upper=r['higher_spin_weight_upper'], seconds=r['seconds'], meta=h.get('meta'))
    out.append(row); print(f"{row['file']}: {h['lattice']}, S_z = {M:+.0f}, K = {h['K']}, D = {row['D']}, E = {h['energy']:.8f}: <S^2> = {r['S2']:.8f} "
                           f"(minimum {M*(M+1):.0f}; excess {r['spin_excess']:.2e}; weight outside S = {abs(M):.0f} at most {r['higher_spin_weight_upper']:.2e}); {r['seconds']:.1f} s", flush=True)
    del eng
json.dump(out, open('spin_of_saved.json', 'w'), indent=1)
