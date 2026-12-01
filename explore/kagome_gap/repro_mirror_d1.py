#!/usr/bin/env python3
"""Reproduce the limitation of the mirror tool noted in (2026-11-24): a state whose first layers have bond
dimension 1 (made here as the physics study made it: new rings put in at the left end, lengthen.py cut=0) cannot be
mirrored and saved.  Small YC4 cylinder (3 -> 5 rings), CPU.

    repro_mirror_d1.py ENGINE_DIR out_dir"""
import sys, os, traceback
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap')); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
import numpy as np
import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_mirror as mi
from lengthen import lengthen
m3 = ed.Model(ed.kagome_cylinder(3, 2)); m5 = ed.Model(ed.kagome_cylinder(5, 2))
E, eng, info = ed.ground_state(m3, 16, K=0, seed=0); print(f'source: 3 rings, E = {E:.10f}, bonds {eng.bond_sizes()}', flush=True)
long, li = lengthen(eng, m5, b=0); print(f'lengthened at the left end: bonds {long.bond_sizes()}, centre {li["centre"]}', flush=True)
for name, src in (('lengthened', long),):
    try:
        st.save_state(src, os.path.join(out, f'{name}.npz')); print(f'{name}: saved', flush=True)
    except Exception:
        print(f'{name}: save FAILED'); traceback.print_exc()
    try:
        img = mi.mirror(src, m5); print(f'{name}: mirrored, bonds {img.bond_sizes()}, canonical centre {st.canonical(img)["centre"]}', flush=True)
        st.save_state(img, os.path.join(out, f'{name}_M.npz')); print(f'{name}: image saved', flush=True)
    except Exception:
        print(f'{name}: mirror or save FAILED'); traceback.print_exc()

# ---- after the fix in edc_dmrg_state.save_state: the image is saved, loads again, and is the exact end exchange
img = mi.mirror(long, m5); st.save_state(img, os.path.join(out, 'check_M.npz')); back = st.load_state(os.path.join(out, 'check_M.npz'), m5)
E1 = st.energy(long, st.canonical(long)['centre'])[0]; E2 = st.energy(back, st.canonical(back)['centre'])[0]
print(f'energy of the lengthened state {E1:.12f}, of its saved and reloaded mirror image {E2:.12f}, difference {abs(E1-E2):.1e}'); assert abs(E1-E2) < 1e-10
print('mirror image of a state with bonds of size 1 at an end: saved and reloaded')
