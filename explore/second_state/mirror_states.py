#!/usr/bin/env python3
"""Mirror images of saved states (edc_dmrg_mirror), written to one directory, with checks.

    mirror_states.py Lx c outdir file.npz [file.npz ...]

For each source the image <name>_M.npz: its energy from the engine's own environments (centre at n-1-c) against the
energy in the source file, and <S_z> per layer of the image against the source's, reversed.  The overlaps of sources and
images, and the Hamiltonian in their span, come from ritz.py."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_mirror as mi

Lx, c = int(sys.argv[1]), int(sys.argv[2]); out = sys.argv[3]; files = sys.argv[4:]; os.makedirs(out, exist_ok=True)
model = ed.Model(ed.kagome_cylinder(Lx, c)); s, perm = mi.end_exchange(model.lat); print(f'{model.lat.name}: end exchange with y -> y + {s}', flush=True)
for f in files:
    t0 = time.perf_counter(); head = st.read_head(f); img = mi.mirror(f, model); co = img.mirror_of['centre']; E, nrm, res = st.energy(img, co)
    path = os.path.join(out, os.path.basename(f)[:-4] + '_M.npz'); st.save_state(img, path, mirror_of=f, shift=str(s), source_energy=head['energy'])
    szi = np.array(st.layer_sz(img)); del img
    src = st.load_state(f, model, environments=False); sz = np.array(st.layer_sz(src)); del src
    print(f'{os.path.basename(f)}: image E = {E:.10f} (source file {head["energy"]:.10f}, difference {E-head["energy"]:+.1e}), norm {nrm:.12f}, '
          f'layer S_z reversed {np.abs(szi - sz[::-1]).max():.1e}; source left/right half {sz[:len(sz)//2].sum():.3f}/{sz[len(sz)//2+1:].sum():.3f}, '
          f'image {szi[:len(sz)//2].sum():.3f}/{szi[len(sz)//2+1:].sum():.3f}; {time.perf_counter()-t0:.0f} s -> {path}', flush=True)
print('done')
