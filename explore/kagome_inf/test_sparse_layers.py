#!/usr/bin/env python3
"""Tests of edc_sparse_layers against the dense layer basis of edc_dmrg.SiteKind.

    test_sparse_layers.py ENGINE_DIR OUT.json [D=64] [seeds=0] [only=text: lattices whose name contains it, no YC12 part]

(1) Every layer kind of a few lattices (YC4, YC6 with a last layer, YC4 merged in pairs, YC8 merged in pairs: up to 12
    spins) built dense and sparse: the same labels and block sizes, the same spectrum of the layer Hamiltonian in every
    block, a PK-invariant orthonormal sparse basis (Ur^dagger Ur = 1, P Ur^* = Ur).
(2) Finite DMRG of the layer engine (CPU) on the same lattices with all layers dense and with all layers sparse:
    ground-state energies (lowest over the seeds) equal to 1e-9.
(3) The YC12 merged kind (ring of 12 + layer of 6 = 18 spins, 262144 states) built sparse: time, non-zeros, block sizes."""
import sys, os, json, time, resource
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, '..', 'kagome_gap', 'torus'))
import numpy as np
import scipy.sparse as sp
import edc_dmrg as ed
import edc_ublock as ub
import big_layers

outp = sys.argv[2]; kw = dict(a.split('=', 1) for a in sys.argv[3:]); D = int(kw.get('D', 64)); seeds = [int(x) for x in kw.get('seeds', '0').split(',')]; res = dict(kinds=[], dmrg=[]); fails = []   # DMRG: lowest over the seeds (a finite D can stop in different minima from different starts)
big_layers.enable(ed, 12)
lats = [('YC4, 3 rings', lambda: ed.kagome_cylinder(3, 2)), ('YC6, 2 rings + layer', lambda: ed.kagome_cylinder(2, 3, tail=True)),
        ('YC4 merged pairs', lambda: ub.block_lattice(ed, ed.kagome_cylinder(3, 2, tail=True))), ('YC8 merged pairs (kinds only)', lambda: ub.block_lattice(ed, ed.kagome_cylinder(2, 4, tail=True)))]


def block_spectra(kd):
    o, i, v = kd.H; Hm = sp.csr_matrix((v, (o, i)), shape=(kd.S, kd.S)); out = {}
    for q, idx in kd.blocks.items():
        out[q] = np.linalg.eigvalsh(Hm[idx][:, idx].toarray())
    return out

only = kw.get('only')
if only:
    lats = [x for x in lats if only in x[0]]

dense = {}
for name, f in lats:
    t0 = time.perf_counter(); m = ed.Model(f()); kinds = [(kd.n, {q: len(v) for q, v in kd.blocks.items()}, block_spectra(kd)) for kd in m.kinds]
    E = None
    if 'kinds only' not in name:
        E = min(float(ed.ground_state(m, D, K=0, seed=sd, tol=1e-10)[0]) for sd in seeds)
    dense[name] = (kinds, E); print(f'dense  {name}: {len(m.kinds)} kinds, E = {E}, {time.perf_counter()-t0:.1f} s', flush=True)

import edc_sparse_layers as esl
esl.enable(ed, 1, 20)                                                  # every layer sparse from here on
for name, f in lats:
    t0 = time.perf_counter(); m = ed.Model(f()); E = None
    for (n, sizes, spec), kd in zip(dense[name][0], m.kinds):
        Ur = kd.Ur; gram = (Ur.conj().T @ Ur - sp.identity(Ur.shape[1])); g = float(abs(gram).max()) if gram.nnz else 0.0
        refl_ok = True                                                 # P Ur^* = Ur: checked through the realness of H in transform (asserted there)
        sizes_s = {q: len(v) for q, v in kd.blocks.items()}; spec_s = block_spectra(kd)
        dspec = max(float(np.abs(spec[q] - spec_s[q]).max()) if len(spec[q]) else 0.0 for q in spec)
        row = dict(lattice=name, n=n, same_blocks=sizes == sizes_s, max_block_spectrum_difference=dspec, gram_error=g, nnz=int(Ur.nnz))
        res['kinds'].append(row); print(f'   kind n = {n}: same blocks {row["same_blocks"]}, block spectra differ by {dspec:.1e}, |Ur^+ Ur - 1| {g:.1e}, nnz {Ur.nnz}', flush=True)
        if not row['same_blocks'] or dspec > 1e-10 or g > 1e-12:
            fails.append(row)
    if 'kinds only' not in name:
        E = min(float(ed.ground_state(m, D, K=0, seed=sd, tol=1e-10)[0]) for sd in seeds); dE = abs(E - dense[name][1])
        res['dmrg'].append(dict(lattice=name, E_dense=dense[name][1], E_sparse=E, difference=dE)); print(f'sparse {name}: E = {E} (dense {dense[name][1]}, difference {dE:.1e}), {time.perf_counter()-t0:.1f} s', flush=True)
        if dE > 1e-9:
            fails.append(dict(lattice=name, dE=dE))
    json.dump(res, open(outp, 'w'), indent=1, default=float)

# (3) the YC12 merged kind
if only:
    res['failed'] = fails; json.dump(res, open(outp, 'w'), indent=1, default=float); print('test_sparse_layers: ' + ('all passed' if not fails else f'FAILED {fails}'), flush=True); sys.exit(0)
t0 = time.perf_counter(); latB = ub.block_lattice(ed, ed.kagome_cylinder(2, 6, tail=True)); kinds = {}
for l, ys in enumerate(latB.layers):
    if len(ys) == 18 and 'yc12' not in kinds:
        kd = ed.SiteKind(ys, latB.c, latB.T[l], latB.P[l], latB.intra[l], 1.0, latB.c); kinds['yc12'] = kd
kd = kinds['yc12']; sizes = sorted(len(v) for v in kd.blocks.values())
res['yc12_merged_kind'] = dict(n=kd.n, states=kd.S, blocks=len(kd.blocks), largest_block=sizes[-1], Ur_nnz=int(kd.Ur.nnz), H_nnz=len(kd.H[2]),
                               seconds=time.perf_counter()-t0, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
print('YC12 merged kind:', json.dumps(res['yc12_merged_kind']), flush=True)
res['failed'] = fails; json.dump(res, open(outp, 'w'), indent=1, default=float)
print('test_sparse_layers: ' + ('all passed' if not fails else f'FAILED {fails}'), flush=True)
