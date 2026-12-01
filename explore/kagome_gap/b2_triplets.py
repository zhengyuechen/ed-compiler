#!/usr/bin/env python3
"""Several low levels of a kagome cylinder with block2, S_z labels (physics study).

For 2 S_z = 0 and 2: the lowest `nroots` levels at fixed bond dimension (state-averaged two-site DMRG), then for
every level: energy, <S^2> (so S), <S_z> of every layer, and between the levels of one sector the matrices
<a| S_z(region) |b> for every layer.  Everything is written to one JSON file; the states stay in the scratch folder.
Usage: b2_triplets.py bonds.json D nroots0,nroots1 out.json [threads] [seed] [sweeps]"""
import sys, os, json, time
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

spec = json.load(open(sys.argv[1])); N = spec['N']; D = int(sys.argv[2]); nr = [int(v) for v in sys.argv[3].split(',')]; out = sys.argv[4]
th = int(sys.argv[5]) if len(sys.argv) > 5 else 8; seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0; sw = int(sys.argv[7]) if len(sys.argv) > 7 else 16
lay = spec['layers']; res = dict(N=N, name=spec['name'], D=D, seed=seed, sweeps=sw, threads=th, sectors={})
scratch = os.environ.get('B2_SCRATCH', './b2tmp') + f'/N{N}_D{D}_s{seed}'; os.makedirs(scratch, exist_ok=True)
for twos, nroots in zip((0, 2), nr):
    if nroots == 0:
        continue
    t0 = time.perf_counter(); np.random.seed(1000*seed+twos)
    drv = DMRGDriver(scratch=f'{scratch}/sz{twos}', symm_type=SymmetryTypes.SGB, n_threads=th, stack_mem=40 << 30)
    drv.initialize_system(n_sites=N, heis_twos=1, heis_twosz=twos)

    def heis(pairs):
        b = drv.expr_builder()
        for i, j, J in pairs:
            i, j = min(i, j), max(i, j); b.add_term('PM', [i, j], 0.5*J); b.add_term('MP', [i, j], 0.5*J); b.add_term('ZZ', [i, j], J)
        return b
    mpo = drv.get_mpo(heis(spec['bonds']).finalize(adjust_order=False), iprint=0)
    b = heis([(i, j, 2.0) for i in range(N) for j in range(i+1, N)]); b.add_const(0.75*N); s2 = drv.get_mpo(b.finalize(adjust_order=False), iprint=0)
    zl = []
    for l in range(len(lay)-1):
        b = drv.expr_builder()
        for i in range(lay[l], lay[l+1]):
            b.add_term('Z', [i], 1.0)
        zl.append(drv.get_mpo(b.finalize(adjust_order=False), iprint=0))
    ket = drv.get_random_mps(tag='KET', bond_dim=min(D, 100), nroots=nroots)
    dims = [min(D, 100)]*2 + [min(D, 400)]*2 + [D]*(sw-4)
    E = drv.dmrg(mpo, ket, n_sweeps=sw, bond_dims=dims, noises=[1e-4]*4 + [1e-5]*4 + [0]*(sw-8), thrds=[1e-7]*8 + [1e-9]*(sw-8), cutoff=0, iprint=1)
    E = [float(e) for e in np.atleast_1d(E)]; t1 = time.perf_counter()
    kets = [drv.split_mps(ket, r, tag=f'K{r}') for r in range(nroots)] if nroots > 1 else [ket]
    Es = [float(drv.expectation(k, mpo, k)/drv.expectation(k, drv.get_identity_mpo(), k)) for k in kets] if nroots > 1 else E
    S2 = [float(drv.expectation(k, s2, k)) for k in kets]
    Z = np.zeros((len(zl), nroots, nroots))
    for l, m in enumerate(zl):
        for a in range(nroots):
            for bb in range(a, nroots):
                Z[l, a, bb] = Z[l, bb, a] = float(drv.expectation(kets[a], m, kets[bb]))
    res['sectors'][str(twos)] = dict(E=E, E_split=Es, S2=S2, Zlayer=Z.tolist(), seconds_dmrg=t1-t0, seconds_measure=time.perf_counter()-t1)
    print(f'2Sz={twos} D={D} seed={seed}: E = {[round(e, 8) for e in E]} | <S^2> = {[round(v, 4) for v in S2]} | dmrg {t1-t0:.0f} s, measurements {time.perf_counter()-t1:.0f} s', flush=True)
    json.dump(res, open(out, 'w'))
