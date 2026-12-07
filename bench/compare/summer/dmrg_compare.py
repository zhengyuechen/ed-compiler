#!/usr/bin/env python3
"""DMRG on one bond list: the summer way (TeNPy, two-site DMRG on the site order of the file, S_z conserved) against our
CPU layer DMRG (edc.dmrg.layer.DMRG: whole layers as sites, labels (S_z, momentum around the cylinder)).  Thread counts come from the environment (TeNPy: numpy's BLAS; ours: EDC_DMRG_THREADS with BLAS on one thread).

    dmrg_compare.py tenpy <chi_max> bonds.txt out.json            (2 S_z = 0)
    dmrg_compare.py ours  <D> <K> out.json                        (24-spin YC6 = edc.dmrg.layer.kagome_cylinder(3, 3); checks that
                                                                   its bonds are those of bonds_24.txt)
Every sweep: energy and wall seconds since the start (model and MPO construction included)."""
import os, sys, json, time
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np

mode = sys.argv[1]; T0 = time.perf_counter()
if mode == 'tenpy':
    import tenpy
    from tenpy.networks.site import SpinHalfSite
    from tenpy.models.lattice import Chain
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.networks.mps import MPS
    from tenpy.algorithms import dmrg
    chi = int(sys.argv[2]); lines = open(sys.argv[3]).read().split('\n'); N = int(lines[0]); outf = sys.argv[4]
    bonds = [(int(a), int(b), float(c)) for a, b, c in (l.split() for l in lines[1:] if l.strip())]
    site = SpinHalfSite(conserve='Sz'); lat = Chain(N, site, bc='open', bc_MPS='finite')

    class BondModel(CouplingModel, MPOModel):
        def __init__(self):
            CouplingModel.__init__(self, lat)
            for i, j, J in bonds:
                i, j = min(i, j), max(i, j)
                self.add_coupling_term(J, i, j, 'Sz', 'Sz')
                self.add_coupling_term(0.5*J, i, j, 'Sp', 'Sm', plus_hc=True)
            MPOModel.__init__(self, lat, self.calc_H_MPO())

    M = BondModel(); psi = MPS.from_product_state(lat.mps_sites(), ['up', 'down']*(N//2), bc='finite')
    sched = {0: min(chi, 64), 2: min(chi, 128), 4: min(chi, 256), 6: min(chi, 512), 8: chi}
    params = dict(mixer=True, chi_list=sched, trunc_params=dict(chi_max=chi, svd_min=1e-10), max_E_err=1e-12, max_trunc_err=1.0, min_sweeps=12, max_sweeps=24, max_hours=1.0)
    eng = dmrg.TwoSiteDMRGEngine(psi, M, params); t_setup = time.perf_counter() - T0
    rows = []; orig = eng.sweep

    def sweep(*a, **k):
        r = orig(*a, **k); rows.append(dict(sweep=len(rows) + 1, elapsed=time.perf_counter() - T0, chi=int(max(psi.chi))))
        return r
    eng.sweep = sweep
    E, psi = eng.run()
    Es = list(eng.sweep_stats['E'])
    for r, e in zip(rows, Es):
        r['E'] = float(e)
    out = dict(code=f'TeNPy {tenpy.__version__} TwoSiteDMRGEngine', symmetry='S_z (U(1))', sites='single spins, order of the bond file', chi_max=chi, schedule=sched,
               mixer=True, setup_seconds=t_setup, E=float(E), sweeps=rows, sweep_stats_keys=list(eng.sweep_stats.keys()), threads=os.environ.get('OPENBLAS_NUM_THREADS'))
else:
    import edc.dmrg.layer as ed, edc.dmrg.gpu_stub as stub
    D, K, outf = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    lat = ed.kagome_cylinder(3, 3); b = sorted((min(i, j), max(i, j), J) for i, j, J in lat.global_bonds())
    ref = [tuple(map(float, l.split())) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bonds_24.txt')).read().split('\n')[1:] if l.strip()]
    assert [(float(i), float(j), float(J)) for i, j, J in b] == ref, 'bond list differs from bonds_24.txt'
    model = ed.Model(lat); t_setup = time.perf_counter() - T0
    E, eng, rows0 = stub.run(model, D, nup=lat.N//2, K=K, cls=ed.DMRG, log=None)
    rows = [dict(sweep=r['sweep'], elapsed=r['elapsed'] + t_setup, D=r['D'], E=float(r['E']), products=r['products'], solve=r['solve'], moves=r['svd'], environments=r['env']) for r in rows0]
    out = dict(code='edc_dmrg.DMRG (CPU layer DMRG, commit 5bcfef1 or later)', symmetry='S_z (U(1)) and momentum around the cylinder (Z_3)', sites='layers (rings of 6 spins, layers of 3)',
               D=D, K=K, setup_seconds=t_setup, compile_seconds=eng.compile_time, E=float(E), sweeps=rows, threads=os.environ.get('EDC_DMRG_THREADS'))
json.dump(out, open(outf, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'sweeps'}), flush=True)
for r in out['sweeps']:
    print(f"  sweep {r['sweep']:2d}: E = {r['E']:.12f} | elapsed {r['elapsed']:8.2f} s", flush=True)
