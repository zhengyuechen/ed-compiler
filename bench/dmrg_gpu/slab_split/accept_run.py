#!/usr/bin/env python3
"""Acceptance driver for edc_dmrg_gpu3e (gpu3p / gpu3e / gpu3ge) against production v3g, one GPU.  Engine code is taken
from the tree on PYTHONPATH (clean HEAD or HEAD + patch); nothing in the engine is changed.

    accept_run.py Lx c D nup K version seed out.json [dump=DIR sweeps=4,9,11]

version: gpu3g | gpu3ge | gpu3gp | gpu3gd | gpu3 | gpu3p | gpu3e | gpu3d | 1slab | 1slabe | 1slabsplit | 1slablut | 1slablutsplit | 1slablutprobe | 1slablutdev | 1slablutdevsplit
Schedule = edc_dmrg_gpu.run (the one bench60.py uses).  Added to bench60's record, all outside the arithmetic:
  - every move: shapes of the blocks handed to _factor_all, the route each block took (host SVD / Cholesky QR 2 with
    host factor 'devh' / pooled 'deve' / all on device 'devd'), and the seconds of _factor_all and of _assemble;
  - process clock: start of the interpreter -> imports -> CUDA context -> engine built -> run -> end;
  - true residual of the final layer solve: |H x - (x.Hx) x| with one more product (the Product of the last solve);
  - the pool peak of the engine (largest pool size at the end of a solve) and, with MEMHOOK=1, the in-use peak.
With dump=DIR: in the listed sweeps every move's blocks, the kept counts and the carried counts are written to DIR
(one .npz per move) for blocks.py; such a run is not timed."""
import time
T_PROC = time.time()
import sys, os, json
here = os.environ.get('EDC_TREE') or os.getcwd(); sys.path.insert(0, here)
import numpy as np
import cupy as cp
T_IMPORT = time.time()
cp.zeros(1).sum(); DEV = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
T_CTX = time.time()
import edc_dmrg as ed, edc_dmrg_gpu as eg, edc_dmrg_gpu3 as e3, edc_dmrg_gpu3g as e3g
if os.environ.get('HEAVY'):                                            # smoke tests only: lower the heavy rule (columns, ratio)
    e3.DMRGGPU3.min_cols, e3.DMRGGPU3.min_ratio = int(os.environ['HEAVY'].split(',')[0]), float(os.environ['HEAVY'].split(',')[1])

Lx, c, D, nup, K = (int(x) for x in sys.argv[1:6]); which = sys.argv[6]; seed = int(sys.argv[7]); outf = sys.argv[8]
opts = dict(a.split('=', 1) for a in sys.argv[9:])
if which in ('gpu3ge', 'gpu3gp', 'gpu3p', 'gpu3e', '1slabe'):
    import edc_dmrg_gpu3e as e3e
if which == '1slabsplit':
    from edc_dmrg_gpu3g1slab_split import SplitEngine, split_rows
if which == '1slablutsplit':
    from edc_dmrg_gpu3g1slab_lut_split import SplitLUTEngine, split_rows
if which == '1slablut':
    from edc_dmrg_gpu3g1slab_lut import DMRGGPU3g1slabLUT
if which == '1slablutdev':
    from edc_dmrg_gpu3g1slab_lut import DMRGGPU3g1slabLUTDev
if which == '1slablutdevsplit':
    from edc_dmrg_gpu3g1slab_lut_split import SplitLUTDevEngine, split_rows
if which == '1slablutprobe':
    from edc_dmrg_gpu3g1slab_lut_probe import ProbeEngine
if which in ('1slab', '1slabe'):
    import edc_dmrg_gpu3g1slab as e3s1
base = {'gpu3g': lambda: e3g.DMRGGPU3g, 'gpu3ge': lambda: e3e.pooled(e3g.DMRGGPU3g), 'gpu3gp': lambda: e3e.pooled(e3g.DMRGGPU3g, 'svd'),
        'gpu3gd': lambda: type('DMRGGPU3gd', (e3g.DMRGGPU3g,), dict(factor='device', version='gpu-v3gd')),
        'gpu3': lambda: e3.DMRGGPU3, 'gpu3p': lambda: e3e.DMRGGPU3p, 'gpu3e': lambda: e3e.DMRGGPU3e, 'gpu3d': lambda: e3.DMRGGPU3d,
        '1slabsplit': lambda: SplitEngine, '1slablut': lambda: DMRGGPU3g1slabLUT,
        '1slablutsplit': lambda: SplitLUTEngine, '1slablutprobe': lambda: ProbeEngine,
        '1slablutdev': lambda: DMRGGPU3g1slabLUTDev, '1slablutdevsplit': lambda: SplitLUTDevEngine,
        '1slab': lambda: e3s1.DMRGGPU3g1slab, '1slabe': lambda: e3e.pooled(e3s1.DMRGGPU3g1slab)}[which]()
DUMP = opts.get('dump'); DUMP_SWEEPS = {int(s) for s in opts.get('sweeps', '4,9,11').split(',')}


class Rec:
    """Record of the moves; calls the class below it unchanged."""
    def _rec_init(self):
        if not hasattr(self, 'moves'):
            self.moves = []; self.sweep_no = 0; self._mv = None

    def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
        self._rec_init(); self.sweep_no += 1; self._sw = (Dmax, alpha)
        return super().sweep(Dmax, alpha, tol, noise)

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        self._rec_init(); self._mv = dict(sweep=self.sweep_no, D=int(Dmax), alpha=alpha, dir='R', r=int(r)); t = time.perf_counter()
        super().move_right(r, Dmax, alpha, cutoff); self._mv['move_s'] = time.perf_counter() - t; self.moves.append(self._mv)

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        self._rec_init(); self._mv = dict(sweep=self.sweep_no, D=int(Dmax), alpha=alpha, dir='L', r=int(r)); t = time.perf_counter()
        super().move_left(r, Dmax, alpha, cutoff); self._mv['move_s'] = time.perf_counter() - t; self.moves.append(self._mv)

    def _factor_all(self, blocks):
        t = time.perf_counter(); res = super()._factor_all(blocks); cp.cuda.Device().synchronize(); dt = time.perf_counter() - t
        if self._mv is not None:
            self._mv['factor_s'] = dt
            self._mv['blocks'] = [(int(q), int(A.shape[0]), int(A.shape[1]), bool(self._heavy(A)), res[q][0]) for q, A in blocks.items()]
            if DUMP and self.sweep_no in DUMP_SWEEPS:
                self._dump = {f'A{int(q)}': cp.asnumpy(A) for q, A in blocks.items()}
        return res

    def _assemble(self, res, new, carry):
        t = time.perf_counter(); out = super()._assemble(res, new, carry); cp.cuda.Device().synchronize()
        if self._mv is not None:
            self._mv['assemble_s'] = time.perf_counter() - t; self._mv['kept'] = int(np.sum(new))
            if getattr(self, '_dump', None) is not None:
                m = self._mv; np.savez(os.path.join(DUMP, f's{m["sweep"]:02d}_{m["dir"]}{m["r"]:02d}.npz'), new=np.asarray(new), carry=np.asarray(carry),
                                       Dmax=m['D'], alpha=m['alpha'], **self._dump); self._dump = None
        return out


cls = type('Rec_' + base.__name__, (Rec, base), dict(version=base.version))
lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat)
if DUMP:
    os.makedirs(DUMP, exist_ok=True)
hook = None
if os.environ.get('MEMHOOK') == '1':
    class Peak(cp.cuda.MemoryHook):
        name = 'in_use'
        def __init__(self):
            self.cur = 0; self.peak = 0
        def malloc_postprocess(self, **kw):
            self.cur += kw['mem_size']; self.peak = max(self.peak, self.cur)
        def free_postprocess(self, **kw):
            self.cur -= kw['mem_size']
    hook = Peak(); hook.__enter__()
print(f'{lat.name}, N = {lat.N}, nup = {nup}, K = {K}, D = {D}, {base.version} ({which}), seed {seed}, tree {here}, {DEV}', flush=True)
T_RUN = time.time()
E, eng, rows = eg.run(model, D, nup=nup, K=K, cls=cls, seed=seed, log=print)
T_END = time.time()
if hook is not None:
    hook.__exit__(None, None, None)
# Freeze solve timings before the final diagnostic matvec.
profile_output = {}
if which in ('1slabsplit', '1slablutsplit', '1slablutdevsplit'):
    profile_output = dict(slab_split=split_rows(eng.slab_samples), reslog=eng.reslog)
total = rows[-1]['elapsed'] if rows else 0.0
# true residual of the final solve (layer 0 after the last sweep): one more product with the same Product object
r0, H, x = eng._dev; w = H.apply(x); Eq = float(x @ w); res = float(cp.linalg.norm(w - Eq*x)); tol_last = 3e-5/30*max(1.0, abs(Eq))
tot = {}
for rw in rows:
    for k, v in rw['gpu'].items():
        tot[k] = tot.get(k, 0.0) + v
detail = {k: tot.pop(k) for k in list(tot) if k.startswith('mv_')}; edetail = {k: tot.pop(k) for k in list(tot) if k.startswith('env_')}
tot['moves'] = sum(rw['svd'] for rw in rows); tot['environments'] = sum(rw['env'] for rw in rows); tot['other'] = total - sum(tot.values())
mv = [m for m in eng.moves if 'factor_s' in m]
summ = dict(heavy_rule=(e3.DMRGGPU3.min_cols, e3.DMRGGPU3.min_ratio), lattice=lat.name, N=lat.N, nup=nup, K=K, D=D, which=which, version=base.version, seed=seed, device=DEV, tree=here, E=E, E_rayleigh_final=Eq,
            true_residual_final=res, residual_over_tol=res/tol_last, products=eng.stats['products'], largest_bond=max(eng.bond_sizes()),
            run_seconds=total, init_seconds=(T_END - T_RUN) - total, process=dict(imports=T_IMPORT - T_PROC, cuda_context=T_CTX - T_IMPORT,
            modules_and_lattice=T_RUN - T_CTX, run_call=T_END - T_RUN, to_end_of_run=T_END - T_PROC),
            seconds_by_part=tot, moves_detail=detail, environments_detail=edetail, factor_all_s=sum(m['factor_s'] for m in mv),
            assemble_s=sum(m.get('assemble_s', 0.0) for m in mv), blocks_factored_on_device=getattr(eng, 'blocks_dev', None), blocks_by_host_svd=getattr(eng, 'blocks_host', None),
            pool_threads=getattr(eng, 'factor_threads', None), small_factor=getattr(eng, 'small_factor', None), pool_peak_GiB=max([eng.peak/2**30] + [rw.get('peak_pool_GiB', 0.0) for rw in rows] + [x.get('pool_gib', 0.0) for x in getattr(eng, 'sweep_log', [])]),
            in_use_peak_GiB=(hook.peak/2**30 if hook else None), timing_comparable=(hook is None and not DUMP),
            env=dict(cores=len(os.sched_getaffinity(0)), OPENBLAS=os.environ.get('OPENBLAS_NUM_THREADS'), OMP=os.environ.get('OMP_NUM_THREADS'),
                     EDC_FACTOR_THREADS=os.environ.get('EDC_FACTOR_THREADS'), CUPY_CACHE_DIR=os.environ.get('CUPY_CACHE_DIR'), EDC_CACHE=os.environ.get('EDC_CACHE')))
if which in ('1slablut', '1slablutsplit', '1slablutprobe', '1slablutdev', '1slablutdevsplit'):
    summ['lut_table_peak_bytes'] = eng.lut_table_peak_bytes
    summ['lut_build_seconds'] = eng.prof.get('lut_build', 0.0)
    summ['lut_products'] = eng.lut_products
if which == '1slablutprobe':
    summ['lut_probe_seconds'] = sum(row['probe_seconds'] for row in eng.lut_probe)
    profile_output['lut_probe'] = eng.lut_probe
print('summary: ' + json.dumps(summ), flush=True)
json.dump(dict(summary=summ, sweeps=rows, moves=eng.moves, **profile_output), open(outf, 'w'))
