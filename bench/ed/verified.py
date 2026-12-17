#!/usr/bin/env python3
"""Single-process-per-attempt ED pilot. See VERIFIED.md for CLI examples and coverage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from bench_metrics import Metrics, memory_record, reject

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
CASES = {
    'K12': dict(periods=[[2, 0], [0, 2]], J=[1.0], nup=6, irrep='X2', dim=10,
                reference=-5.444875216971854),
    'K24': dict(periods=[[2, 2], [-2, 2]], J=[1.0, 0.05], nup=12, irrep='X0', dim=43276,
                reference=-10.773958600854305),
    'T24': dict(lattice='triangular', periods=[[6, 0], [0, 4]], J=[1.], nup=12, irrep='X0',
                dim=29394, reference=-13.255980004396003),
    'S24': dict(lattice='square', periods=[[6, 0], [0, 4]], J=[1.], nup=12, irrep='X0',
                dim=15578, reference=-16.552513793979),
    'K36': dict(periods=[[2, 2], [-2, 4]], J=[1.], nup=18, irrep='X0',
                dim=31527894, reference=-15.78155511898906),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source():
    files = [Path(__file__), Path(__file__).with_name('bench_metrics.py')]
    files.extend(Path(__file__).with_name(name) for name in ('reference_k12.py', 'physical_vectors.py', 'matched_start.py'))
    files.extend(sorted((ROOT / 'explore' / 'su2ed').glob('*.py')))
    files.extend(sorted((ROOT / 'src' / 'edc').rglob('*.py')))
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in files}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def external(cl, model, c):
    # Gamma only. Choose independent cyclic translation factors for each of the two tori.
    import numpy as np
    import quspin
    from quspin.basis import spin_basis_general
    from quspin.operators import hamiltonian
    char = cl.irrep_table((0., 0.))[c['irrep']]
    rot = 'R1' if cl.N == 12 else 'R2' if cl.kind == 'square' else 'R3'
    mirror = next((op for op in cl.point_ops() if op.startswith('S')), None)
    tx = np.asarray(cl.tx)
    ty = np.asarray(cl.ty)
    if cl.kind == 'kagome' and cl.N == 24:
        ty = tx[ty]
    sym = dict(tx=(tx, 0), ty=(ty, 0), inversion=(-1-np.arange(cl.N), 0),
               rotation=(cl.point_perm(rot), (3 if cl.N == 12 else 1) if char[rot].real < 0 else 0))
    if mirror:
        sym['mirror'] = (cl.point_perm(mirror), int(char[mirror].real < 0))
    basis = spin_basis_general(cl.N, Nup=c['nup'], pauli=0, **sym)
    # Use the same physical bond list and permutations. QuSpin builds the basis and matrix.
    bonds = [[float(z), int(i), int(j)] for (i, j), (xy, z) in model.bonds.items() if xy == z]
    assert len(bonds) == len(model.bonds)
    H = hamiltonian([[op, bonds] for op in ('xx', 'yy', 'zz')], [], basis=basis,
                    dtype=np.float64, check_herm=True, check_pcon=True, check_symm=True)
    return H, quspin.__version__, [rot, mirror]


def run(row, met):
    import numpy as np
    import scipy
    from edc.lattice.clusters import LatticeCluster
    from edc.ed.sub import SubEngine
    from edc.ed.glayout import LayoutEngine
    from edc.hubbard.sym import ground_state_vector, _random_vector, lanczos
    cfg, c = row['config'], row['case']
    backend, device = cfg['backend'], cfg['device']
    mem, q = row['memory'], row['quality']
    hw = row['hardware']
    hw.update(numpy=np.__version__, scipy=scipy.__version__)
    row.update(search_domain='M=0, Gamma, flip=+1, ' + c['irrep'], comparison='sector')
    if backend in ('su2', 'dense'):
        from reference_k12 import run_reference
        return run_reference(row, met)
    xp = np
    if device == 'gpu':
        import cupy as cp
        from cupy.cuda import compiler
        xp = cp
        met.gpu(cp, cfg['pool_bytes'])
        rt = cp.cuda.runtime
        p = rt.getDeviceProperties(0)
        hw.update(gpu=p['name'].decode(), total_bytes=p['totalGlobalMem'], cupy=cp.__version__,
                  pci=cp.cuda.Device(0).pci_bus_id, cuda_runtime=rt.runtimeGetVersion(),
                  cuda_driver=rt.driverGetVersion(), capability=cp.cuda.Device(0).compute_capability)
        met.nested_timer(compiler, '_compile_using_nvrtc_no_warning', 'compilation_nested')
    elif backend != 'quspin':
        import edc
        met.nested_timer(edc, 'compile_source', 'compilation_nested')
    if backend == 'layout':
        met.nested_timer(LayoutEngine, '_choose_mode', 'planning_nested')
    with met.phase('model'):
        cl = LatticeCluster(c['lattice'], *c['periods'])
        model = cl.heisenberg(*c['J'])
        args = (model, c['nup'], cl, (0., 0.), c['irrep'], 1)
    with met.phase('basis'):
        if backend == 'quspin':
            H, hw['quspin'], row['generators'] = external(cl, model, c)
            dim = int(H.Ns)
            row['engine'] = 'QuSpin/SciPy'
            row['device'] = 'cpu'
            A = H.static.tocsr()
            product = A.dot
        else:
            eng = LayoutEngine(*args, device=device, pair_unroll=True) if backend == 'layout' else SubEngine(*args, device=device, stored=False)
            row['engine'] = type(eng).__name__
            dim = int(eng.dim)
            row['device'] = 'cpu' if eng.xp is np else 'gpu'
            if eng.xp is not xp or eng.device != device or not eng.real:
                raise RuntimeError('unexpected engine, device or precision')
            def product(x):
                y = xp.empty_like(x)
                eng.matvec(x, y)
                return y
    q.update(dimension=dim, sector_ok=(dim == c['dim']))
    if not q['sector_ok']:
        return 'wrong_sector'
    fields = mem['components']
    fields.update(one_vector=8*dim, communication=0, workspace=None, basis=None, connectivity=None)
    if backend == 'quspin':
        fields.update(basis=int(H.basis.states.nbytes),
                      connectivity=int(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes))
    elif backend == 'layout':
        row.update(expand=eng.expand, fold=eng.fold)
        fields.update(workspace=sum(a.nbytes for a in (eng._buf or ()) + (getattr(eng, '_pbuf', None) or ())),
                      layout_index=int(eng.stored_bytes))
    else:
        fields.update(basis=sum(a.nbytes for a in (eng.dev if device == 'gpu' else eng.arrs).values()), connectivity=0)
        if cfg['storage'] != 'fly':
            with met.phase('connectivity'):
                partial = cfg['storage'] == 'partial'
                cap = cfg['table_bytes']
                if cap is not None:
                    # Production accounts for the final offset and compact LUT.
                    row['budget_scope'] = 'persistent stored payload'
                if not eng.build_stored(budget_bytes=cap, partial=partial):
                    return 'table_budget'
                if partial != (0 < eng.stored_rows < dim):
                    return 'storage_mismatch'
                if eng._st.get('blocks') is not None:
                    return 'unsupported_colblocks'
                fields['connectivity'] = sum(a.nbytes for a in eng._st.values() if isinstance(a, xp.ndarray))
                row.update(stored_rows=int(eng.stored_rows), planner_table_bytes=int(eng.stored_bytes))
                if row['planner_table_bytes'] != fields['connectivity']:
                    return 'table_estimate'
                if cap is not None and fields['connectivity'] > cfg['table_bytes']:
                    return 'table_budget'
    task_energy = cfg['task'] == 'energy'
    if cfg['start'] == 'matched':
        from matched_start import matched
        with met.phase('initial_state'):
            if backend == 'quspin':
                states, order = H.basis.states, np.arange(cl.N-1, -1, -1)
            else:
                states = eng.dev['ST'].get() if device == 'gpu' else eng.arrs['ST']
                order = eng._order
            if len(states) != dim:
                return 'missing_representatives'
            v, row['initial'] = matched(cl, c['irrep'], states, order, cfg['seed'], product, xp)
    with met.phase('warmup'):
        if cfg['start'] == 'native':
            v = _random_vector(xp, dim, True, cfg['seed'])
        w = product(v)
        assert w.dtype == xp.float64
    with met.phase('matvec'):
        z = product(v)
    del w, z
    if cfg['spike_bytes']:
        with met.phase('transient'):
            before = met.pool.used_bytes()
            spike = xp.empty(cfg['spike_bytes'], dtype=xp.uint8)
            del spike
            mem['spike'] = [before, met.pool.used_bytes()]
    external_solver = backend in ('quspin', 'cupy', 'scipy')
    if external_solver:
        if backend == 'cupy':
            from cupyx.scipy.sparse.linalg import eigsh, LinearOperator
        else:
            from scipy.sparse.linalg import eigsh, LinearOperator
        op = A if backend == 'quspin' else LinearOperator((dim, dim), matvec=product, dtype=xp.float64)
        row['native_rng'] = 'delegated to eigsh' if cfg['start'] == 'native' else None
        row['solver'] = eigsh.__module__ + '.eigsh'
        with met.phase('solve'):
            result = eigsh(op, k=1, which='SA',
                           v0=v if cfg['start'] == 'matched' else None,
                           tol=1e-12, maxiter=cfg['maxit'],
                           return_eigenvectors=not task_energy)
            if task_energy:
                E = float(result[0])
            else:
                vals, vectors = result
                E = float(vals[0])
                psi = xp.ascontiguousarray(vectors[:, 0])
        row['stop'] = 'eigsh_returned'
    else:
        kw = dict(seed=cfg['seed'], v0=v if cfg['start'] == 'matched' else None, tol=1e-12, maxit=cfg['maxit'],
                  rtol=None if cfg['stop_rule'] == 'energy' else 1e-12)
        if cfg['stop_rule'] == 'target':
            kw.update(rtol=None, residual_atol=0.1*cfg['target']*abs(c['J'][0]), stable=1)
        del v
        with met.phase('solve'):
            if cfg['stop_rule'] in ('force-krylov', 'target') or cfg['start'] == 'matched':
                E, steps, _ = lanczos(eng, small=0, **kw)
            else:
                E, steps, _ = eng.ground_energy(**kw)
        row['steps'] = int(steps)
        if 'dense' in eng._lanczos:
            row['solver'] = 'numpy.linalg.eigh'
            row['stop'] = 'dense'
            row['device'] = 'cpu' if device == 'cpu' else 'gpu_matvec_cpu_eigh'
        else:
            row['solver'] = 'edc.lanczos'
            row['stop'] = ('breakdown' if eng._lanczos['B'][-1] < 1e-12 else
                           'iteration_limit' if steps >= cfg['maxit'] else cfg['stop_rule'])
        if not task_energy:
            with met.phase('reconstruction'):
                psi, _, _ = ground_state_vector(eng, refine=0)
    with met.phase('verification'):
        if task_energy:
            q.update(energy=float(E), energy_error=abs(float(E)-c['reference'])/abs(c['J'][0]),
                     eigenpair_ok=None)
            return
        if not isinstance(psi, xp.ndarray) or psi.dtype != xp.float64:
            return 'wrong_device'
        # Evaluate at the value being reported, not the refined Rayleigh quotient.
        y = product(psi)
        norm = float(xp.linalg.norm(psi))
        q.update(energy=float(E), norm=norm, rayleigh=float(xp.vdot(psi, y).real)/(norm*norm),
                 residual=float(xp.linalg.norm(y - E*psi))/(abs(c['J'][0])*norm),
                 energy_error=abs(float(E)-c['reference'])/abs(c['J'][0]))


def worker(row):
    met = Metrics(row)
    try:
        issue = run(row, met)
    except Exception as error:
        traceback.print_exc()
        row['error'] = repr(error)
        issue = 'out_of_memory' if isinstance(error, MemoryError) or type(error).__name__ == 'OutOfMemoryError' else 'exception'
    finally:
        met.close()
    if issue is None:
        issue = reject(row)
    q, cfg = row['quality'], row['config']
    if q.get('residual') is not None:
        q['eigenpair_ok'] = bool(0 <= q['residual'] <= cfg['target'])
    if q.get('energy_error') is not None:
        q['matches_reference'] = bool(q['energy_error'] <= cfg['energy_atol'])
    row['time_s']['communication'] = 0.0
    row.update(status='rejected' if issue else 'accepted', failure=issue)
    return row


def main():
    if sys.argv[1:2] == ['--worker']:
        path = Path(sys.argv[2])
        record = worker(json.loads(path.read_text()))
        path.write_text(json.dumps(record, allow_nan=False))
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('case', choices=CASES)
    ap.add_argument('backend', choices=['sub', 'layout', 'scipy', 'cupy', 'quspin', 'dense', 'su2'])
    ap.add_argument('--device', choices=['cpu', 'gpu'], required=True)
    ap.add_argument('--storage', choices=['fly', 'full', 'partial'], default='fly')
    ap.add_argument('--stop-rule', choices=['energy', 'projected', 'force-krylov', 'target'], default='projected')
    ap.add_argument('--start', choices=['native', 'matched'], default='native')
    ap.add_argument('--task', choices=['energy', 'eigenpair'], default='eigenpair')
    ap.add_argument('--table-bytes', type=int)
    ap.add_argument('--pool-bytes', type=int)
    ap.add_argument('--spike-bytes', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--target', type=float, default=1e-8, choices=[1e-6, 1e-8, 1e-10])
    ap.add_argument('--energy-atol', type=float, default=1e-9)
    ap.add_argument('--maxit', type=int, default=500)
    ap.add_argument('--out', type=Path, required=True, help='new directory with one result and two logs')
    ap.add_argument('--cache', type=Path, required=True, help='dedicated root for compiler caches')
    ap.add_argument('--revision', required=True, help='base source revision, supplemented with a content hash')
    args = ap.parse_args()
    if args.start == 'matched' and (args.backend in ('layout', 'su2', 'dense') or args.case == 'K36'):
        ap.error('matched starts require explicit orbit representatives on a 12- or 24-site case')
    if args.backend == 'quspin' and args.case == 'K36':
        ap.error('independent QuSpin construction is limited to pilot cases up to 24 sites')
    if args.energy_atol < 0 or not (args.energy_atol < float('inf')):
        ap.error('energy tolerance must be finite and nonnegative')
    if args.backend in ('su2', 'dense') and (args.task != 'eigenpair' or args.case != 'K12' or args.device != 'cpu' or
                                            args.storage != 'fly' or args.stop_rule != 'projected'):
        ap.error('the dense and su2 reference lanes require K12 on CPU with default options')
    if args.backend in ('quspin', 'scipy') and args.device != 'cpu' or args.backend == 'cupy' and args.device != 'gpu':
        ap.error('incompatible solver and device')
    if args.backend in ('quspin', 'layout') and args.storage != 'fly':
        ap.error('storage flag applies to SubEngine only')
    if args.backend in ('quspin', 'cupy', 'scipy') and args.stop_rule != 'projected':
        ap.error('external solvers use their own stopping rules')
    if (args.storage == 'partial' and not args.table_bytes) or (args.storage == 'fly' and args.table_bytes is not None):
        ap.error('use a table budget with partial or full storage')
    if args.device == 'cpu' and (args.pool_bytes is not None or args.spike_bytes):
        ap.error('pool limit and spike require a GPU')
    if any(x is not None and x <= 0 for x in (args.pool_bytes, args.table_bytes, args.maxit)) or args.spike_bytes < 0:
        ap.error('budgets and maxit must be positive')
    cfg = {k:v for k,v in vars(args).items() if k not in ('out','cache','revision')}
    if args.backend in ('quspin','cupy','scipy'):
        cfg['stop_rule'] = 'eigsh'
    if args.backend in ('quspin','layout'):
        cfg['storage'] = 'csr' if args.backend == 'quspin' else 'auto'
    if args.backend in ('su2', 'dense'):
        cfg.update(storage='dense', stop_rule='dense')
    args.out.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=True)
    cfg['cache'] = 'populated' if any(p.is_file() for p in args.cache.rglob('*')) else 'empty'
    env = dict(os.environ, EDC_CACHE=str(args.cache.resolve() / 'edc'),
               CUPY_CACHE_DIR=str(args.cache.resolve() / 'cupy'), CUDA_CACHE_PATH=str(args.cache.resolve() / 'cuda'))
    hw = dict(host=platform.node(), machine=platform.machine(), python=platform.python_version(),
              affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              threads={k:env.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
    if Path('/proc/cpuinfo').exists():
        hw['cpu'] = next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                          if l.startswith('model name')), None)
    row = dict(schema='symkrylov.ed/2', revision=args.revision, source_sha256=source(), command=sys.argv,
               slurm=env.get('SLURM_JOB_ID'), hardware=hw, config=cfg, precision='fp64',
               scope='eigensolver' if args.backend in ('cupy', 'scipy') else
                     'reference' if args.backend in ('dense', 'su2') else 'package',
               case=dict(CASES[args.case], lattice=CASES[args.case].get('lattice', 'kagome'), k=[0, 0], flip=1),
               status='started', failure=None, quality={}, time_s={}, memory=memory_record(),
               engine=None, device=None, solver=None, stop=None)
    if args.backend in ('su2', 'dense'):
        row['case']['dim'] = 48 if args.backend == 'su2' else 924
    path = args.out / 'result.json'
    path.write_text(json.dumps(row, allow_nan=False))
    start = time.perf_counter()
    with (args.out/'stdout').open('w') as out, (args.out/'stderr').open('w') as err:
        p = subprocess.run([sys.executable, __file__, '--worker', str(path)], env=env, stdout=out, stderr=err)
    wall = time.perf_counter() - start
    if p.returncode:
        row.update(status='rejected', failure='process_exit')
    else:
        row = json.loads(path.read_text())
    row['returncode'] = p.returncode
    row['time_s']['process_wall'] = wall
    tmp = args.out / 'result.tmp'
    tmp.write_text(json.dumps(row, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)
    print(args.out.name, row['status'], row['failure'], row['quality'], 'elapsed', wall, flush=True)
    if row['failure']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
