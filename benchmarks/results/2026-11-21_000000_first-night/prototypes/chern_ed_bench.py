#!/usr/bin/env python3
"""Timing only (assistant, 2026-11-20): the sector solves of one N=8 (6x4) many-body Chern point, done with
the frozen project functions exactly as production does them (kernel -> block -> eigsh k=6, tol 1e-11,
single-thread workers).  36 twists x 3 ground-state sectors = 108 solves.
Usage: chern_ed_bench.py <scripts_dir> <workers>"""
import os, sys, time, json, platform
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.dont_write_bytecode = True
SCRIPTS, WORKERS = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, SCRIPTS)
import phase109e_stage14g_flow as flow   # frozen: pins BLAS threads to 1 before NumPy
import numpy as np, scipy
from scipy.sparse.linalg import eigsh
from phase109a_stage14f_model import block
from phase11_2d_momentum_sectors import split_sectors
import multiprocessing as mp
LX, LY, N, S2, BAND, MESH = 6, 4, 8, 0.8, 'B', 6
SECTORS = (0, 8, 16)
_states = None
def _init():
    global _states
    _states = split_sectors(LX, LY, N)
def solve(task):
    sector, tx, ty = task
    t0 = time.perf_counter()
    pairs, t = flow.twisted_pair_kernel(LX, LY, S2, BAND, tx, ty)
    t1 = time.perf_counter()
    h, herm = block(_states[sector], pairs, t)
    t2 = time.perf_counter()
    n = h.shape[0]
    es, vs = eigsh(h, k=6, which='SA', tol=1e-11, v0=np.ones(n, complex)/np.sqrt(n))
    t3 = time.perf_counter()
    return dict(sector=sector, kernel=t1-t0, build=t2-t1, eigsh=t3-t2, total=t3-t0,
                e0=float(np.sort(es)[0]), nnz=int(h.nnz), dim=n)
if __name__ == '__main__':
    ang = 2*np.pi*np.arange(MESH)/MESH
    tasks = [(s, float(x), float(y)) for x in ang for y in ang for s in SECTORS]
    _init()
    serial = [solve(t) for t in tasks[:12]]
    med = lambda k: float(np.median([r[k] for r in serial]))
    t0 = time.perf_counter()
    with mp.get_context('spawn').Pool(WORKERS, initializer=_init) as pool:
        t1 = time.perf_counter()
        rows = pool.map(solve, tasks, chunksize=1)
        wall = time.perf_counter()-t1
    cpu = platform.processor()
    try:
        cpu = [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    except Exception:
        pass
    print(json.dumps(dict(cpu=cpu, host=platform.node(), numpy=np.__version__, scipy=scipy.__version__,
        python=sys.version.split()[0], workers=WORKERS, solves=len(tasks), dim=serial[0]['dim'], nnz=serial[0]['nnz'],
        serial_median=dict(kernel=med('kernel'), build=med('build'), eigsh=med('eigsh'), total=med('total')),
        parallel_wall_seconds=wall, parallel_solves_per_minute=60*len(tasks)/wall,
        parallel_median=dict(build=float(np.median([r['build'] for r in rows])), eigsh=float(np.median([r['eigsh'] for r in rows])),
                             total=float(np.median([r['total'] for r in rows]))),
        e0_sum=float(sum(r['e0'] for r in rows)), loadavg=list(os.getloadavg()))))
