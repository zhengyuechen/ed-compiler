#!/usr/bin/env python3
"""Driver of the real-space parallel DMRG prototype (edc_dmrg_rsp) and of its one-GPU reference (same engine, same
schedule, the same record of every solve).

    rsp_run.py serial Lx c D nup K out.json [engine=1slab] [seed=0] [sweeps=9] [tol=3e-5]
    srun -n p --gpu-bind=none rsp_run.py rsp Lx c D nup K out_prefix [bounds=b1,b2,..] [engine=1slab] [seed=0] [sweeps=9]
                                                                       [backend=auto|ipc|nccl|tcp] [share=1]
rsp: one process per rank (SLURM_PROCID), device SLURM_LOCALID (every task must see every card: --gpu-bind=none);
share=1 puts all ranks on card 0 (logic tests only; use backend=tcp).  Writes out_prefix.rank<k>.json per rank."""
import time
T_PROC = time.time()
import sys, os, json
here = os.environ.get('EDC_TREE') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, here)
import numpy as np
mode = sys.argv[1]; Lx, c, D, nup, K = (int(x) for x in sys.argv[2:7]); out = sys.argv[7]; opts = dict(a.split('=', 1) for a in sys.argv[8:])
rank = int(os.environ.get('SLURM_PROCID', '0')) if mode == 'rsp' else 0; size = int(os.environ.get('SLURM_NTASKS', '1')) if mode == 'rsp' else 1
import cupy as cp
dev = 0 if opts.get('share') == '1' else int(os.environ.get('SLURM_LOCALID', '0')) % cp.cuda.runtime.getDeviceCount()
cp.cuda.Device(dev).use(); cp.zeros(1).sum(); DEV = cp.cuda.runtime.getDeviceProperties(dev)['name'].decode()
import edc_dmrg as ed, edc_dmrg_rsp as rsp
cls = rsp.engine_class(opts.get('engine', '1slab')); seed = int(opts.get('seed', 0)); sweeps = int(opts['sweeps']) if 'sweeps' in opts else None
tol = float(opts.get('tol', 3e-5)); lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); alphas = [float(x) for x in opts['alphas'].split(',')] if 'alphas' in opts else None; sched = rsp.schedule(D, sweeps, tol, alphas)
head = dict(opts=opts, mode=mode, lattice=lat.name, N=lat.N, layers=model.n, D=D, nup=nup, K=K, seed=seed, engine=cls.version, device=DEV, tree=here,
            schedule=sched, env={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'EDC_DMRG_THREADS', 'SLURM_JOB_ID', 'CUDA_VISIBLE_DEVICES')})
print(f'{lat.name}, N = {lat.N}, {model.n} layers, nup = {nup}, K = {K}, D = {D}, {cls.version}, {mode} rank {rank}/{size}, card {dev} of '
      f'{cp.cuda.runtime.getDeviceCount()} (CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}, SLURM_LOCALID={os.environ.get("SLURM_LOCALID")}) {DEV}', flush=True)
if mode == 'rsp' and size > 1 and cp.cuda.runtime.getDeviceCount() < 2 and opts.get('share') != '1':
    raise SystemExit(f'rank {rank}: only one card visible; launch with srun --gres=gpu:h100:<cards> --gpu-bind=none')


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


if mode == 'serial':
    def dump(eng, info, final=False):
        T_END = time.time()
        rec = dict(head, T0=eng.t_origin, t_init=info['t_init'], rows=info['rows'], solves=eng.solves_rec, moves=eng.moves_rec, prof=eng.prof,
                   pool_peak_gib=max(r['pool_gib'] for r in info['rows']), oom=getattr(eng, 'oom', []), reslog=getattr(eng, 'reslog', []),
                   bonds=eng.bond_sizes(), total=info['rows'][-1]['t'], process=T_END-T_PROC, complete=final)
        json.dump(jsonable(rec), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    eng, info = rsp.serial(model, D, nup, K, cls, seed=seed, sweeps=sweeps, tol=tol, after=dump, alphas=alphas, deadline=float(opts['deadline']) if 'deadline' in opts else None)
    T_END = time.time(); dump(eng, info, final=True)
    print(f'serial: E = {info["rows"][-1]["E"]:.10f}, total {T_END-eng.t_origin:.1f} s', flush=True)
    sys.exit(0)

import edc_link
bounds = [0] + [int(x) for x in opts['bounds'].split(',')] + [model.n] if 'bounds' in opts else rsp.default_bounds(model, D, size)
assert len(bounds)-1 == size, (bounds, size)
base = int(opts.get('port', 46000 + (int(os.environ.get('SLURM_JOB_ID', '0')) % 1000)*4)); backend = opts.get('backend', 'auto')
left = edc_link.Link.open(rank=1, port=base+rank-1, device=dev, backend=backend) if rank > 0 else None
right = edc_link.Link.open(rank=0, port=base+rank, device=dev, backend=backend) if rank < size-1 else None
for L in (left, right):
    if L is not None:
        L.barrier()
links = {k: (L.info['backend'] if L is not None else None) for k, L in (('left', left), ('right', right))}
print(f'rank {rank}: bounds {bounds}, links {links}', flush=True)
T0 = time.time(); C = rsp.recorded(cls); eng = C(model, nup, K, seed=seed); eng.t_origin = T0; t_init = time.time()-T0
seg = rsp.Segment(eng, rank, bounds, left, right); seg.cut_sweep = opts.get('cutsweep') == '1'; seg.lr_solve = opts.get('lrsolve', '1') == '1'; ns = int(opts.get('nserial', 1))
E0 = seg.setup(sched[ns-1], before=sched[:ns-1]); t_setup = time.time()-T0
dig = np.frombuffer(bytes.fromhex(seg.digest), dtype=np.uint8)
for L in (left, right):
    if L is not None:
        other = cp.asnumpy(L.sendrecv(dig))
        if not np.array_equal(other, dig):
            raise SystemExit(f'rank {rank}: the serial setup differs from the neighbour (digest {seg.digest})')
print(f'rank {rank}: setup E = {E0:.10f}, {t_setup:.1f} s (init {t_init:.1f} s), digest {seg.digest[:12]} equal to neighbours', flush=True)


def dump(seg, final=False):
    T_END = time.time()
    rec = dict(head, rank=rank, size=size, bounds=bounds, links=links, T0=T0, t_init=t_init, t_setup=t_setup, E_setup=E0, digest=seg.digest,
               steps=seg.steps, phases=seg.phases, solves=eng.solves_rec, moves=eng.moves_rec, prof=eng.prof, pool_peak_gib=float(eng.peak)/2**30,
               oom=getattr(eng, 'oom', []), reslog=getattr(eng, 'reslog', []), total=T_END-T0, process=T_END-T_PROC, complete=final)
    json.dump(jsonable(rec), open(f'{out}.rank{rank}.json.tmp', 'w')); os.replace(f'{out}.rank{rank}.json.tmp', f'{out}.rank{rank}.json')


seg.run(sched[ns:], first_sweep=ns+1, after=dump)
T_END = time.time(); dump(seg, final=True)
print(f'rank {rank}: done, total {T_END-T0:.1f} s', flush=True)
for L in (left, right):
    if L is not None:
        L.barrier()
for L in (left, right):
    if L is not None:
        L.close()
