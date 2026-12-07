#!/usr/bin/env python3
"""Timing of su2_gpu versions on one card with the same start and schedule (acceptance of su2_gpu_v2.patch).

    su2v2_bench.py CODE_DIR VERSION Lx c D S2 K OUT.json [tail]

CODE_DIR: the code copy to import (clean or patched); VERSION: 1 (SU2GPU1) or 2 (SU2GPU2, patched copy only).  The
schedule is that of su2_gpu.py's command line and of su2_dmrg.ground_state: D/4 and D/2 with expansion 1e-2 and noise
1e-2, then edc.dmrg.layer.ALPHAS at D (tolerance 3e-5, 1e-6 for the last sweeps without expansion).  Seed 0 for every version.
Records per sweep: energy, wall seconds (cumulative from the engine's construction), products, solve / move / env
seconds, multiplets; at the end the true residual |H x - E x| of the centre tensor at layer 0 with the device product
of the same code (x normalised, E = <x|H|x>), the engine's pool peak, and the code version."""
import sys, os, time, json, hashlib
CODE = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(CODE, 'explore', 'dmrg')); sys.path.insert(0, CODE)
os.environ.setdefault('SU2GPU_VERSION', sys.argv[2])
import numpy as np
import cupy as cp
import su2_gpu as sg
import su2_dmrg as sd
import edc.dmrg.layer as ed

ver = sys.argv[2]; Lx, c, D, S2, K = (int(v) for v in sys.argv[3:8]); outp = sys.argv[8]; tail = len(sys.argv) > 9 and sys.argv[9] == 'tail'
src = os.path.join(CODE, 'explore', 'dmrg', 'su2_gpu.py'); sha = hashlib.sha256(open(src, 'rb').read()).hexdigest()
lat = ed.kagome_cylinder(Lx, c, tail=tail); t0 = time.perf_counter(); model = sd.SU2Model(lat); tm = time.perf_counter() - t0
cls = {'1': sg.SU2GPU1, '2': getattr(sg, 'SU2GPU2', None)}[ver]
if ver == '2' and os.environ.get('SU2V2_MINCOLS'):                     # threshold of the device Cholesky-QR2 path (a huge value: every block by host SVD)
    cls.min_cols = int(os.environ['SU2V2_MINCOLS'])
cp.cuda.Device().synchronize(); t0 = time.perf_counter(); eng = cls(model, S2, K); cp.cuda.Device().synchronize(); tc = time.perf_counter() - t0
res = dict(code=CODE, su2_gpu_sha256=sha, version=cls.version, min_cols=getattr(cls, 'min_cols', None), lattice=lat.name, N=lat.N, S=S2/2, K=K, D=D, seconds_model=tm, seconds_construct=tc, sweeps=[])
print(f'{cls.version} ({CODE}, su2_gpu.py sha256 {sha[:12]}): {lat.name}, N = {lat.N}, S = {S2/2:g}, K = {K}, D = {D}; model {tm:.1f} s, engine {tc:.1f} s', flush=True)
sched = [(max(min(D, 64), D//4), 1e-2, 3e-5, 1e-2), (max(min(D, 64), D//2), 1e-2, 3e-5, 1e-2)] + [(D, al, 3e-5 if al > 0 else 1e-6, 0.0) for al in ed.ALPHAS]
for sw, (Dw, al, tl, noise) in enumerate(sched):
    s0 = dict(eng.stats); ts = time.perf_counter(); E = eng.sweep(Dw, al, tl, noise); cp.cuda.Device().synchronize(); te = time.perf_counter()
    row = dict(sweep=sw + 1, D=Dw, expansion=al, tol=tl, noise=noise, E=E, seconds=te - ts, elapsed=te - t0, products=eng.stats['products'] - s0['products'],
               solve=eng.stats['t_solve'] - s0['t_solve'], move=eng.stats['t_move'] - s0['t_move'], env=eng.stats['t_env'] - s0['t_env'],
               multiplets=max(eng.bond_multiplets()), discarded=eng.stats['truncation'])
    res['sweeps'].append(row)
    print(f'  sweep {sw+1:2d} D={Dw:4d} exp={al:.0e}: E = {E:.10f} | {te-ts:7.2f} s (elapsed {te-t0:8.2f}) | products {row["products"]:5d} | solve {row["solve"]:.1f}, move {row["move"]:.1f}, '
          f'env {row["env"]:.1f} | {row["multiplets"]} multiplets', flush=True)
    json.dump(res, open(outp, 'w'), indent=1)
H = sg.Product(eng, 0); x = cp.asarray(H.lay.to_M(eng, eng.T[0])); x /= cp.linalg.norm(x); Hx = H.apply(x).copy(); Ex = float(x @ Hx)
res.update(true_residual=float(cp.linalg.norm(Hx - Ex*x)), E_of_final_vector=Ex, peak_pool_gb=max(eng.peak, cp.get_default_memory_pool().total_bytes())/2**30,
           wall_seconds=time.perf_counter() - t0, blocks_dev=getattr(eng, 'blocks_dev', None), blocks_host=getattr(eng, 'blocks_host', None), prof=dict(eng.prof))
json.dump(res, open(outp, 'w'), indent=1)
print(f'final: E = {res["sweeps"][-1]["E"]:.12f}, <x|H|x> = {Ex:.12f}, true residual |Hx - Ex| {res["true_residual"]:.2e}; wall {res["wall_seconds"]:.1f} s; pool peak {res["peak_pool_gb"]:.2f} GB'
      + (f'; blocks factorised on the device / host {res["blocks_dev"]} / {res["blocks_host"]}' if res['blocks_dev'] is not None else ''), flush=True)
