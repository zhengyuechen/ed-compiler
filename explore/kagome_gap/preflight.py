#!/usr/bin/env python3
"""Can the largest layer of a saved state be solved at bond dimension D on this card?  (kagome gap stage 4)

    preflight.py ENGINE_DIR Lx c D file.npz [sweeps=2]

The state is read back with the frozen engine (v3gr2: memory pool freed before every solve and move; a solve that runs out
of device memory is repeated with 24, then 16 Krylov vectors) and swept `sweeps` times at D with the first expansion of
the standard ladder (1e-2, tolerance 3e-5): after the first sweep the bonds are at D, so the second sweep solves the
largest tensors.  Per sweep: energy, largest bond, the largest tensor and the size of its block of 40 Krylov vectors,
how many solves fell back to a smaller reserve and which reserves failed, the largest residual / tolerance, peak of the
memory pool.  Exit code 0 if every solve went through.  Nothing is saved."""
import sys, time
V = sys.argv[1]; sys.path.insert(0, V)
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_gpu3gr as g
Lx, c, D = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); f = sys.argv[5]; nsw = int(sys.argv[6]) if len(sys.argv) > 6 else 2
model = ed.Model(ed.kagome_cylinder(Lx, c)); eng = st.load_state(f, model, cls=g.DMRGGPU3gr); assert eng.loaded['centre'] == 0
print(f'preflight: {model.lat.name}, {f.split("/")[-1]}, file energy {eng.loaded["energy"]:.10f}, largest bond {max(int(b.dims.sum()) for b in eng.bond)}, engine {eng.version}', flush=True)
for s in range(nsw):
    t0 = time.perf_counter(); E = eng.sweep(D, 1e-2, 3e-5); sw = eng.sweep_log[-1]
    es = [e for e in eng.reslog if e['sweep'] == eng.sweep_no]; nmax = max(e['n'] for e in es); big = [e for e in es if e['n'] >= 0.8*nmax]
    oom = [o for o in getattr(eng, 'oom', []) if o['sweep'] == eng.sweep_no]; failed = sorted({o['reserve'] for o in oom}, reverse=True)
    print(f'preflight sweep {s+1} at D = {D}: E = {E:.10f}, largest bond {sw["largest_bond"]}, largest tensor {nmax:.3e} numbers ({nmax*8/2**30:.2f} GiB; 40 Krylov vectors = {40*nmax*8/1e9:.1f} GB), '
          f'{len(es)} solves, {len(big)} on the largest tensors, memory fallbacks {len(oom)} (reserves that did not fit: {failed or "none"}; smallest reserve used {min([40] + [{40: 24, 24: 16}[o["reserve"]] for o in oom])}), '
          f'largest residual / tolerance {max(e["residual"]/e["tolerance"] for e in es):.2f}, pool peak {sw["pool_gib"]:.1f} GiB, {time.perf_counter()-t0:.0f} s', flush=True)
print('preflight ok: every layer solve went through', flush=True)
