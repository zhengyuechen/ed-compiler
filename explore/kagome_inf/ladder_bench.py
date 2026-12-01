#!/usr/bin/env python3
"""Benchmark for uexc.py from the ED engine of the compiler: the periodic two-leg Heisenberg ladder, lowest level of
every block (momentum k per rung, parity under the exchange of the two legs) with edc_k.KEngine (any abelian group at
any momentum; generated C / OpenMP product).

    ladder_bench.py ENGINE_DIR out.json N1 [N2 ...] [Jleg=1.0] [Jperp=1.0] [threads=16] [check=other.json]

Spins: site 2 x + y, rung x = 0 ... N-1, leg y = 0, 1.  Group: N translations along the ladder times the exchange of
the legs (2 N elements).  Ground state: S_z = 0, k = 0, parity +1 (N even).  Excitations: S_z = 1, parity -1 (one rung
triplet) and +1, k = 2 pi n / N, n = 0 ... N/2; energies also relative to the ground state.
check=: an independent calculation (ladder_ed.py, scipy, sizes up to 12 rungs) is compared level by level."""
import sys, os, json, time, cmath
V = sys.argv[1]; sys.path.insert(0, V)
import numpy as np
import edc, edc_k


def ladder(N, Jperp, Jleg):
    m = edc.SpinHalfModel(2*N)
    for x in range(N):
        m.heisenberg(2*x, 2*x+1, Jperp)
        for y in range(2):
            m.heisenberg(2*x+y, 2*((x+1) % N)+y, Jleg)
    return m


def group(N):
    return [[2*((x+k) % N)+(y ^ s) for x in range(N) for y in range(2)] for s in range(2) for k in range(N)]


def chars(N, q, parity):
    return [cmath.exp(-2j*cmath.pi*q*k/N)*(parity if s else 1) for s in range(2) for k in range(N)]


if __name__ == '__main__':
    pos = [a for a in sys.argv[2:] if '=' not in a]; kw = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a); Jleg = float(kw.get('Jleg', 1.0)); Jperp = float(kw.get('Jperp', 1.0)); nt = int(kw.get('threads', 16))
    out = dict(engine='ed-compiler edc_k.KEngine', Jleg=Jleg, Jperp=Jperp, sizes={}); other = json.load(open(kw['check']))['sizes'] if kw.get('check') else {}
    for N in map(int, pos[1:]):
        t0 = time.perf_counter(); md = ladder(N, Jperp, Jleg); g = group(N); eng = edc_k.KEngine(md, N, g, chars(N, 0, 1), threads=nt); E0, it, _ = eng.ground_energy(tol=1e-13); d0 = eng.dim; del eng
        rec = dict(E0=float(E0), E0_per_spin=float(E0)/(2*N), dimension_ground=d0, levels=[]); print(f'N = {N} rungs: ground state {E0:.10f} ({E0/(2*N):.8f} per spin), block of {d0} states', flush=True)
        for q in range(N//2+1):
            for parity in (-1, 1):
                eng = edc_k.KEngine(md, N+1, g, chars(N, q, parity), threads=nt); e, it, dt = eng.ground_energy(tol=1e-13); rec['levels'].append(dict(kn=q, k_over_pi=2*q/N, parity=parity, E=[float(e)], gap=[float(e-E0)], dimension=eng.dim, iterations=it, seconds=dt))
                print(f'  k = {2*q/N:.4f} pi, leg parity {parity:+d}: {e-E0:.8f}   ({eng.dim} states, {it} steps, {dt:.1f} s)', flush=True); del eng
        rec['seconds'] = time.perf_counter()-t0; out['sizes'][str(N)] = rec; json.dump(out, open(pos[0], 'w'), indent=1)
        if str(N) in other:
            ref = {(r['kn'], r['parity']): r['gap'][0] for r in other[str(N)]['levels']}; d = max(abs(r['gap'][0]-ref[(r['kn'], r['parity'])]) for r in rec['levels']); d0 = abs(rec['E0']-other[str(N)]['E0'])
            print(f'  independent calculation (scipy): ground state differs by {d0:.1e}, largest difference of a level {d:.1e}'); assert d < 1e-7 and d0 < 1e-8
