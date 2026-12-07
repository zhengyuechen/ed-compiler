#!/usr/bin/env python3
"""The 1/9 magnetisation plateau of the kagome XXZ model on a cylinder, against the anisotropy Delta.

H = sum_<ij> [ S^x S^x + S^y S^y + Delta S^z S^z ].  Cylinder YC(2c) with Lx whole unit-cell columns, N = 3 c Lx spins;
the plateau at m / m_sat = 1/9 is the sector S_z = N / 18.  For every Delta: lowest level of the three sectors
S_z = N/18 - 1, N/18, N/18 + 1 in every momentum around the cylinder, and from them
    width = E(S+1) + E(S-1) - 2 E(S)        (the range of field over which the magnetisation stays at 1/9)
    gap_K = E(S, K = 1) - E(S, K = 0)       (how close a state with momentum 2 pi / c lies to the lowest one)
Usage: kagome_plateau_scan.py Lx c D Delta1,Delta2,... [out.jsonl] [J2a,J2b,...]
With a list of J2 (second-neighbour coupling) the scan runs over J2 at the first Delta of the list."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc.dmrg.layer as ed

Lx, c, D = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); deltas = [float(v) for v in sys.argv[4].split(',')]
out = open(sys.argv[5], 'a') if len(sys.argv) > 5 else None
j2s = [float(v) for v in sys.argv[6].split(',')] if len(sys.argv) > 6 else None
lat = ed.kagome_cylinder(Lx, c, tail=True); N = lat.N; assert N % 18 == 0, 'N must be a multiple of 18'; S = N//18
print(f'{lat.name}: N = {N}, plateau sector S_z = {S}, D = {D}', flush=True)
for Delta, J2 in ([(deltas[0], j) for j in j2s] if j2s else [(d, 0.0) for d in deltas]):
    t0 = time.perf_counter(); model = ed.Model(ed.kagome_cylinder(Lx, c, tail=True, J2=J2), Delta=Delta)
    rows = dict(ed.magnetisation(model, D, sz2=(2*S-2, 2*S, 2*S+2)))
    low = {tz: min(lev.values()) for tz, lev in rows.items()}; width = low[2*S+2] + low[2*S-2] - 2*low[2*S]
    gapk = rows[2*S].get(1, float('nan')) - rows[2*S][0]
    rec = dict(Lx=Lx, c=c, N=N, D=D, Delta=Delta, J2=J2, width=width, gap_K=gapk, levels={str(tz//2): {str(K): e for K, e in lev.items()} for tz, lev in rows.items()},
               seconds=round(time.perf_counter()-t0, 1))
    print(f'  Delta = {Delta:.2f}, J2 = {J2:+.3f}: width {width:.5f} | E(S, K=1) - E(S, K=0) = {gapk:+.5f} | lowest K per sector '
          f'{[min(lev, key=lev.get) for tz, lev in sorted(rows.items())]} | {rec["seconds"]} s', flush=True)
    if out:
        out.write(json.dumps(rec)+'\n'); out.flush()
