#!/usr/bin/env python3
"""Table of stage-4 runs (stage4.py output files): one line per state.

    s4_table.py out1.json [out2.json ...]

Columns: lattice length, D, S_z, K, name, energy, change from the saved source (cont), closing sweeps, solves above
tolerance in the last sweep and the largest residual ratio, energy change of the last sweep, overlap with the source,
seconds, largest pool size, left / right half of S_z, largest left-right difference of S_z per layer and of the ring-row
energies (the end exchange is an exact symmetry: an isolated level has both zero)."""
import sys, json
import numpy as np

print(f'{"N":>4} {"D":>5} {"Sz":>2} {"K":>1} {"end":>5} {"state":42s} {"E":>15} {"E-E_src":>9} {"cl":>2} {"above":>5} {"ratio":>5} {"last dE":>8} {"ovl":>8} '
      f'{"s":>5} {"pool":>5} {"L/R Sz":>11} {"asym Sz":>7} {"asym ring":>9}')
for f in sys.argv[1:]:
    d = json.load(open(f))
    for r in d['runs']:
        z = np.array(r['layer_sz']); n = len(z); rings = np.array([q['E'] for q in r['rows'] if q['kind'] == 'ring'])
        tab = r['solves'][-1]; dE = r['sweeps'][-1]['E'] - r['sweeps'][-2]['E']; src = r.get('E_source')
        print(f'{d["N"]:4d} {d["D"]:5d} {r["Sz"]:2d} {r["K"]:1d} {d.get("end", 0):+5.2f} {r["name"][:42]:42s} {r["E"]:15.10f} '
              + (f'{r["E"]-src:+9.2e}' if src is not None else f'{"":9s}') + f' {r["closing_sweeps"]:2d} {tab["above_tolerance"]:2d}/{tab["solves"]:2d} {tab["largest_ratio"]:5.1f} {dE:+8.1e} '
              + (f'{r["overlap_with_source"]:+8.5f}' if r.get('overlap_with_source') is not None else f'{"":8s}')
              + f' {r["seconds"]:5.0f} {max(s["pool_gib"] for s in r["sweeps"]):5.1f} {z[:n//2].sum():5.3f}/{z[n//2+1:].sum():5.3f} {np.abs(z - z[::-1]).max():7.4f} {np.abs(rings - rings[::-1]).max():9.2e}')
