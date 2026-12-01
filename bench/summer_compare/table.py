#!/usr/bin/env python3
"""Tables of the summer-method comparison from the JSON files of one job.   table.py <res dir>"""
import sys, json, glob, os
d = sys.argv[1]; ed = json.load(open(f'{d}/ed.json'))
Eref = ed['scipy']['E']; TOL = (1e-4, 1e-6, 1e-8)
print(f'# Summer methods against ed-compiler, 24-spin kagome YC6 cylinder (bonds_24.txt), 2 S_z = 0\n')
print(f'Reference: SciPy eigsh (tol = 0) E = {Eref:.12f}.\n')
print('## ED, one CPU thread\n')
print('| route | symmetry | dimension | build | one H v | ground state (H v count) | build + ground state | E - reference |\n|---|---|---|---|---|---|---|---|')
s = ed['scipy']
print(f"| SciPy CSR + eigsh | {s['symmetry']} | {s['dim']:,} | {s['build_seconds']:.2f} s (basis {s['basis_seconds']:.2f}; matrix {s['matrix_MiB']:.0f} MiB) | {s['Hv_seconds']*1e3:.1f} ms | "
      f"{s['solve_seconds']:.1f} s ({s['Hv_calls']}) | {s['total_seconds']:.1f} s | 0 |")
for k in ('edc_free', 'edc_stored'):
    r = ed[k]
    print(f"| ed-compiler, {'on the fly' if k == 'edc_free' else 'stored connections'} | {r['symmetry']} | {r['dim']:,} | {r['build_seconds']:.2f} s (compilation {r['compile_seconds']:.2f}"
          + (f"; table {r['stored_MiB']:.0f} MiB" if k == 'edc_stored' else '') + f") | {r['Hv_seconds']*1e3:.1f} ms | {r['solve_seconds']:.1f} s ({r['Hv_calls']}) | {r['total_seconds']:.1f} s | {r['E'] - Eref:+.1e} |")
if 'edc_momentum' in ed:
    r = ed['edc_momentum']; sc = r['sectors']; g = min(sc, key=lambda x: x['E'])
    print(f"| ed-compiler, momentum, all three K | S_z + translation (Z_3), complex | {' / '.join(format(x['dim'], ',') for x in sc)} | {r['build_seconds']:.2f} s | "
          f"{' / '.join(format(x['Hv_seconds']*1e3, '.1f') for x in sc)} ms | {r['solve_seconds']:.1f} s ({sum(x['Hv_calls'] for x in sc)}) | {r['total_seconds']:.1f} s | {r['E'] - Eref:+.1e} |")
    print(f"| ed-compiler, momentum, K = {g['K']} only | same | {g['dim']:,} | {g['build_seconds']:.2f} s | {g['Hv_seconds']*1e3:.1f} ms | {g['solve_seconds']:.1f} s ({g['Hv_calls']}) | "
          f"{g['build_seconds'] + g['solve_seconds']:.1f} s | {g['E'] - Eref:+.1e} |")
print('\n## DMRG, eight CPU threads: first sweep within the error (seconds from start, sweep number)\n')
print('| code | bond dimension | ' + ' | '.join(f'error {t:.0e}' for t in TOL) + ' | final error | sweeps run |\n|---|---|' + '---|'*len(TOL) + '---|---|')
for f in sorted(glob.glob(f'{d}/tenpy_*.json'), key=lambda f: int(f.split('_')[-1][:-5])) + sorted(glob.glob(f'{d}/ours_*_K0.json'), key=lambda f: int(f.split('_')[-2])):
    j = json.load(open(f)); sw = j['sweeps']; name = 'TeNPy two-site' if 'tenpy' in f else 'ours, K = 0'
    cells = []
    for t in TOL:
        r = next((r for r in sw if r['E'] - Eref < t), None)
        cells.append(f"{r['elapsed']:.1f} s ({r['sweep']})" if r else '–')
    print(f"| {name} | {j.get('chi_max', j.get('D'))} | " + ' | '.join(cells) + f" | {sw[-1]['E'] - Eref:.1e} | {len(sw)} |")
ks = {}
for f in glob.glob(f'{d}/ours_*_K*.json'):
    j = json.load(open(f)); ks.setdefault(j['D'], {})[j['K']] = (j['E'], j['sweeps'][-1]['elapsed'])
for D, v in sorted(ks.items()):
    if len(v) == 3:
        print(f"\nOurs, D = {D}: lowest energy per K " + ', '.join(f'K={k}: {e:.10f} ({t:.1f} s)' for k, (e, t) in sorted(v.items())) + f"; all three K {sum(t for e, t in v.values()):.1f} s")
