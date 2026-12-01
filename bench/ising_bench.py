#!/usr/bin/env python3
"""Benchmark file of the first-order calculation (ising_eff.py, xxz_lowk.py, ising_compare.py outputs).

    ising_bench.py <benchmarks.json> --eff eff_small.json,eff_30.json --half 12=1,0 18=1,0 24n=3,1 30n=1,0
                   [--lowk lowk_24n.json,...] [--compare compare.json]

Per torus: number of Ising ground states, lowest eigenvalue eps0 of T (first-order energy (E0 + N/6)/alpha) and its
momentum; for S_z = 0 the three lowest levels of every momentum sector above eps0; for a torus with a period two
lattice constants long (--half label=x,y: the translation by one lattice constant along it) the phase of every sector
under that translation, and the two halves: lowest energy of each sector of the half that holds the ground state and
of the other half.  Also the exact gaps at small alpha (--lowk) and the maxima of the first-order specific heat with
the FTLM values at the same T/alpha (--compare)."""
import sys, json, argparse

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('half', nargs='*'); ap.add_argument('--eff', required=True); ap.add_argument('--lowk', default=''); ap.add_argument('--compare', default='')
a = ap.parse_args()
half = {h.split('=')[0]: [int(x) for x in h.split('=')[1].split(',')] for h in a.half}
tori = []
for f in a.eff.split(','):
    for r in json.load(open(f)):
        e0 = r['eps0']
        z0 = sorted((b for b in r['blocks'] if b['Sz'] == 0), key=lambda b: (b['low'][0], b['k_over_pi']))
        t = dict(label=r['label'], cluster=r['cluster'], N=r['N'], configurations=r['configurations'], eps0=e0,
                 ground_momenta=[k for s, k in r['ground'] if s == 0], sectors=[], source=f.split('/')[-1])
        ai = r['order2'].index(half[r['label']]) if r['label'] in half else None
        for b in z0:
            t['sectors'].append(dict(k_over_pi=b['k_over_pi'], states=b['dim'], levels=[x-e0 for x in b['low'][:3]],
                                     phase=(b['signs'][ai] if ai is not None else None)))
        if ai is not None:
            g = next(s['phase'] for s in t['sectors'] if s['levels'][0] < 1e-9)
            same = [s for s in t['sectors'] if s['phase'] == g]; other = [s for s in t['sectors'] if s['phase'] != g]
            t['half_period_translation'] = half[r['label']]
            t['half_with_ground_state'] = dict(phase=g, sectors=len(same), lowest_energies=sorted(s['levels'][0] for s in same))
            t['other_half'] = dict(phase=-g, sectors=len(other), lowest_energies=sorted(s['levels'][0] for s in other),
                                   raised=min(s['levels'][0] for s in other if s['levels'][0] > 0.2),
                                   sectors_raised=sum(1 for s in other if s['levels'][0] > 0.2),
                                   exceptions=[dict(k_over_pi=s['k_over_pi'], levels=s['levels']) for s in other if s['levels'][0] <= 0.2])
            t['all_sectors_raised'] = sum(1 for s in t['sectors'] if s['levels'][0] > 0.2)
        else:
            t['largest_lowest_energy'] = max(s['levels'][0] for s in t['sectors'])
        tori.append(t)
out = dict(note='levels in units of alpha above the lowest first-order level; momenta k/pi in lattice-reduced coordinates; phase: eigenvalue of the translation by one lattice constant along the two-cell period',
           tori=tori)
if a.lowk:
    out['exact_small_alpha'] = []
    for f in a.lowk.split(','):
        d = json.load(open(f))
        for run in d['runs']:
            out['exact_small_alpha'].append(dict(cluster=d['cluster'], alpha=run['alpha'], eps0=run['eps0'],
                                                 sectors=sorted(([m['k_over_pi'], m['gaps_over_alpha'][0]] for m in run['momenta']), key=lambda t: t[1])))
if a.compare:
    c = json.load(open(a.compare))
    out['specific_heat'] = [dict(label=r['label'], alpha=r['alpha'], tau_peak=r['tau_peak'], C1_peak=r['C1_peak'], C_full_model=r['C_at_peak'],
                                 largest_difference=r['max_diff']) for r in c['curves']]
json.dump(out, open(a.out, 'w'), indent=1)
for t in tori:
    if 'other_half' in t:
        o = t['other_half']
        print(f"{t['label']:>4}: {len(t['sectors'])} momentum sectors; half with the ground state (phase {t['half_with_ground_state']['phase']:+d}): lowest energies "
              + ', '.join(f'{x:.4f}' for x in t['half_with_ground_state']['lowest_energies']) + f"; other half (phase {o['phase']:+d}): "
              + ', '.join(f'{x:.4f}' for x in o['lowest_energies']) + f"; sectors raised: {o['sectors_raised']} of {o['sectors']} (all sectors: {t['all_sectors_raised']} of {len(t['sectors'])})")
    else:
        print(f"{t['label']:>4}: {len(t['sectors'])} momentum sectors, lowest energies up to {t['largest_lowest_energy']:.4f}")
print('wrote', a.out)
