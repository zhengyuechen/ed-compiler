#!/usr/bin/env python3
"""Time to a fixed energy error, serial reference against real-space parallel runs (edc_dmrg_rsp), from the JSON
records of rsp_run.py.

    rsp_assess.py [ref=E] serial.json [more serial.json] -- prefix1 [prefix2 ...]

E_ref: the lowest final energy of all runs given (or ref=...).  Errors: E - E_ref.  Serial: every layer solve is the
energy of the current MPS.  Parallel: only the solves at the cut bonds count (the energy of a consistent MPS made of
the current blocks of the two ranks at that bond and the frozen environments of the others).  Times from the start of
the engine build (serial) / from the earliest rank's start (parallel)."""
import sys, json, glob
import numpy as np

TH = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)
args = sys.argv[1:]; ref = None
if args and args[0].startswith('ref='):
    ref = float(args.pop(0)[4:])
cut = args.index('--') if '--' in args else len(args); sers = args[:cut]; pars = args[cut+1:]


def first(ts, Es, th, Eref):
    for t, E in sorted(zip(ts, Es)):
        if E - Eref <= th:
            return t
    return None


runs = []
for f in sers:
    d = json.load(open(f)); s = d['solves']
    runs.append(dict(name=f, kind='serial', p=1, t=[x['t1'] for x in s], E=[x['E'] for x in s], final=d['rows'][-1]['E'], total=d['total'],
                     sweeps=[(r['sweep'], r['t'], r['E']) for r in d['rows']], pool=d.get('pool_peak_gib'), oom=len(d.get('oom', []))))
for pre in pars:
    ds = [json.load(open(f)) for f in sorted(glob.glob(pre + '.rank*.json'))]
    T0 = min(d['T0'] for d in ds); ts, Es = [], []; comm = []; cutsE = {}
    for d in ds:
        for st in d['steps']:
            if st['role'] == 'R':
                ts.append(st['t_end'] + d['T0'] - T0); Es.append(st['E']); cutsE.setdefault(st['sweep'], []).append(st['E'])
        tr = sum(st.get('send', 0) + st.get('recv', 0) for st in d['steps']); wt = sum(st.get('wait', 0) + st.get('idle', 0) for st in d['steps'])
        comp = sum(st.get('merge', 0) + st.get('solve', 0) + st.get('split', 0) for st in d['steps'])
        comm.append(dict(rank=d['rank'], total=d['total'], transfer=tr, waiting=wt, cut_compute=comp, setup=d['t_setup'],
                         bytes=sum(st.get('bytes_sent', 0) for st in d['steps']), pool=d.get('pool_peak_gib'), oom=len(d.get('oom', []))))
    total = max(d['T0'] + d['total'] for d in ds) - T0; last = max(cutsE)
    runs.append(dict(name=pre, kind='rsp', p=len(ds), bounds=ds[0]['bounds'], t=ts, E=Es, final=min(cutsE[last]), total=total, comm=comm,
                     sweeps=[(sw, None, min(v)) for sw, v in sorted(cutsE.items())], links=ds[0].get('links')))
Eref = ref if ref is not None else min(r['final'] for r in runs)
print(f'E_ref = {Eref:.10f}')
print('| run | cards | final E | E - E_ref | total s | ' + ' | '.join(f't({th:.0e})' for th in TH) + ' |')
print('|' + '---|'*(5+len(TH)))
for r in runs:
    tt = [first(r['t'], r['E'], th, Eref) for th in TH]
    print(f"| {r['name'].split('/')[-1]} | {r['p']} | {r['final']:.10f} | {r['final']-Eref:.2e} | {r['total']:.1f} | " + ' | '.join('–' if x is None else f'{x:.1f}' for x in tt) + ' |')
ser = [r for r in runs if r['kind'] == 'serial']
if ser:
    s0 = ser[0]
    for r in runs[1:]:
        sp = []
        for th in TH:
            a, b = first(s0['t'], s0['E'], th, Eref), first(r['t'], r['E'], th, Eref)
            sp.append('–' if a is None or b is None else f'{a/b:.2f}')
        print(f"speed-up of {r['name'].split('/')[-1]} against {s0['name'].split('/')[-1]}: " + ', '.join(f'{th:.0e}: {x}' for th, x in zip(TH, sp)))
for r in runs:
    if r['kind'] == 'rsp':
        print(f"{r['name'].split('/')[-1]}: bounds {r['bounds']}, links {r['links']}")
        for c in r['comm']:
            print(f"  rank {c['rank']}: total {c['total']:.1f} s, setup {c['setup']:.1f} s, transfer {c['transfer']:.2f} s ({100*c['transfer']/c['total']:.2f} %), "
                  f"waiting at cuts {c['waiting']:.1f} s ({100*c['waiting']/c['total']:.1f} %), cut merge/solve/split {c['cut_compute']:.1f} s, "
                  f"sent {c['bytes']/1e9:.2f} GB, pool peak {c['pool']:.1f} GiB, Krylov fallbacks {c['oom']}")
    print(f"{r['name'].split('/')[-1]} sweeps: " + '; '.join(f'{sw}: {E:.8f}' + (f' @ {t:.0f} s' if t else '') for sw, t, E in r['sweeps']))
