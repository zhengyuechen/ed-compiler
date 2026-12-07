#!/usr/bin/env python3
"""Mirror parity (lat.P) and half translation of states saved by the SU(2) layer DMRG (su2_far.py ladder save=), after
their exact conversion to (S_z, k) layer states (explore/kagome_gap/torus/su2_to_u1.py; imported read-only).

    su2_parity.py SU2_ROOT MY_CODE out.json [energy=1|0] [device=gpu|cpu] state.pkl ...

SU2_ROOT: the su2repo (edc.dmrg.layer of that tree, explore/kagome_gap/torus with su2_to_u1, su2_far, torus_layers);
MY_CODE: directory with torus_ident.py and the frozen cross_k.py.  Per state: the conversion check (energy before and after), <P>, <T>,
<PT> and the weights of the four classes (T, P) = (+-, +-); with energy=1 also their energies (four H insertions, slower).
device=gpu: every block product of the overlaps and H insertions on the GPU (pair_dev.PairDev replaces cross_k.Pair); default cpu.
"""
import sys, os, pickle, time, json
SU2, MYC, out = sys.argv[1], sys.argv[2], sys.argv[3]
kw = dict(a.split('=') for a in sys.argv[4:] if '=' in a); files = [a for a in sys.argv[4:] if '=' not in a]
TORD = os.path.join(SU2, 'explore', 'kagome_gap', 'torus')
for p in (TORD, os.path.join(SU2, 'explore', 'dmrg'), SU2):
    sys.path.insert(0, p)
import su2_to_u1 as conv                                   # read-only: convert(S, lat) -> host ed.DMRG engine
import edc.dmrg.layer as ed
import edc.dmrg.state as st
saved = sys.argv; sys.argv = [saved[0], SU2, MYC, TORD]
try:
    import torus_ident as ti                               # this line's tools, run against the same edc.dmrg.layer as the conversion
finally:
    sys.argv = saved
assert ti.ed is ed, 'two different edc_dmrg modules'
if kw.get('device', 'cpu') == 'gpu':
    sys.path.insert(0, MYC); import pair_dev
    ti.ck.Pair = pair_dev.make(ti.ck.Pair)
with_energy = kw.get('energy', '1') == '1'; res = []
for path in files:
    t0 = time.perf_counter(); S = pickle.load(open(path, 'rb')); c, L, t = S['c'], S['L'], S['t']
    lat = ti.kagome_torus(c, L, t, ed=ed); eng, model = conv.convert(S, lat); Eu = st.energy(eng, 0)[0]
    State = ti.ck.State(ed, model, eng); cd = ti.coords(lat, c, L, t)
    tmaps = ti.half_shift_maps(model, cd, c, L, t, model.mod); pmaps = ti.reflection_maps(model)
    sc = ti.symmetry_classes(State, model, tmaps, pmaps, with_energy=with_energy)
    rec = dict(device=kw.get('device', 'cpu'), file=os.path.basename(path), S2=S['S2'], K=S['K'], D=S['D'], E_su2=S['E'], E_converted=Eu, label=State.label, seconds=time.perf_counter() - t0, **sc)
    res.append(rec)
    print(f"{rec['file']}: S = {S['S2']/2:g}, K = {S['K']}, D = {S['D']} multiplets; E (j,k) {S['E']:.10f}, converted {Eu:.10f} ({Eu - S['E']:+.1e}); "
          f"<P> {sc['expect']['P'][0]:+.8f} <T> {sc['expect']['T'][0]:+.6f} <PT> {sc['expect']['PT'][0]:+.6f}; "
          + '; '.join(f"{k}: w {v['weight']:.8f}" + (f" E {v['E']:.8f}" if 'E' in v else '') for k, v in sc['classes'].items())
          + f"; {rec['seconds']:.0f} s", flush=True)
    json.dump(res, open(out, 'w'), indent=1)
