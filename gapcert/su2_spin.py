#!/usr/bin/env python3
"""Total spin of the two half-translation classes of states saved by the SU(2) layer DMRG (su2_far.py ladder save=), after
their exact conversion to (S_z, k) layer states (explore/kagome_gap/torus/su2_to_u1.py, imported read-only).

    su2_spin.py SU2_ROOT MY_CODE out.json [device=gpu|cpu] state.pkl ...

Per state: provenance (file size, modification time, the metadata stored in the pickle), the conversion check (energy before and after),
<T> for T = T_{(L/2) a2}, <S^- S^+>, <S^- S^+ T> and S(S+1) of the state and of the classes T = +1, -1 (torus_ident.spin_halves).  No energies of
the classes (those are the projection, su2_to_u1.py project); the classes' S(S+1) is what the projection does not report.
"""
import sys, os, pickle, time, json
SU2, MYC, out = sys.argv[1], sys.argv[2], sys.argv[3]
kw = dict(a.split('=') for a in sys.argv[4:] if '=' in a); files = [a for a in sys.argv[4:] if '=' not in a]
TORD = os.path.join(SU2, 'explore', 'kagome_gap', 'torus')
for p in (TORD, os.path.join(SU2, 'explore', 'dmrg'), SU2):
    sys.path.insert(0, p)
import su2_to_u1 as conv
import edc.dmrg.layer as ed
import edc.dmrg.state as st
saved = sys.argv; sys.argv = [saved[0], SU2, MYC, TORD]
try:
    import torus_ident as ti
finally:
    sys.argv = saved
assert ti.ed is ed, 'two different edc_dmrg modules'
if kw.get('device', 'cpu') == 'gpu':
    sys.path.insert(0, MYC); import pair_dev
    ti.ck.Pair = pair_dev.make(ti.ck.Pair)
res = []
for path in files:
    t0 = time.perf_counter(); stt = os.stat(path); S = pickle.load(open(path, 'rb'))
    meta = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(type(v).__name__)) for k, v in S.items() if not isinstance(v, (list, dict)) or k in ('Ds',)}
    c, L, t = S['c'], S['L'], S['t']; lat = ti.kagome_torus(c, L, t, ed=ed); eng, model = conv.convert(S, lat); Eu = st.energy(eng, 0)[0]
    State = ti.ck.State(ed, model, eng); cd = ti.coords(lat, c, L, t); m = State.label[0] - lat.N//2
    tmaps = ti.half_shift_maps(model, cd, c, L, t, model.mod)
    sh = ti.spin_halves(State, model, tmaps, m)
    rec = dict(file=path, bytes=stt.st_size, mtime=time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(stt.st_mtime)), meta=meta, S2=S['S2'], K=S['K'], D=S['D'],
               E_su2=S['E'], E_converted=Eu, label=State.label, Sz=m, device=kw.get('device', 'cpu'), seconds=time.perf_counter() - t0, **sh)
    res.append(rec)
    print(f"{os.path.basename(path)} ({stt.st_size} bytes, {rec['mtime']}): S = {S['S2']/2:g}, K = {S['K']}, D = {S['D']}; E (j,k) {S['E']:.10f}, converted {Eu:.10f} "
          f"({Eu - S['E']:+.1e}); S_z {m}; <T> {sh['T'][0]:+.6f}{sh['T'][1]:+.1e}i; <S-S+> {sh['SmSp'][0]:+.3e}, <S-S+T> {sh['SmSpT'][0]:+.3e}{sh['SmSpT'][1]:+.1e}i; "
          f"S(S+1): state {sh['SS_total']:.12f}, T=+1 (w {sh['w_plus']:.6f}) {sh['SS_plus']:.12f}, T=-1 (w {sh['w_minus']:.6f}) {sh['SS_minus']:.12f}; "
          f"{rec['seconds']:.0f} s", flush=True)
    print('   pickle metadata:', json.dumps(meta)[:600], flush=True)
    json.dump(res, open(out, 'w'), indent=1)
