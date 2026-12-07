#!/usr/bin/env python3
"""the cluster only: native multiplet zipper vs U(1) zipper vs physical bit vectors.

Usage: check24.py [device=gpu|cpu] [ed=/path/ed24.json] [out=check24.json]
The two D values and the run schedule are fixed to the task's check24 brief
and the existing conversion check: D=12,200; sweeps=6, extra=4, default seed.
"""
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for p in (ROOT, ROOT/'explore/dmrg', ROOT/'explore/kagome_gap/torus', ROOT/'explore/kagome_gap', ROOT/'gapcert'):
    sys.path.insert(0, str(p))
import numpy as np
import edc.dmrg.su2_sym as native
import su2_far as sf
import os
if os.environ.get('REF_SU2_TO_U1'):                           # the current conversion (read-only reference; it also
    import importlib.util                                       # converts states whose bond labels the ghost projection cannot reach)
    _spec = importlib.util.spec_from_file_location('su2_to_u1', os.environ['REF_SU2_TO_U1'])
    conv = importlib.util.module_from_spec(_spec); sys.modules['su2_to_u1'] = conv; _spec.loader.exec_module(conv)
else:
    import su2_to_u1 as conv
from torus_layers import kagome_torus

saved_argv = sys.argv
try:
    sys.argv = [saved_argv[0], str(ROOT), str(ROOT/'explore/kagome_gap'), str(ROOT/'explore/kagome_gap/torus')]
    import torus_ident as ti
finally:
    sys.argv = saved_argv
assert ti.ed is sf.ed is conv.ed, 'reference and production must use the same engine'


def compare(name, actual, expected, tol):
    diff = abs(actual-expected)
    ok = bool(np.isfinite(diff) and diff <= tol)
    print(f'{"PASS" if ok else "FAIL"} {name}: native/actual={actual!r} reference={expected!r} difference={diff!r} tolerance={tol!r}', flush=True)
    if not ok:
        raise AssertionError(f'first differing quantity: {name}')


def independent_permutations(lat, c, L, t):
    """Construct geometry from cells, independently of production coords/maps.

    Return permutations in full_vector's BIT convention: layer 0 is the
    most significant layer chunk, but a layer's site 0 is its low bit.
    """
    n = 2*L; lookup = {}; bit_for_site = {}
    def folded(z):
        return 2*z if z < L else 2*(n-1-z)+1
    for y in range(L):
        for x in range(c):
            for sub, shift in ((0, Fraction(0)), (1, Fraction(1, 2)), (2, Fraction(1, 4))):
                z = 2*y+(sub == 2); r = folded(z)
                p = (Fraction(x)+Fraction(y, 2)+shift) % c
                a = lat.layers[r].index(p)
                g = int(lat.offset[r])+a
                bit_for_site[g] = lat.N-int(lat.offset[r+1])+a
                lookup[x, y, sub] = g
    T = np.empty(lat.N, dtype=np.int64); P = T.copy()
    for (x, y, sub), g in lookup.items():
        wraps, yp = divmod(y+L//2, L)
        T[bit_for_site[g]] = bit_for_site[lookup[(x-wraps*t) % c, yp, sub]]
    for r, row in enumerate(lat.layers):
        for a, p in enumerate(row):
            g = int(lat.offset[r])+a
            a2 = row.index((Fraction(1, 2)-p) % c)
            P[bit_for_site[g]] = bit_for_site[int(lat.offset[r])+a2]
    return T, P, bit_for_site


def sector_indices(N, nup):
    codes = np.arange(1 << N, dtype=np.uint32)
    # Vectorised population count, without Python per-configuration loops.
    z = codes.copy(); z -= (z >> 1) & np.uint32(0x55555555)
    z = (z & np.uint32(0x33333333))+((z >> 2) & np.uint32(0x33333333))
    z = (z+(z >> 4)) & np.uint32(0x0f0f0f0f)
    z = (z*np.uint32(0x01010101)) >> 24
    return codes[z == nup]


def permuted_rows(states, perm):
    dst = np.zeros_like(states)
    for a, b in enumerate(perm):
        dst |= ((states >> a) & 1) << int(b)
    rows = np.searchsorted(states, dst)
    assert np.array_equal(states[rows], dst)
    return rows


def permute(v, rows):
    out = np.empty_like(v); out[rows] = v; return out


def apply_H(v, states, bonds, bit_for_site):
    """Explicit spin-1/2 sparse Heisenberg action, vectorised over bit states.

    No layer Hamiltonian, reduced operators or reference H insertions enter.
    Only the fixed-Sz sector is stored, with zero amplitudes retained.
    """
    out = np.zeros_like(v); diagonal = np.zeros(len(states))
    for i, j, J in bonds:
        a, b = bit_for_site[i], bit_for_site[j]
        different = ((states >> a) ^ (states >> b)) & 1
        diagonal += J*np.where(different, -0.25, 0.25)
        cols = np.flatnonzero(different)
        rows = np.searchsorted(states, states[cols] ^ np.uint32((1 << a) | (1 << b)))
        out[rows] += (0.5*J)*v[cols]
    out += diagonal*v
    return out


def full_checks(state, lat, model, S2, K, D, E_saved):
    N = lat.N; bits = sector_indices(N, N//2+S2//2)
    full = ti.full_vector(state, model)
    v = full[bits].copy()
    compare('full vector Sz support', float(np.vdot(full, full).real-np.vdot(v, v).real), 0.0, 1e-10)
    del full
    T, P, positions = independent_permutations(lat, 2, 4, 0)
    tr, pr = permuted_rows(bits, T), permuted_rows(bits, P)
    Tv, Pv = permute(v, tr), permute(v, pr); PTv = permute(Tv, pr)
    norm = float(np.vdot(v, v).real)
    ex = {'norm': norm, 'T': np.vdot(v, Tv)/norm, 'P': np.vdot(v, Pv)/norm, 'PT': np.vdot(v, PTv)/norm}
    compare('T^2 v=v', float(np.max(np.abs(permute(Tv, tr)-v))), 0.0, 1e-12)
    compare('P^2 v=v', float(np.max(np.abs(permute(Pv, pr)-v))), 0.0, 1e-12)
    compare('PTv=TPv', float(np.max(np.abs(PTv-permute(Pv, tr)))), 0.0, 1e-12)
    Hv = apply_H(v, bits, lat.global_bonds(), positions)
    HTv = apply_H(Tv, bits, lat.global_bonds(), positions)
    THv = permute(Hv, tr)
    compare('[H,T]v', float(np.max(np.abs(HTv-THv))), 0.0, 1e-10)
    ex['H'] = np.vdot(v, Hv)/norm; ex['HT'] = np.vdot(v, HTv)/norm
    compare('<HT>=<TH>', ex['HT'], np.vdot(v, THv)/norm, 1e-9)
    if D == 200:
        compare('converged full-vector H=E_saved', ex['H'], E_saved, 1e-9)
    return ex


def nearest_ed(path, S2, K, rec):
    if not path:
        return
    with open(path) as f:
        ed = json.load(f)
    levels = ed.get('sectors', {}).get(f'Sz={S2//2}', [])
    ss = S2*(S2+2)/4
    for name in ('plus', 'minus'):
        E = rec.get('E_'+name)
        if E is None:
            print(f'ED T{name}: energy not resolvable', flush=True); continue
        qs = {Fraction(q) for q in rec['class_q2'][name]}; candidates = []
        for lv in levels:
            if not any(abs(x-ss) < 1e-3 for x in lv.get('S2', [])):
                continue
            for momentum in lv.get('momenta', []):
                q1, q2 = momentum['k']
                # ed_small writes floating momenta, so compare modulo one.
                if abs((float(q1)-K/2+0.5) % 1-0.5) < 1e-6 and any(abs((float(q2)-float(q)+0.5) % 1-0.5) < 1e-6 for q in qs):
                    candidates.append(lv['E']); break
        if candidates:
            near = min(candidates, key=lambda x: abs(x-E))
            print(f'ED S={S2/2:g} K={K} T{name}: projected={E!r} nearest={near!r} difference={E-near!r}', flush=True)
        else:
            print(f'SKIP ED S={S2/2:g} K={K} T{name}: no matching level in supplied archive', flush=True)


def main():
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); device = kw.get('device', 'gpu')
    if set(kw)-{'device', 'ed', 'out'}:
        raise SystemExit('usage: check24.py [device=gpu|cpu] [ed=ed24.json] [out=check24.json]')
    lat = kagome_torus(2, 4, 0, ed=sf.ed); records = []
    for S2, K in ((0, 0), (0, 1), (2, 0), (2, 1)):
        for D in (12, 200):
            print(f'CASE S2={S2} K={K} D={D}', flush=True)
            E, eng2, _, _ = sf.run(lat, D, S2, K, sweeps=6, extra=4, gpu=(device == 'gpu'), log=lambda s: print(s, flush=True))
            S = dict(c=2, L=4, t=0, S2=S2, K=K, D=D, E=E, T=eng2.T, Dims=eng2.D, labels=eng2.labels)
            rec = native.measure(S, device=device); records.append(rec)
            for name, check in rec['checks'].items():
                if check['pass'] is False:
                    raise AssertionError(f'first differing native check: {name}: {check}')
            eng, model = conv.convert(S, lat)
            state = ti.ck.State(sf.ed, model, eng)
            tm = ti.half_shift_maps(model, ti.coords(lat, 2, 4, 0), 2, 4, 0, model.mod)
            ref = ti.symmetry_classes(state, model, tm, ti.reflection_maps(model), with_energy=True)
            full = full_checks(state, lat, model, S2, K, D, E)
            compare('normalized identity', complex(*ref['expect']['1']), 1.0, 1e-10)
            compare('norm native vs normalized full vector', rec['norm'], full['norm'], 1e-10)
            for name in ('T', 'P', 'PT', 'H', 'HT'):
                actual = rec['expect'][name] if name in rec['expect'] else rec['H_zipper' if name == 'H' else 'HT']
                expected = complex(*(ref['expect'][name] if name in ('T', 'P', 'PT') else ref['H']['1' if name == 'H' else 'T']))
                tol = 1e-10 if name in ('T', 'P', 'PT') else 1e-9
                compare(name+' native vs U1', actual, expected, tol)
                compare(name+' native vs full vector', actual, full[name], tol)
            if device == 'gpu':
                host = native.measure(S, device='cpu', log=None)
                for name in ('T', 'P', 'PT'):
                    compare(name+' CPU vs GPU', host['expect'][name], rec['expect'][name], 1e-10)
                compare('H CPU vs GPU', host['H_zipper'], rec['H_zipper'], 1e-9)
                compare('HT CPU vs GPU', host['HT'], rec['HT'], 1e-9)
            print(f'CLASS_WEIGHTS {rec["class_weights"]!r} E_plus={rec.get("E_plus")!r} E_minus={rec.get("E_minus")!r}', flush=True)
            if D == 200:
                nearest_ed(kw.get('ed'), S2, K, rec)
            with open(kw.get('out', 'check24.json'), 'w') as f:
                json.dump(records, f, indent=2, allow_nan=False)
            del eng, eng2, state, S
    print('PASS check24 all eight states, U1, full vectors, and selected backends', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'FAIL check24 first differing quantity or execution error: {exc!r}', flush=True)
        raise
