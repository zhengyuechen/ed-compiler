#!/usr/bin/env python3
"""uexc.py on the two-leg ladder.

    test_uexc.py [ENGINE_DIR] [-full]

The excitation: one rung singlet (leg parity K = 1) turned into a rung triplet with S_z = +1 (K = 0): labels (+1, 1).
Unit cell of two rungs, so the momentum p of the ansatz is per two rungs: at p the ansatz holds BOTH rung momenta
k = p/2 and k = p/2 + pi (the folding of the Brillouin zone by the two-rung cell).

1. J_leg = 0: the excitation costs exactly J_perp at every momentum, twice per cell momentum (two rungs per cell).
2. J_leg = 0.3 J_perp: the two lowest levels at p against exact diagonalisation of a PERIODIC ladder of 10 rungs at the
   rung momenta p/2 and p/2 + pi (ladder_bench.py, the compiler's ED engine; at this coupling 8 and 10 rungs agree to
   4e-5, the correlation length is below one rung).  Five momenta.
3. (-full) J_leg = J_perp: background sectors of the finite engine at D = 8, 16, 32; the gap at k = pi against the
   series value 0.504(7) (Oitmaa, Singh, Zheng, arXiv:cond-mat/9602055) and the dispersion against periodic ladders of
   8 ... 16 rungs from the compiler's ED engine (bench/ladder_bench_J1.json; they still move with the length) and
   against the interpolation formula of Barnes and Riera (arXiv:cond-mat/9404060, Eq. (10), fitted to 12 rungs).
Timings are printed separately for the background and for one more momentum."""
import sys, os, time, json
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); V = next((a for a in sys.argv[1:] if not a.startswith('-')), os.path.join(here, '..', '..')); sys.path.insert(0, V); sys.path.insert(0, here)
import edc_dmrg as ed
import umps, uexc
from test_umps import ladder

SIGMA = (1, 1)
# ---- 1. decoupled rungs
model = ed.Model(ladder(4, 1.0, 0.0)); cell = umps.Cell(ed, model, [0, 1]); psi = umps.Uniform.random(cell, [{(0, 0): 1}, {(0, 1): 1}]); psi.vumps(tol=1e-12, maxit=20); ex = uexc.Excitation(psi, SIGMA)
for p in (0.0, 0.4, np.pi/2, 2.0, np.pi):
    w, _ = ex.lowest(p, k=2); assert np.abs(w-1.0).max() < 1e-12 and ex.info['hermiticity'] < 1e-12, (p, w)
print(f'decoupled rungs: the excitation costs J_perp = 1 at five momenta to 1e-12 ({ex.n} parameters)')

# ---- 2. J_leg = 0.3: periodic ladder of 10 rungs from the compiler's ED engine (ladder_bench.py, edc_k.KEngine; bench/ladder_bench_J03.json), leg parity odd
ED03 = {0.0: 1.33896241, 0.2: 1.29948266, 0.4: 1.18414675, 0.6: 1.01071201, 0.8: 0.83238554, 1.0: 0.75004699}        # k / pi -> E - E_0
Lx = 24; m2 = ed.Model(ladder(Lx, 1.0, 0.3)); psi = None; t0 = time.perf_counter()
for D in (8, 16):
    E, eng, info = ed.ground_state(m2, D, nup=Lx, K=0, seed=0); dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
    if psi is None:
        cell = umps.Cell(ed, m2, [0, 1]); psi = umps.Uniform.random(cell, dims, seed=1); psi.vumps(tol=1e-10, maxit=300)
    else:
        psi.grow(dims); psi.vumps(tol=1e-11, maxit=300)
tb = time.perf_counter()-t0; ex = uexc.Excitation(psi, SIGMA); worst = 0.0
print(f'J_leg = 0.3: background energy per spin {psi.e/4:.10f} (periodic ladder of 10 rungs: -0.39405749), bond dimensions {[sum(d.values()) for d in psi.dims]}, {tb:.1f} s; {ex.n} parameters')
for kn in (0.0, 0.2, 0.4, 0.6, 0.8):                                       # rung momenta k = kn pi and (kn + 1) pi  <->  cell momentum p = 2 kn pi
    t0 = time.perf_counter(); w, _ = ex.lowest(2*kn*np.pi, k=2); dt = time.perf_counter()-t0; ref = sorted([ED03[round(kn, 1)], ED03[round(1-kn, 1)]]); d = np.abs(w-ref).max(); worst = max(worst, d)
    print(f'  p = {2*kn:.1f} pi: {w[0]:.8f}, {w[1]:.8f}   exact (k = {1-kn:.1f} pi, {kn:.1f} pi) {ref[0]:.8f}, {ref[1]:.8f}   largest difference {d:.1e}   {dt:.2f} s')
assert worst < 5e-5, worst
print(f'J_leg = 0.3: both folded branches agree with exact diagonalisation at five cell momenta (largest difference {worst:.1e}; the exact values still move by 4e-5 from 8 to 10 rungs)')

# ---- 3. isotropic ladder
if '-full' in sys.argv:
    bench = os.path.join(here, 'bench', 'ladder_bench_J1.json'); edr = json.load(open(bench))['sizes'] if os.path.exists(bench) else {}
    Lx = 40; m2 = ed.Model(ladder(Lx, 1.0, 1.0)); psi = None; rows = []
    for D in (4, 8, 16, 32):
        t0 = time.perf_counter(); E, eng, info = ed.ground_state(m2, D, nup=Lx, K=0, seed=0); dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
        if psi is None:
            cell = umps.Cell(ed, m2, [0, 1]); best = None
            for seed in (1, 2, 3):
                cand = umps.Uniform.random(cell, dims, seed=seed); cand.vumps(tol=1e-8, maxit=200); best = cand if best is None or cand.e < best.e else best
            psi = best
        else:
            psi.grow(dims); psi.vumps(tol=1e-10, maxit=400)
        tb = time.perf_counter()-t0
        if D < 8:
            continue
        ex = uexc.Excitation(psi, SIGMA); out = {}
        for pn in (0.0, 1.0, 1/3, 2/3):                                    # p / pi
            t0 = time.perf_counter(); w, _ = ex.lowest(pn*np.pi, k=2); out[pn] = (w, time.perf_counter()-t0)
        rows.append((D, psi.e/4, out)); print(f'isotropic ladder, sectors of the finite state at D = {D} (bond dimensions {[sum(d.values()) for d in psi.dims]}, {ex.n} parameters): energy per spin {psi.e/4:.9f}, background {tb:.1f} s')
        for pn, (w, dt) in out.items():
            print(f'  p = {pn:.4f} pi  (k = {pn/2+1:.4f} pi, {pn/2:.4f} pi): {w[0]:.7f}, {w[1]:.7f}   {dt:.1f} s for this momentum')
    for N, rec in sorted(edr.items(), key=lambda kv: int(kv[0])):
        print(f'periodic ladder of {N} rungs (ED engine), leg parity odd: ' + ', '.join(f'k = {r["k_over_pi"]:.4f} pi: {r["gap"][0]:.6f}' for r in rec['levels'] if r['parity'] == -1))
    w0, wpi, c0 = 1.890, 0.507, 1.382                                   # Barnes and Riera, arXiv:cond-mat/9404060, Eq. (10): fit to the 2 x 12 ladder at J_perp = J_leg
    br = lambda k: float(np.sqrt(w0**2*np.cos(k/2)**2 + wpi**2*np.sin(k/2)**2 + c0**2*np.sin(k)**2)); last = rows[-1][2]
    print('Barnes-Riera interpolation formula at the same rung momenta:  ' + ';  '.join(f'k = {pn/2+1:.4f} pi, {pn/2:.4f} pi: {br((pn/2+1)*np.pi):.4f}, {br(pn/2*np.pi):.4f} (here {min(w):.4f}, {max(w):.4f})' for pn, (w, _) in last.items()))
    gap = last[0.0][0][0]; g16 = min(r['gap'][0] for r in edr['16']['levels'] if r['parity'] == -1) if '16' in edr else None
    assert abs(gap-0.504) < 0.007, gap                                  # dimer series, Oitmaa, Singh and Zheng, arXiv:cond-mat/9602055: 0.504(7)
    assert g16 is None or 0.0 < g16-gap < 0.006, (gap, g16)             # the periodic ladders approach the gap from above: 0.5574, 0.5281, 0.5148, 0.5085, 0.5055 for 8 ... 16 rungs
    for pn, (w, _) in last.items():                                     # the 16-rung levels at momenta that exist there: k = pi, 0, pi/2
        if g16 is not None and pn in (0.0, 1.0):
            ref = {round(r['k_over_pi'], 4): r['gap'][0] for r in edr['16']['levels'] if r['parity'] == -1}; ks = [1.0, 0.0] if pn == 0.0 else [0.5, 0.5]
            assert max(abs(sorted(w)[a]-sorted(ref[k] for k in ks)[a]) for a in range(2)) < 0.012, (pn, w)
    print(f'isotropic ladder: gap at k = pi {gap:.6f} (series expansion 0.504(7); periodic ladder of 16 rungs' + (f' {g16:.6f})' if g16 else ' not available)'))
print('uexc: ladder tests passed')
