#!/usr/bin/env python3
"""Term-by-term comparison of edc_uexc_gpu with the numpy reference uexc.py on the ladder (debugging; GPU node).

    debug_uexc_gpu.py ENGINE_DIR [p/pi=0.4]

Same background, same B (numpy coordinates X -> blocks -> GPU flat layout): left B-environments, right B-environments
(overlap and Hamiltonian), and the full effective Hamiltonian, each as the largest difference relative to the largest
entry."""
import sys, os
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps, uexc
from test_umps import ladder

pp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4; p = pp*np.pi
Lx = 24; m = ed.Model(ladder(Lx, 1.0, 0.3)); E, eng, info = ed.ground_state(m, 8, nup=Lx, K=0, seed=0)
dims = [umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2)), umps.symmetric_dims(umps.dims_from_finite(eng, Lx//2+1))]
cell = umps.Cell(ed, m, [2, 3]); u = umps.Uniform.random(cell, dims, seed=1); u.vumps(tol=1e-11, maxit=400); u.environments(tol=1e-13)
geo = ug.Geometry(m, 2, r0=2); g = ug.UniformGPU(geo, u.dims).from_host(u); g.environments(tol=1e-13)
sig = (1, 1); exn = uexc.Excitation(u, sig); exg = xg.ExcitationGPU(g, sig); L = 2
print(f'background {u.e/4:.12f} per spin; numpy E_ref {exn.E_ref}; GPU E_ref {exg.E_ref}')
rng = np.random.default_rng(5); x = rng.standard_normal(exn.n) + (1j*rng.standard_normal(exn.n) if abs(np.sin(p)) > 1e-12 else 0)
Bn = exn.tensors(x); Bg = [ug.flat(geo, l, exg.PX[l], exg.bN[l], {k: v.real for k, v in Bn[l].items()}) + (1j*ug.flat(geo, l, exg.PX[l], exg.bN[l], {k: v.imag for k, v in Bn[l].items()}) if np.iscomplexobj(x) else 0) for l in range(L)]
xg_ = cp.concatenate(Bg); print('projection leaves B unchanged:', float(cp.abs(exg.project(xg_) - xg_).max()))
UB = [xg.m2u(exg.TX[l], Bg[l]) for l in range(L)]


def rel(a, b):
    keys = set(a) | set(b); num = max(float(np.abs(np.asarray(a.get(k, 0)) - np.asarray(b.get(k, 0))).max()) for k in keys); den = max(float(np.abs(np.asarray(v)).max()) for v in a.values()) if a else 1.0
    return num/max(den, 1e-300), den


def bond_blocks(arr, b, off, rows, cols):
    """GPU bond array -> {relative label: block}."""
    A = cp.asnumpy(arr); bN = exg.bN[b]; h = geo.half[b]; out = {}
    for j in range(bN.n):
        r, c = int(rows[j]), int(cols[j])
        if r and c:
            out[(int(bN.m[j])-h, int(bN.k[j]))] = A[int(off[j]):int(off[j])+r*c].reshape(r, c)
    return out


exg.residuals = []
LBh_n, LBX_n = exn._left(Bn, p); LB_g, LX_g = exg._left_envs(Bg, UB, p, 1e-13)
for l in range(L):
    a = {k: v for k, v in LBh_n[l].items()}; bgl = bond_blocks(LB_g[l], l, exg.oLB[l], exg.DN[l], exg.DS[l]); print(f'left B-environment, bond {l}: Hamiltonian part {rel(a, bgl)[0]:.1e} (largest entry {rel(a, bgl)[1]:.2e})')
R1_n, RBh_n, RBY_n = exn._right(Bn, p); R1_g, RBh_g, RBY_g = exg._right_envs(Bg, UB, p, 1e-13)
for b in range(L):
    a = R1_n[b]; bg1 = bond_blocks(R1_g[b], b, exg.oR1[b], exg.DS[b], exg.DN[b]); a2 = RBh_n[b]; bg2 = bond_blocks(RBh_g[b], b, exg.oR1[b], exg.DS[b], exg.DN[b])
    print(f'right B-environments, bond {b}: overlap {rel(a, bg1)[0]:.1e} (largest {rel(a, bg1)[1]:.2e}), Hamiltonian {rel(a2, bg2)[0]:.1e} (largest {rel(a2, bg2)[1]:.2e})')
yn = exn.apply(x, p); yg = exg.apply(xg_, p, 1e-13); yg_l = exg.split(yg)
Tg = [ {k: v for k, v in ug.blocks(geo, l, exg.PX[l], exg.bN[l], cp.real(yg_l[l])).items()} for l in range(L)]
if np.iscomplexobj(x):
    Ti = [ug.blocks(geo, l, exg.PX[l], exg.bN[l], cp.ascontiguousarray(cp.imag(yg_l[l]))) for l in range(L)]
    Tg = [{k: v + 1j*Ti[l][k] for k, v in Tg[l].items()} for l in range(L)]
xg_coords = exn.project(Tg); d = float(np.abs(yn - xg_coords).max())/float(np.abs(yn).max())
print(f'full effective Hamiltonian at p = {pp} pi: largest difference relative to the largest entry {d:.1e}')

# ---- group by group: numpy partial sums (the same apply3 calls as uexc.apply) against the GPU with only that group
from uexc import apply3
from umps import axpy
psi = u; cellc = u.cell; LBh, LBX = exn._left(Bn, p); RB1, RBh, RBY = exn._right(Bn, p); mod = u.mod
groups = {'here': [], 'left': [], 'right': []}
for l in range(L):
    r = (l+1) % L; A = psi.AL[l]; As = exn.ARs[l]; outs = {k: {} for k in groups}
    acc = lambda key, d, cf=1.0: axpy(cf, d, outs[key])
    acc('here', apply3(psi.Lh[l], (0, 0), None, Bn[l], None, (0, 0), mod)); acc('here', apply3(None, (0, 0), None, Bn[l], exn.Rhs[r], (0, 0), mod)); acc('here', apply3(None, (0, 0), cellc.h[l], Bn[l], None, (0, 0), mod))
    for t, E in zip(cellc.terms[(l-1) % L], psi.LX[l]):
        acc('here', apply3(E, t['s'], t['Y'], Bn[l], None, (0, 0), mod), t['cf'])
    for t, F in zip(cellc.terms[l], exn.RYs[r]):
        acc('here', apply3(None, (0, 0), t['X'], Bn[l], F, t['s'], mod), t['cf'])
    acc('left', apply3(LBh[l], (0, 0), None, As, None, (0, 0), mod))
    for t, E in zip(cellc.terms[(l-1) % L], LBX[l]):
        acc('left', apply3(E, t['s'], t['Y'], As, None, (0, 0), mod), t['cf'])
    acc('right', apply3(psi.Lh[l], (0, 0), None, A, RB1[r], (0, 0), mod)); acc('right', apply3(None, (0, 0), cellc.h[l], A, RB1[r], (0, 0), mod))
    for t, E in zip(cellc.terms[(l-1) % L], psi.LX[l]):
        acc('right', apply3(E, t['s'], t['Y'], A, RB1[r], (0, 0), mod), t['cf'])
    acc('right', apply3(None, (0, 0), None, A, RBh[r], (0, 0), mod))
    for t, F in zip(cellc.terms[l], RBY[r]):
        acc('right', apply3(None, (0, 0), t['X'], A, F, t['s'], mod), t['cf'])
    for k in groups:
        groups[k].append(outs[k])
for k in groups:
    yn_k = exn.project(groups[k]) - (np.array([exn.E_ref[0]]*exn.n)*x if k == 'here' else 0)
    yg_k = exg.split(exg.apply(xg_, p, 1e-13, parts=(k,)))
    T = [ug.blocks(geo, l, exg.PX[l], exg.bN[l], cp.ascontiguousarray(cp.real(yg_k[l]))) for l in range(L)]
    if np.iscomplexobj(x):
        Ti = [ug.blocks(geo, l, exg.PX[l], exg.bN[l], cp.ascontiguousarray(cp.imag(yg_k[l]))) for l in range(L)]; T = [{kk: v + 1j*Ti[l][kk] for kk, v in T[l].items()} for l in range(L)]
    print(f'   group "{k}": largest difference relative to the largest entry {float(np.abs(yn_k - exn.project(T)).max())/float(np.abs(yn_k).max()):.1e}')

# ---- unprojected: LB @ ARs on the GPU by hand against numpy apply3(LBh, As), layer by layer
LB_g, LX_g = exg._left_envs(Bg, UB, p, 1e-13)
for l in range(L):
    out = cp.zeros(exg.TX[l].n, dtype=LB_g[l].dtype)
    for v in exg.VL[l]:
        if v['Dn'] and v['Ds']:
            out[v['X'][0]:v['X'][1]] += (LB_g[l][v['LB']:v['LB']+v['Dn']*v['Ds']].reshape(v['Dn'], v['Ds']) @ exg.ARs[l][v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C'])).ravel()
    Tgl = ug.blocks(geo, l, exg.PX[l], exg.bN[l], cp.ascontiguousarray(cp.real(out)))
    Tn = apply3(LBh[l], (0, 0), None, exn.ARs[l], None, (0, 0), mod)
    keys = set(Tn) | set(Tgl); print(f'   layer {l}: LB A_R unprojected, keys numpy {len(Tn)}, GPU {len(Tgl)}, common {len(set(Tn) & set(Tgl))}; largest difference ' +
          f'{max(float(np.abs(np.real(np.asarray(Tn.get(k, 0))) - np.asarray(Tgl.get(k, 0))).max()) for k in keys):.1e}, largest entry {max(float(np.abs(v).max()) for v in Tn.values()):.2e}')
    for k in sorted(keys)[:40]:
        a = Tn.get(k); b = Tgl.get(k)
        if a is None or b is None or a.shape != b.shape or float(np.abs(np.real(a)-b).max()) > 1e-10:
            print('      block', k, None if a is None else a.shape, None if b is None else b.shape, '' if (a is None or b is None or a.shape != b.shape) else f'{float(np.abs(np.real(a)-b).max()):.1e}')

# ---- unprojected: LX . Y(A_R) on the GPU by hand against numpy sum_t cf apply3(LBX_t, Y_t, As)
for l in range(L):
    out = cp.zeros(exg.TX[l].n, dtype=LX_g[l].dtype)
    for v in exg.VL[l]:
        if v['Dn'] and v['Ws']:
            out[v['X'][0]:v['X'][1]] += (LX_g[l][v['LX']:v['LX']+v['Dn']*v['Ws']].reshape(v['Dn'], v['Ws']) @ exg.SLs[l][v['SLs'][0]:v['SLs'][1]].reshape(v['Ws'], v['C'])).ravel()
    Tgl = ug.blocks(geo, l, exg.PX[l], exg.bN[l], cp.ascontiguousarray(cp.real(out))); Tn = {}
    for t, E in zip(cellc.terms[(l-1) % L], LBX[l]):
        axpy(t['cf'], apply3(E, t['s'], t['Y'], exn.ARs[l], None, (0, 0), mod), Tn)
    keys = set(Tn) | set(Tgl); print(f'   layer {l}: LX Y(A_R) unprojected: largest difference {max(float(np.abs(np.real(np.asarray(Tn.get(k, 0))) - np.asarray(Tgl.get(k, 0))).max()) for k in keys):.1e}, largest entry {max(float(np.abs(v).max()) for v in Tn.values()):.2e}')
    # the open terms themselves: numpy LBX[l][t] (bra i + s_t, ket i) against the GPU stack (row i, columns: terms in stack order)
    print('      numpy open-term keys per term:', [sorted(E.keys())[:3] for E in LBX[l]][:2], ' shifts', [t['s'] for t in cellc.terms[(l-1) % L]])
