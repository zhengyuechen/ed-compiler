#!/usr/bin/env python3
"""How many full Lanczos steps a start of given accuracy saves (proxy for a DMRG or other variational start): Ritz
vectors of a random-start Lanczos run, taken when its energy error first falls below 1e-2, 1e-3, ..., 1e-8, are used as
fresh starts of plain two-vector Lanczos; steps to energy errors 1e-8 / 1e-10 and residuals 1e-6 / 1e-8, against the
random start's own counts.  Their errors sit in the low-lying states, as for a variational state.  Sector: Gamma with
C2 parity (the lower ground state), as in vbstart.py.

    python explore/su2ed/proxy_start.py A1x A1y A2x A2y [maxsteps]"""
import sys, os, time, json
import numpy as np
import scipy.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symprod as SP
from vbstart import lanczos_trace, first_below, LOG

a = sys.argv[1:]
A1, A2 = (int(a[0]), int(a[1])), (int(a[2]), int(a[3]))
steps = int(a[4]) if len(a) > 4 else 600
E0 = S.KagomeSU2(A1, A2, Stot=0); N = E0.N; St = 0.5 if N % 2 else 0
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
best = None
for irr in ('X0', 'X1'):
    M = SP.SU2Sym(A1, A2, P.zero, St, irr, backend='cpu', part=P, AB=AB, log=lambda *x: None, ops=['E', 'R3'])
    if M.n:
        e, g, res, it = M.ground_state(steps=1500, tol=1e-14, seed=3)
        if best is None or e < best[1]:
            best = (M, e, irr)
M, Ex, irr = best
# reference run from a random start, keeping the Krylov vectors
v = np.random.default_rng(11).standard_normal(M.n); v /= np.linalg.norm(v)
V, al, be, vp, b = [], [], [], None, 0.0
th, rs, Us = [], [], []
for it in range(steps):
    V.append(v); w = M.matvec(v)
    aa = float(v @ w); w = w - aa * v
    if vp is not None:
        w = w - b * vp
    al.append(aa); b = float(np.linalg.norm(w)); be.append(b)
    ev, U = sla.eigh_tridiagonal(np.array(al), np.array(be[:-1]), select='i', select_range=(0, 0))
    th.append(float(ev[0])); rs.append(float(b * abs(U[-1, 0]))); Us.append(U[:, 0].copy())
    if rs[-1] < 1e-11:
        break
    vp, v = v, w / b
err = np.array(th) - Ex; rs = np.array(rs)
ref = dict(steps_to_energy={f'{t:.0e}': first_below(err, t) for t in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)},
           steps_to_residual={f'{t:.0e}': first_below(rs, t) for t in (1e-2, 1e-4, 1e-6, 1e-8)})
LOG(f'kagome {N} S={St} parity {irr}: dim {M.n:,}, E0 {Ex:.14f}; random start {ref}')
out = dict(N=N, S=St, irrep=irr, compact_dim=int(M.n), E0=Ex, random=ref, restarts={})
for t in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
    k = first_below(err, t)
    if k is None:
        continue
    x = sum(float(Us[k - 1][j]) * V[j] for j in range(k)); x /= np.linalg.norm(x)
    th2, rs2 = lanczos_trace(M, x, steps)
    e2 = th2 - Ex
    r = dict(taken_at_step=k, start_energy_error=float(err[k - 1]), start_residual=float(rs[k - 1]),
             steps_to_energy={f'{u:.0e}': first_below(e2, u) for u in (1e-8, 1e-10)},
             steps_to_residual={f'{u:.0e}': first_below(rs2, u) for u in (1e-6, 1e-8)})
    out['restarts'][f'{t:.0e}'] = r
    LOG(f'  start with energy error {err[k - 1]:.1e} (residual {rs[k - 1]:.1e}, random step {k}): {r["steps_to_energy"]}, {r["steps_to_residual"]}')
print(json.dumps(out), flush=True)
