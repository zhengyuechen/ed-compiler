#!/usr/bin/env python3
"""When can a several-levels Lanczos run stop?  (LOG section 76, number of products)
One plain two-vector Lanczos run per block (the recurrence of edc_hubbard_sym.lanczos, no reorthogonalisation).  Every
`every` steps the low end of the tridiagonal matrix is diagonalised and two stopping rules are evaluated on the same run:
  hold  : the rule of bench/levels_run.py (2026-11-22): a Ritz value that has not moved by tol since the last check is a
          level; stop when the lowest nev such values are unchanged over 5 further checks (200 steps).
  bound : every Ritz value i comes with its residual r_i = beta_m |s_mi| for free (last component of its eigenvector of
          the tridiagonal matrix).  A value is a level when its error estimate min(r_i, r_i^2 / gap_i) is below tol
          (gap_i: distance to the nearest Ritz value that is not a copy of it); stop at the first check at which the lowest
          nev distinct levels pass and no Ritz value below the highest of them fails.
Both are compared with the lowest levels from ARPACK (restarted, fully reorthogonalised), which is independent of the run.
Usage: levels_stop_rule.py <kind> <a1x,a1y,a2x,a2y> <nup> <nev> [J2] [delta] [max blocks]"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigvalsh_tridiagonal
import edc, edc_lattices as L, edc_hubbard_sym as hs, edc_sub

kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; nup = int(sys.argv[3]); nev = int(sys.argv[4])
J2 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0; delta = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
maxb = int(sys.argv[7]) if len(sys.argv) > 7 else 99
cl = L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3])); N = cl.N
model = cl.heisenberg(1.0, J2) if J2 else cl.heisenberg(1.0)
tol, every, long_steps = 1e-10, 40, 1200


def distinct(vals, k, eps):
    out = []
    for x in vals:
        if out and abs(x-out[-1]) < eps:
            continue
        out.append(float(x))
        if len(out) == k:
            break
    return out


def run(e):
    xp = e.xp; axpy, dot = hs._vec_ops(xp, e.real, False); dt = np.float64 if e.real else np.complex128
    v = hs._random_vector(xp, e.dim, e.real, 42, False); v *= 1.0/math.sqrt(dot(v, v).real); u = xp.zeros(e.dim, dt)
    A, B, hist, prev = [], [], [], None; stop_hold = stop_bound = None; lev_hold = lev_bound = None
    top = min(long_steps, e.dim)
    for it in range(1, top+1):
        if stop_hold is not None and stop_bound is not None:
            break
        e.matvec(v, u, accumulate=True)
        al = float(np.real(dot(v, u))); axpy(-al, v, u); be = math.sqrt(float(np.real(dot(u, u)))); A.append(al); B.append(be)
        if it % every == 0 and it > 1:
            kmax = min(it-1, 10*nev+60)
            w, S = eigh_tridiagonal(np.array(A), np.array(B[:-1]), select='i', select_range=(0, kmax)); scale = max(1.0, abs(w[0]))
            if stop_hold is None and prev is not None:                       # the hold rule
                fixed = np.array([np.abs(prev-x).min() < tol*scale for x in w]); lev = []
                for x, ok in zip(w, fixed):
                    if not ok or (lev and abs(x-lev[-1]) < 1e-8*scale):
                        continue
                    if len(lev) == nev:
                        break
                    lev.append(float(x))
                hist.append(lev)
                if len(lev) == nev and len(hist) > 5 and all(len(h) == nev and max(abs(p-q) for p, q in zip(h, lev)) < 10*tol*scale for h in hist[-6:-1]):
                    stop_hold, lev_hold = it, lev
            prev = w
            if stop_bound is None:                                           # the bound rule
                r = be*np.abs(S[-1, :]); good = []
                for i, x in enumerate(w):
                    others = [abs(x-y) for j, y in enumerate(w) if j != i and abs(x-y) > 1e-8*scale]
                    gap = min(others) if others else 1.0
                    est = min(r[i], r[i]**2/gap)
                    good.append(est < tol*scale)
                lev = []; clean = True
                for x, ok in zip(w, good):
                    if len(lev) == nev and not (abs(x-lev[-1]) < 1e-8*scale):
                        break
                    if not ok:
                        clean = False; break                                 # an unconverged Ritz value below the nev-th level
                    if lev and abs(x-lev[-1]) < 1e-8*scale:
                        continue
                    lev.append(float(x))
                if clean and len(lev) == nev:
                    stop_bound, lev_bound = it, lev
        if it == top or be < 1e-12:
            break
        u *= 1.0/be; v *= -be; v, u = u, v
    # reference: implicitly restarted Lanczos with full reorthogonalisation (ARPACK), independent of the run above
    import scipy.sparse.linalg as sla
    x = np.zeros(e.dim, dt); y = np.zeros(e.dim, dt)
    def mv(z):
        x[:] = z.reshape(-1); e.matvec(x, y); return y.copy()
    vals = sla.eigsh(sla.LinearOperator((e.dim, e.dim), matvec=mv, dtype=dt), k=nev+6, which='SA', tol=1e-11, ncv=max(4*nev+24, 40), return_eigenvectors=False)
    ref = distinct(sorted(vals), nev, 1e-8*max(1.0, abs(min(vals))))
    return stop_hold, lev_hold, stop_bound, lev_bound, ref, len(A)


blocks = hs.sectors(cl, nup, N-nup); rows = []
for bi, (k, ir, fl, pops, mult) in enumerate(blocks[:maxb]):
    e = edc_sub.SubEngine(model if delta == 1.0 else model, nup, cl, k, ir, fl, device='cpu', point_ops=pops)
    if e.dim < 3000:
        continue
    sh, lh, sb, lb, ref, steps = run(e)
    dh = max(abs(p-q) for p, q in zip(lh, ref)) if lh and len(ref) == nev else float('nan')
    db = max(abs(p-q) for p, q in zip(lb, ref)) if lb and len(ref) == nev else float('nan')
    rows.append(dict(block=bi, dim=int(e.dim), hold=sh, bound=sb, err_hold=dh, err_bound=db, ref=ref))
    print(f'block {bi:2d} dim {e.dim:8d}: hold rule stops at {sh}, bound rule at {sb} | largest error vs ARPACK: hold {dh:.1e}, bound {db:.1e} | levels {["%.6f" % x for x in ref]}', flush=True)
ok = [r for r in rows if r['hold'] and r['bound']]
print(json.dumps(dict(N=N, nup=nup, nev=nev, blocks=len(rows), both=len(ok), steps_hold=sum(r['hold'] for r in ok), steps_bound=sum(r['bound'] for r in ok),
                      worst_hold=max((r['err_hold'] for r in ok), default=None), worst_bound=max((r['err_bound'] for r in ok), default=None))))
