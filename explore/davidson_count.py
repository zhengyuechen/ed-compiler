#!/usr/bin/env python3
"""Number of products to the ground-state energy (error < 1e-10): plain Lanczos against Davidson with the diagonal as
preconditioner (restart at 24 vectors), same random start.  Kagome 27, sector N_up = 18, momentum 0, for several
anisotropies (the diagonal grows with Delta).  LOG section 76.  Usage: davidson_count.py"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, edc_cli, edc_sub
from scipy.linalg import eigh, eigh_tridiagonal
def engine(delta, sec):
    spec = edc_cli.parse(f"lattice kagome a1=3,0 a2=0,3\ncouplings J1=1 Delta={delta}\nsector {sec}\nsolve device=cpu\n")
    kind, cl = edc_cli.cluster(spec); m = edc_cli.spin_model(spec, kind, cl); s = spec['sector']
    return edc_sub.SubEngine(m, cl.N//2+int(s['Sz']), cl, (0.0, 0.0), 'X0', 0, device='cpu', stored=True)
for sec in ('Sz=5 k=0,0 irrep=X0', 'Sz=1 k=0,0 irrep=X0'):
    for delta in (0.5, 1.0, 1.5, 3.0):
        e = engine(delta, sec); n = int(e.dim); dt = np.float64 if e.real else np.complex128
        Eref = float(np.atleast_1d(e.ground_energy(tol=1e-13)[0])[0]); D = np.asarray(e._st['DG']).copy()
        rng = np.random.default_rng(5); v0 = rng.standard_normal(n).astype(dt); v0 /= np.linalg.norm(v0)
        H = lambda x: e.matvec(np.ascontiguousarray(x), np.zeros(n, dt))
        # Lanczos
        v = v0.copy(); vp = np.zeros(n, dt); al, be = [], []; b = 0.0; nl = None
        for k in range(600):
            u = H(v)-b*vp; a = float(np.vdot(v, u).real); u -= a*v; b = float(np.linalg.norm(u)); al.append(a); be.append(b)
            th = eigh_tridiagonal(np.array(al), np.array(be[:-1]), select='i', select_range=(0, 0))[0][0] if k else a
            if abs(th-Eref) < 1e-10:
                nl = k+1; break
            vp, v = v, u/b
        # Davidson, diagonal preconditioner
        V = [v0.copy()]; W = [H(V[0])]; nd = None; prod = 1
        for it in range(600):
            Vm = np.array(V); Wm = np.array(W); Hs = Vm.conj() @ Wm.T; Hs = (Hs+Hs.conj().T)/2; th, s = eigh(Hs); th0 = float(th[0]); s0 = s[:, 0]
            if abs(th0-Eref) < 1e-10:
                nd = prod; break
            x = s0 @ Vm; r = s0 @ Wm - th0*x
            if len(V) >= 24:                                     # restart with the current Ritz vector
                V = [x/np.linalg.norm(x)]; W = [s0 @ Wm/np.linalg.norm(x)]
            den = th0-D; den[np.abs(den) < 0.05] = -0.05
            t = r/den
            for _ in range(2):
                for q in V:
                    t = t-np.vdot(q, t)*q
            t /= np.linalg.norm(t); V.append(t); W.append(H(t)); prod += 1
        print(json.dumps(dict(sector=sec, Delta=delta, dim=n, E0=Eref, lanczos_products=nl, davidson_products=nd, diagonal_spread=float(D.max()-D.min()))), flush=True)
