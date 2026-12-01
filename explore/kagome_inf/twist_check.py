#!/usr/bin/env python3
"""Check of the spin-flux model (edc_twist) on small finite kagome cylinders against an explicit GPU reference.

    twist_check.py ENGINE_DIR [D=1024]

Reference: the seam-gauge Hamiltonian (real at theta = pi) on every N_up sector, split by the magnetic translation
T' = G T (T: one cell around, G = (-1)^{number of up spins with 0 <= y < 1}); [H, T'] is checked, T'^c = (-1)^{N_up}
fixes the allowed magnetic momenta q in Z_2c (eigenvalue exp(i pi q / c)) to q = N_up mod 2; each (N_up, q) block is
diagonalised densely on the GPU (cupy).  Engine: edc_twist.TwistModel in the uniform gauge, finite DMRG of the layer
engine (edc_dmrg.ground_state) at bond dimension D in every (N_up, K).  Printed: the lowest level of every block, which q
each engine level matches (and the rule q(K, N_up) that it follows), and theta = 0 against edc_dmrg.Model."""
import sys, os, time, json
V = sys.argv[1]; sys.path.insert(0, V)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_twist as tw

kw = dict(a.split('=', 1) for a in sys.argv[2:]); Dmax = int(kw.get('D', 1024)); out = dict(cases=[]); fails = []


def reference(lat, nup, theta):
    H, st = tw.seam_hamiltonian(lat, nup, theta); c = lat.c; N = lat.N; n = len(st)
    perm = lat.translation(); ys = [y for ys_ in lat.layers for y in ys_]
    strip = sum(1 << j for j in range(N) if 0 <= ys[j] < 1) if abs(np.cos(theta) + 1) < 1e-12 else 0   # gauge strip only for theta = pi (theta = 0: T' = T)
    tcode = np.zeros(n, dtype=np.int64)
    for a in range(N):
        tcode |= ((st >> a) & 1) << perm[a]
    tidx = np.searchsorted(st, tcode); g = np.array([(-1)**bin(int(x) & strip).count('1') for x in tcode])   # T'|s> = g(Ts) |Ts>
    import scipy.sparse as sp
    Tp = sp.csr_matrix((g.astype(float), (tidx, np.arange(n))), shape=(n, n))
    comm = abs(H @ Tp - Tp @ H).max(); TpC = Tp
    for _ in range(c - 1):
        TpC = TpC @ Tp
    tc = abs(TpC - ((-1)**nup if strip else 1)*sp.identity(n)).max()          # T'^c = (-1)^N_up at theta = pi, T^c = 1 at theta = 0
    seen = np.zeros(n, bool); cols = {q: [] for q in range(2*c)}
    for s in range(n):
        if seen[s]:
            continue
        orb = [s]; sig = [1.0]; x = s
        while True:
            y = int(tidx[x]); sg = sig[-1]*g[x]
            if y == s:
                break
            orb.append(y); sig.append(sg); x = y
        seen[orb] = True; p = len(orb); sp_ = sg                      # T'^p |s> = sp_ |s>
        for q in range(2*c):
            lam = np.exp(1j*np.pi*q/c)
            if abs(lam**p - sp_) > 1e-9:
                continue
            v = np.zeros(n, complex); v[orb] = np.array(sig)*lam**(-np.arange(p))/np.sqrt(p); cols[q].append(v)
    lows = {}
    import cupyx.scipy.sparse as csp
    Hs = csp.csr_matrix(H.astype(complex))
    for q, vs in cols.items():
        if not vs:
            continue
        Vq = cp.asarray(np.array(vs).T); Hq = Vq.conj().T @ (Hs @ Vq); w = cp.linalg.eigvalsh(0.5*(Hq + Hq.conj().T)); lows[q] = float(w[0]); del Vq, Hq
    return lows, comm, tc


for Lx, c, tail in ((3, 2, False), (2, 3, True)):
    lat = ed.kagome_cylinder(Lx, c, tail=tail); N = lat.N
    for theta in (0.0, np.pi):
        t0 = time.perf_counter(); m = tw.TwistModel(lat, theta); m0 = ed.Model(lat) if theta == 0 else None
        for nup in (N//2, N//2 + 1):
            ref, comm, tc = reference(lat, nup, theta); M = nup - N/2
            allowed = sorted(ref); parity_ok = all(q % 2 == nup % 2 for q in allowed)
            row = dict(lattice=lat.name, N=N, theta=theta, N_up=nup, M=M, commutator=comm, Tc_minus_sign=tc, allowed_q=allowed, parity_q_eq_Nup=parity_ok, reference={str(q): v for q, v in ref.items()}, engine={})
            print(f'{lat.name}, theta = {theta/np.pi:.0f} pi, N_up = {nup} (M = {M:+.0f}): |[H, T\']| {comm:.1e}, |T\'^c - (-1)^N_up| {tc:.1e}; allowed q (Z_{2*c}) {allowed} (q = N_up mod 2: {parity_ok})', flush=True)
            print('   reference lowest per q: ' + ', '.join(f'q={q}: {v:.10f}' for q, v in sorted(ref.items())), flush=True)
            for K in range(c):
                E, eng, info = ed.ground_state(m, Dmax, nup=nup, K=K, seed=0, tol=1e-9); E = float(E)
                dmin = min(abs(v - E) for v in ref.values()); match = [q for q, v in ref.items() if abs(v - E) < 1e-6]
                row['engine'][str(K)] = dict(E=E, matches_q=match, closest_difference=dmin)
                extra = ''
                if m0 is not None:
                    E0, _, _ = ed.ground_state(m0, Dmax, nup=nup, K=K, seed=0, tol=1e-9); extra = f', untwisted model {float(E0):.10f} (difference {abs(float(E0)-E):.1e})'; row['engine'][str(K)]['untwisted'] = float(E0)
                print(f'   engine K = {K}: {E:.10f} matches q = {match} (closest reference {dmin:.1e})' + extra, flush=True)
                if not match:
                    fails.append((lat.name, theta, nup, K))
            out['cases'].append(row)
        print(f'   ({time.perf_counter()-t0:.0f} s)', flush=True)
out['failed'] = fails; json.dump(out, open(kw.get('out', 'twist_check.json'), 'w'), indent=1, default=float)
print('twist_check: ' + ('every engine level matches a reference block' if not fails else f'FAILED {fails}'), flush=True)
