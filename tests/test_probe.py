#!/usr/bin/env python3
"""bench/probe_run.py on the 12-site kagome torus against explicit operators in the full S_z = 0 basis."""
import os, sys, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench'))
import numpy as np, scipy.sparse as sps
import edc_lattices as L
import corr_tools as ct, probe_run as pr

cl = L.LatticeCluster('kagome', (2, 0), (0, 2)); N = cl.N; geo = ct.geometry(cl)
sz, sp_ = sps.csr_matrix(np.array([[-0.5, 0], [0, 0.5]])), sps.csr_matrix(np.array([[0, 0], [1.0, 0]]))
sx, sy = (sp_+sp_.T)/2, (sp_-sp_.T)/2j
def site_op(o, a):
    out = sps.identity(1, dtype=complex, format='csr')
    for s in range(N-1, -1, -1):
        out = sps.kron(out, o if s == a else sps.identity(2), format='csr')
    return out
S = [[site_op(o, a) for o in (sx, sy, sz)] for a in range(N)]
H = sum(sum(S[i][c] @ S[j][c] for c in range(3)) for i, j in cl.bonds(1))
states = [s for s in range(2**N) if bin(s).count('1') == N//2]
Hs = H[states][:, states].toarray()
w, U = np.linalg.eigh((Hs+Hs.conj().T)/2)
assert w[1]-w[0] > 1e-6
psi0 = np.zeros(2**N, complex); psi0[states] = U[:, 0]
def cross_z(i, j):
    return S[i][0] @ S[j][1]-S[i][1] @ S[j][0]

for mom, probes in (('M', ['spin:A1', 'spin:B1', 'spin:B2', 'chir:A2', 'chir:B2']), ('G', ['spin:E2', 'chir:A2', 'chir:B1'])):
    res = pr.run('2,0,0,2', N//2, mom, probes, steps=200, device=os.environ.get('PROBE_DEVICE', 'cpu'), log=lambda s: None)
    assert abs(res['E0']-w[0]) < 1e-9
    for p in res['probes']:
        typ = p['probe'].split(':')[0]; c = np.array(p['pattern'])
        if typ == 'spin':
            O = sum(c[i]*S[i][2] for i in range(N))
        else:
            O = sum(c[t]*sum(cross_z(tri[u], tri[(u+1) % 3]) for u in range(3)) for t, tri in enumerate(geo['tris']))
        v = (O @ psi0)[states]
        tot = float(np.vdot(v, v).real)
        assert abs(tot-p['total']) < 1e-9*max(1.0, tot), (p['probe'], tot, p['total'])
        amp = np.abs(U.conj().T @ v)**2/tot
        ref = []
        for e_, a_ in zip(w-w[0], amp):
            if a_ < 1e-12:
                continue
            if ref and abs(e_-ref[-1][0]) < 1e-7:
                ref[-1][1] += a_
            else:
                ref.append([e_, a_])
        got = [x for x in p['poles'] if x[1] > 1e-10]
        for (e1, a1), (e2, a2) in zip(ref[:6], got[:6]):
            assert abs(e1-e2) < 1e-7 and abs(a1-a2) < 1e-7, (p['probe'], ref[:6], got[:6])
        print(f"{mom} {p['probe']}: total {tot:.6f}; lowest pole {ref[0][0]:.6f} with share {ref[0][1]:.4f} (engine {got[0][0]:.6f}, {got[0][1]:.4f})")
print('test_probe: all checks passed')
