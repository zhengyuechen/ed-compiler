#!/usr/bin/env python3
"""Site-spin probe spectra from the singlet ground state with the point group (su2ed_symprod + su2ed_probe), CPU.

    python explore/su2ed/probe_sym.py A1x A1y A2x A2y gs_irrep qlist [steps]
        qlist: comma list of G (Gamma, target group = the C2v subgroup E,R3,S0,S3, where the E2 rows are 1D) and M.

Ground state: Gamma, S = 0, irrep gs_irrep of the full little group, Lanczos in compact coordinates; lifted to the
momentum sector (x = F^T c / |G|).  For each q and each sublattice a, the real pattern c_i = exp(-i q.R_i) / sqrt(Nc) on
sublattice a (c_a = exp(i q.delta_a)); its start vector y_a in (S = 1, K = q) is projected onto every 1D irrep of the
target group (F y / |G|).  Per irrep: W = sum_a |projection|^2 (the static weight of the normalised pattern of that kind,
since the three sublattice patterns are an orthonormal basis of the patterns of momentum q), and the spectrum (poles,
shares) from the projection with the largest weight.  One JSON line per (q, irrep)."""
import sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_symprod as SP, su2ed_probe as PR

a = sys.argv[1:]
A1, A2, gsir, qlist = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), a[4], a[5].split(',')
steps = int(a[6]) if len(a) > 6 else 300
t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=0); P = E0.part
AB = AD.AdaptedBasis(E0)
G = SP.SU2Sym(A1, A2, P.zero, 0, gsir, backend='cpu', part=P, AB=AB)
Eg, c, res, it = G.ground_state()
x = (G.maps.Fmat.T @ c) / len(G.little)
print(json.dumps(dict(ground=dict(irrep=gsir, E0=Eg, residual=res, steps=it, n=G.n, norm_lift=float(np.linalg.norm(x)),
                                   seconds=round(time.time() - t0, 1)))), flush=True)
Ein = G.eng.host
for qn in qlist:
    q = P.zero if qn == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    ops = ['E', 'R3', 'S0', 'S3'] if qn == 'G' else None
    t1 = time.time()
    Eout = S.KagomeSU2(A1, A2, K=P.add[Ein.K, q], Stot=1, part=P, Apart=Ein.Apart)
    kq = P.ks[q]
    ys = []
    for sub in range(3):
        ca = np.zeros(3, complex)
        ca[sub] = np.exp(1j * float(kq[0] * float(Ein.cl.basis[sub][0]) + kq[1] * float(Ein.cl.basis[sub][1])))
        y = PR.site_probe(Ein, Eout, ca, q, x)
        j = int(np.argmax(np.abs(y))); ph = y[j] / abs(y[j])
        yr = (y / ph)
        assert np.abs(yr.imag).max() < 1e-10 * np.abs(yr).max(), 'start vector not real up to a phase'
        ys.append(np.ascontiguousarray(yr.real))
    tprobe = time.time() - t1
    PGq = PGm.PointGroup(Eout, log=lambda *z: None)
    grp = ops if ops is not None else PGq.little
    tab = Ein.cl.irrep_table(P.ks[Eout.K], grp)
    eng = None
    for ir in tab:
        if any(abs(complex(tab[ir][g]).imag) > 1e-12 for g in grp):
            print(json.dumps(dict(q=qn, irrep=ir, skipped='complex characters'))); continue
        t2 = time.time()
        M = SP.SU2Sym(A1, A2, Eout.K, 1, ir, backend='cpu', part=P, AB=AB, eng=eng, ops=ops)
        eng = M.eng
        st = [(M.maps.Fmat @ y) / len(grp) for y in ys]
        Ws = [float(s @ s) for s in st]
        W = sum(Ws)
        out = dict(q=qn, group=grp, irrep=ir, n=M.n, W=W, W_by_sublattice=Ws, probe_s=round(tprobe, 1))
        if W > 1e-14:
            jb = int(np.argmax(Ws))
            Wj, ev, wt = M.spectrum(st[jb], steps=steps)
            lev = []
            for e, w in sorted(zip(ev - Eg, wt / Wj)):
                if lev and abs(e - lev[-1][0]) < 1e-7:
                    lev[-1][1] += w
                else:
                    lev.append([e, w])
            lev = [(round(e, 6), round(w, 6)) for e, w in lev if w > 1e-10]
            out.update(levels=lev[:8], spectrum_s=round(time.time() - t2, 1))
        print(json.dumps(out), flush=True)
print(json.dumps(dict(total_s=round(time.time() - t0, 1))), flush=True)
