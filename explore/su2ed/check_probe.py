#!/usr/bin/env python3
"""Site-spin probe start states of su2ed (su2ed_probe) against the full Hilbert space, kagome 12.

Full space: S_z = 0 basis, H dense, ground state, O|0> with O = sum_i c_i S^z_i, weights |<n|O|0>|^2 by level.
su2ed: singlet ground state of Gamma, start vector in the S = 1 sector of momentum q, weights by level from its dense H;
then (adapted bases) the start vector projected onto every 1D irrep of the little group of q (and of the C2v subgroup at
Gamma): the projected weights add up to W and every level keeps its weight.  Patterns: Gamma (2,-1,-1)/sqrt6,
(0,1,-1)/sqrt2; M (1,0,0), (0,1,0), (1,1,0)/sqrt2, (1,i,0)/sqrt2."""
import itertools
import numpy as np
import su2ed_proto as S, su2ed_pg as PGm, su2ed_adapt as AD, su2ed_probe as PR, su2ed_symprod as SP

A1, A2 = (2, 0), (0, 2)
quiet = lambda *x: None


def levels(ev, w, tol=1e-8):
    """[(level, summed weight)] with weight > 1e-12, degenerate eigenvalues merged."""
    out = []
    for e, x in sorted(zip(ev, w)):
        if out and abs(e - out[-1][0]) < tol:
            out[-1][1] += x
        else:
            out.append([e, x])
    return [(e, x) for e, x in out if x > 1e-12]


def compare(L1, L2, what):
    assert len(L1) == len(L2), (what, len(L1), len(L2), L1[:4], L2[:4])
    d = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(L1, L2))
    return d


# ---------------------------------------------------------------- full space
E0 = S.KagomeSU2(A1, A2)
cl, P = E0.cl, E0.part
N, Nc = cl.N, cl.Nc
pos = np.array([np.array(cl.cell_of[i % Nc], float) + np.array([float(v) for v in cl.basis[i // Nc]]) for i in range(N)])
states = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2])
idx = {int(s): i for i, s in enumerate(states)}
Hf = np.zeros((len(states), len(states)))
for (i, j) in cl.bonds(1):
    for r, s in enumerate(states):
        si, sj = (s >> i) & 1, (s >> j) & 1
        Hf[r, r] += 0.25 if si == sj else -0.25
        if si != sj:
            Hf[idx[int(s ^ (1 << i) ^ (1 << j))], r] += 0.5
evf, Vf = np.linalg.eigh(Hf)
g0 = Vf[:, 0]
print(f'full space: dim {len(states)}, E0 {evf[0]:.12f}, next {evf[1]:.12f}', flush=True)
szf = np.array([[((s >> i) & 1) - 0.5 for i in range(N)] for s in states])          # (states, sites)


def full_weights(ca, k):
    c = np.array([ca[i // Nc] * np.exp(-1j * (k[0] * pos[i, 0] + k[1] * pos[i, 1])) for i in range(N)]) / np.sqrt(Nc)
    v = (szf @ c) * g0
    w = np.abs(Vf.conj().T @ v) ** 2
    return float(np.vdot(v, v).real), levels(evf - evf[0], w)


# ---------------------------------------------------------------- su2ed
E0s = S.KagomeSU2(A1, A2, Stot=0, part=P)
AB = AD.AdaptedBasis(E0s, log=quiet)
Ap = AB.reduced()
Mq = next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
cases = [('Gamma', P.zero, (2, -1, -1)), ('Gamma', P.zero, (0, 1, -1)), ('M', Mq, (1, 0, 0)), ('M', Mq, (0, 1, 0)),
         ('M', Mq, (1, 1, 0)), ('M', Mq, (1, 1j, 0))]
worst = 0.0
for basis in ('shared', 'adapted'):
    Ein = S.KagomeSU2(A1, A2, Stot=0, part=P, Apart=Ap if basis == 'adapted' else None)
    evi, Vi = np.linalg.eigh(Ein.dense())
    gs = Vi[:, 0]
    assert abs(evi[0] - evf[0]) < 1e-10 and evi[1] - evi[0] > 1e-6
    for name, q, ca in cases:
        ca = np.array(ca, complex); ca /= np.linalg.norm(ca)
        Eout = S.KagomeSU2(A1, A2, K=P.add[Ein.K, q], Stot=1, part=P, Apart=Ein.Apart if basis == 'adapted' else None)
        y = PR.site_probe(Ein, Eout, ca, q, gs)
        evo, Vo = np.linalg.eigh(Eout.dense())
        Lsu = levels(evo - evi[0], np.abs(Vo.T @ y) ** 2)
        Wf, Lf = full_weights(ca, P.ks[q])
        d = compare(Lf, Lsu, (basis, name, tuple(ca)))
        dW = abs(float(np.vdot(y, y).real) - Wf)
        worst = max(worst, d, dW)
        line = f'{basis:8s} {name:5s} c={np.round(ca, 3)}: W {Wf:.10f} (su2ed {np.vdot(y, y).real:.10f}), {len(Lf)} levels with weight, max diff {d:.1e}'
        if basis == 'adapted':          # projection onto the irreps of the little group of q (and the C2v subgroup at Gamma)
            PG = PGm.PointGroup(Eout, log=quiet)
            groups = [PG.little] + ([['E', 'R3', 'S0', 'S3']] if name == 'Gamma' else [])
            Hd = Eout.dense()
            for G in groups:
                PG.little = list(G)
                tab = cl.irrep_table(P.ks[Eout.K], G)
                tot, parts = 0.0, []
                for ir, chars in tab.items():
                    if any(abs(complex(chars[g]).imag) > 1e-12 for g in G):
                        parts.append(f'{ir}:complex'); continue
                    Mp = SP.SymMaps(Eout, AB, chars, PG=PG, log=quiet)
                    if Mp.n == 0:
                        continue
                    st = (Mp.Fmat @ y) / len(G)
                    Hc = Mp.Fmat @ (Hd @ Mp.Emat.toarray())
                    ev, V = np.linalg.eigh((Hc + Hc.T) / 2)
                    Wi = float(np.vdot(st, st).real); tot += Wi
                    parts.append(f'{ir}:{Wi:.6f}')
                    for e, x in levels(ev - evi[0], np.abs(V.T @ st) ** 2):          # each level and weight is one of the full list
                        j = int(np.argmin([abs(e - l[0]) for l in Lf]))
                        assert abs(Lf[j][0] - e) < 1e-9 and x <= Lf[j][1] + 1e-12, (name, ir, e, x, Lf[j])
                line += f' | {len(G)} ops: {" ".join(parts)} sum {tot:.10f}'
                if len(tab) == len(G):                 # abelian: the 1D irreps cover everything
                    assert abs(tot - Wf) < 1e-10, (tot, Wf)
        print(line, flush=True)
        assert d < 1e-10 and dW < 1e-10
print(f'ok, worst {worst:.1e}')
