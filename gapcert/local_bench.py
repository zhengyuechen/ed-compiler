#!/usr/bin/env python3
"""Small-system checks of the criterion  F - delta G >= 0  (gapcert/local.py), all exact diagonalisation through
edc.Engine.

    python gapcert/local_bench.py OUT.json

1. Triplet gap known exactly.  Two-leg ladder, rung coupling 1, leg coupling lam.  At lam = 0 the gap is exactly 1 and
   the one-site bound must equal it.  At lam > 0 (reference: ED of the same ring) the bound from all operators of r
   neighbouring rungs shows what a strictly local operator costs: the excitation cannot spread.
2. Degenerate singlets with a triplet gap.  Majumdar-Ghosh ring (J2 = J1/2): two exactly degenerate singlet ground
   states.  The criterion is tested on both dimer states, on random combinations and on the mixture.
3. Low singlets below the triplet (18-site kagome torus): a bound obtained with spin-0 operators lands below the
   triplet gap, a bound obtained with spin-1 operators does not.
4. Two exact eigenstates, both with zero energy variance, that are not the lowest singlet and the lowest triplet.
   What the conditions flag and what they cannot flag."""
import sys, json, time
import numpy as np
import local as L


def spin_levels(eh, n, nup, k):
    """Lowest k levels of a sector with <S^2> of each vector."""
    w, v = eh.lowest(nup, k=k); return w, v, [L.casimir(v[:, c], n) for c in range(v.shape[1])]


def one_site(psi, eh, E0, n, i):
    phi = L.apply_local(psi, L.Z1.astype(float), [i], n); return float(phi @ eh.apply(phi)[:, 0] - E0*(phi @ phi))/float(phi @ phi)


def ladder(out, log):
    rows = []
    for Lr, lam in ((6, 0.0), (6, 0.2), (6, 0.5), (8, 0.2), (8, 0.5)):
        n = 2*Lr; bonds = [(2*x, 2*x + 1, 1.0) for x in range(Lr)]
        if lam: bonds += [(2*x + a, 2*((x + 1) % Lr) + a, lam) for x in range(Lr) for a in (0, 1)]
        eh = L.EngineH(n, bonds); w0, v0, s0 = spin_levels(eh, n, n//2, 2); w1, v1, s1 = spin_levels(eh, n, n//2 + 1, 2)
        assert abs(s0[0]) < 1e-8 and abs(s1[0] - 2) < 1e-6; E0 = float(w0[0]); gap = float(w1[0] - E0); psi = v0[:, 0]
        row = dict(rungs=Lr, leg_coupling=lam, E0=E0, gap=gap, one_site=one_site(psi, eh, E0, n, 0), regions={})
        for r in (1, 2, 3):
            if 3*2*r > n: continue
            b = region(psi, E0, n, eh, list(range(2*r)))
            row['regions'][f'{r} rung(s)'] = b
        rows.append(row); log(f'ladder {Lr} rungs, leg {lam}: gap {gap:.6f}; one site {row["one_site"]:.6f}; all operators of ' + ', '.join(f'{k}: {v:.6f}' for k, v in row['regions'].items()))
    assert abs(rows[0]['gap'] - 1) < 1e-10 and abs(rows[0]['one_site'] - 1) < 1e-10, 'decoupled rungs: the one-site bound is the exact gap'
    out['ladder'] = rows


def region(psi, E0, n, eh, A):
    """Lowest spin-1 energy above E0 in {O_A |0>}, by listing all spin-1 operators of the sites A."""
    ops = L.rank_basis(len(A), 1)
    Phi = np.array([L.apply_local(psi, m, A, n) for m in ops]).T; G = Phi.T @ Phi; F = Phi.T @ eh.apply(Phi) - E0*G
    return L.gen_min(F, G)[0]


def majumdar_ghosh(out, log):
    n = 16; bonds = [(i, (i + 1) % n, 1.0) for i in range(n)] + [(i, (i + 2) % n, 0.5) for i in range(n)]
    eh = L.EngineH(n, bonds); w0, v0, s0 = spin_levels(eh, n, n//2, 4); w1, v1, s1 = spin_levels(eh, n, n//2 + 1, 2)
    assert abs(w0[1] - w0[0]) < 1e-9 and abs(w0[0] + 3*n/8) < 1e-9 and max(abs(s0[0]), abs(s0[1])) < 1e-7, 'two degenerate singlets at -3N/8'
    E0 = float(w0[0]); gap = float(w1[0] - E0); rng = np.random.default_rng(7); ops = L.rank_basis(4, 1); A = [0, 1, 2, 3]; tests = []
    for trial in range(6):
        c = rng.normal(size=2) if trial < 4 else np.eye(2)[trial - 4]; psi = v0[:, :2] @ (c/np.linalg.norm(c))
        Phi = np.array([L.apply_local(psi, m, A, n) for m in ops]).T; G = Phi.T @ Phi; F = Phi.T @ eh.apply(Phi) - E0*G
        tests.append(dict(state='random combination' if trial < 4 else f'eigenvector {trial - 4}', bound_4_sites=L.gen_min(F, G)[0], min_eig_F_minus_gap_G=float(np.linalg.eigvalsh((F + F.T)/2 - gap*(G + G.T)/2)[0]),
                          one_site=one_site(psi, eh, E0, n, 0)))
    assert all(t['min_eig_F_minus_gap_G'] > -1e-9 and t['bound_4_sites'] >= gap - 1e-9 for t in tests)
    out['majumdar_ghosh'] = dict(n=n, E0=E0, degeneracy_of_lowest_singlet_level=2, gap=gap, tests=tests)
    log(f'Majumdar-Ghosh ring {n}: E0 = {E0:.6f} (twofold), triplet gap {gap:.6f}; bounds from 4 neighbouring sites over six states of the level: {min(t["bound_4_sites"] for t in tests):.6f} .. {max(t["bound_4_sites"] for t in tests):.6f}; '
        f'one site {min(t["one_site"] for t in tests):.6f} .. {max(t["one_site"] for t in tests):.6f}; smallest eigenvalue of F - gap G: {min(t["min_eig_F_minus_gap_G"] for t in tests):.2e}')


def kagome(out, log):
    from torus_geom import torus
    t = torus((2, -2), (-2, -1)); N = t['N']; bonds = [(i, j) for i, j, _ in t['bonds']]; eh = L.EngineH(N, bonds)
    w0, v0, s0 = spin_levels(eh, N, N//2, 10); w1, v1, s1 = spin_levels(eh, N, N//2 + 1, 6)
    sing = [c for c in range(len(w0)) if abs(s0[c]) < 1e-6]; trip = [c for c in range(len(w1)) if abs(s1[c] - 2) < 1e-5]
    E0 = float(w0[sing[0]]); E1 = float(w1[trip[0]]); gap = E1 - E0; psi = v0[:, sing[0]]
    nb = {i: set() for i in range(N)}
    for i, j in bonds: nb[i].add(j); nb[j].add(i)
    bow = [0] + sorted(nb[0]); tri = sorted([0, sorted(nb[0])[0], sorted(nb[0] & nb[sorted(nb[0])[0]])[0]])
    # 3. spin-0 operators against spin-1 operators, exact ground state
    res3 = {}
    for name, A in (('triangle', tri), ('bowtie', bow)):
        o = {}
        for J in (0, 1):
            ops = L.rank_basis(len(A), J); Phi = np.array([L.apply_local(psi, m, A, N) for m in ops]).T
            if J == 0: Phi = Phi - np.outer(psi, psi @ Phi)                 # the part orthogonal to the ground state
            G = Phi.T @ Phi; F = Phi.T @ eh.apply(Phi) - E0*G; o[J] = L.gen_min(F, G)[0]
        res3[name] = dict(spin0_operators=o[0], spin1_operators=o[1])
    singlet_gap = float(w0[sing[1]] - E0)
    t12 = torus((2, 0), (0, 2)); b12 = [(i, j) for i, j, _ in t12['bonds']]; e12 = L.EngineH(12, b12); x0, y0, z0 = spin_levels(e12, 12, 6, 6); x1, y1, z1 = spin_levels(e12, 12, 7, 2)
    n12 = {i: set() for i in range(12)}
    for i, j in b12: n12[i].add(j); n12[j].add(i)
    hexa = next(list(p) for p in __import__('itertools').permutations(range(12), 6) if p[0] == 0 and all(p[(c + 1) % 6] in n12[p[c]] for c in range(6)) and all(p[b] not in n12[p[a]] for a in range(6) for b in range(a + 2, 6) if (a, b) != (0, 5)))
    o12 = {}
    for J in (0, 1):
        ops = L.rank_basis(6, J); Phi = np.array([L.apply_local(y0[:, 0], m, hexa, 12) for m in ops]).T
        if J == 0: Phi = Phi - np.outer(y0[:, 0], y0[:, 0] @ Phi)
        G = Phi.T @ Phi; F = Phi.T @ e12.apply(Phi) - x0[0]*G; o12[J] = L.gen_min(F, G)[0]
    out['kagome12_spin_selection'] = dict(triplet_gap=float(x1[0] - x0[0]), lowest_singlet_excitation=float(sorted(x0[c] for c in range(len(x0)) if abs(z0[c]) < 1e-6)[1] - x0[0]), hexagon_spin0_operators=o12[0], hexagon_spin1_operators=o12[1])
    log(f'kagome 12, all operators of a hexagon (half of the torus): spin-0 operators {o12[0]:.6f}, spin-1 operators {o12[1]:.6f}; triplet gap {x1[0] - x0[0]:.6f}')
    out['kagome18_spin_selection'] = dict(E0=E0, triplet_gap=gap, lowest_singlet_excitation=singlet_gap, regions=res3)
    log(f'kagome 18b: triplet gap {gap:.6f}, lowest singlet excitation {singlet_gap:.6f}; ' + '; '.join(f'{k}: spin-0 operators {v["spin0_operators"]:.6f}, spin-1 operators {v["spin1_operators"]:.6f}' for k, v in res3.items()))
    # 4. wrong pair of exact eigenstates: an excited singlet (non-degenerate) and a higher triplet level
    c_s = next(c for c in sing[1:] if all(abs(w0[c] - w0[d]) > 1e-7 for d in range(len(w0)) if d != c)); c_t = next(c for c in trip if w1[c] - w1[trip[0]] > 1e-7)
    Es = float(w0[c_s]); Et = float(w1[c_t]); ps = v0[:, c_s]; var = lambda v, E: float(np.linalg.norm(eh.apply(v)[:, 0] - E*v)**2)
    flags = {}
    for name, A in (('one site', [0]), ('triangle', tri), ('bowtie', bow)):
        o = {0: None}
        for J in ((1,) if len(A) == 1 else (0, 1)):                    # one site: the identity is its only spin-0 operator
            ops = L.rank_basis(len(A), J); Phi = np.array([L.apply_local(ps, m, A, N) for m in ops]).T
            if J == 0: Phi = Phi - np.outer(ps, ps @ Phi)
            G = Phi.T @ Phi; F = Phi.T @ eh.apply(Phi) - Es*G; o[J] = L.gen_min(F, G)[0]
        flags[name] = dict(lowest_spin0_energy_above_reference=o[0], lowest_spin1_energy_above_reference=o[1])
    out['wrong_eigenstates'] = dict(true_gap=gap, reference_singlet_above_E0=Es - E0, triplet_above_E1=Et - E1, apparent_gap=Et - Es, variance_singlet=var(ps, Es), variance_triplet=var(v1[:, c_t], Et), conditions_on_the_wrong_singlet=flags)
    log(f'wrong pair on kagome 18b: singlet at E0 + {Es - E0:.6f}, triplet at E1 + {Et - E1:.6f}; apparent gap {Et - Es:.6f} against the true {gap:.6f}; energy variances {var(ps, Es):.1e}, {var(v1[:, c_t], Et):.1e}')
    for name, f in flags.items():
        s0 = 'none' if f['lowest_spin0_energy_above_reference'] is None else f'{f["lowest_spin0_energy_above_reference"]:+.6f}'
        log(f'   operators of {name:9s} on the wrong singlet: lowest spin-0 energy {s0} (negative = flagged), lowest spin-1 energy {f["lowest_spin1_energy_above_reference"]:+.6f}')


if __name__ == '__main__':
    t0 = time.time(); out = {}; ladder(out, print); majumdar_ghosh(out, print); kagome(out, print); out['seconds'] = round(time.time() - t0, 1)
    if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(f'done in {out["seconds"]} s')
