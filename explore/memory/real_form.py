#!/usr/bin/env python3
"""Complex blocks as real ones: half the vector, exactly (memory).

A block is labelled by a one-dimensional character chi of a group G (translations times some point operations).  When
chi is complex, the vector is complex: 16 bytes per state.  The Hamiltonian is real, so complex conjugation K commutes
with it and maps the block of chi onto the block of chi*.  If a lattice operation f (C2, a mirror) with
    chi(f^-1 g f) = chi(g)*  for every g in G,   chi(f^2) = +1
exists, the antiunitary T = K f maps the block onto itself and T^2 = 1.  The vectors with T psi = psi form a real
vector space of real dimension D (D = complex dimension of the block), H maps it onto itself, and the D levels of the
block are the levels of H on it.  In amplitudes: psi(g s) = chi(g)* psi(s) as before and psi(f s) = conj(psi(s)), so
psi is fixed by its values on the orbits of the doubled group G + fG: about D/2 complex numbers = D real ones.

mode `check`: small clusters, every complex block of a few S_z sectors: the real space is built by brute force in the
  whole S_z sector (projectors), its real dimension and the spectrum of H on it are compared with the complex block of
  edc_sub.SubEngine; also the number of orbits of the doubled group (stored complex amplitudes).
mode `census kind a1x,a1y a2x,a2y nup`: which blocks of a large cluster are complex and which of those have such an f
  (group level only; dimensions estimated as binomial / |G|).
Usage: real_form.py check | census kagome 2,2 -2,4 18"""
import sys, os, math, itertools
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_lattices as L, edc_hubbard_sym as hs, edc_sub


def find_f(cl, perms, chars):
    """A point operation f with chi(f^-1 g f) = chi(g)* on G and chi(f^2) = 1 (None if the block has none)."""
    index = {tuple(p): c for p, c in zip(perms, chars)}; N = cl.N
    for name in cl.point_ops():
        F = cl.point_perm(name); Fi = [0]*N
        for a, b in enumerate(F):
            Fi[b] = a
        ok = True
        for p, c in zip(perms, chars):                             # the permutation f^-1 g f: s -> Fi[p[F[s]]]
            q = tuple(Fi[p[F[s]]] for s in range(N))
            if q not in index or abs(index[q]-np.conj(c)) > 1e-9:
                ok = False; break
        if not ok:
            continue
        f2 = tuple(F[F[s]] for s in range(N))
        if f2 in index and abs(index[f2]-1) < 1e-9:
            return name
    return None


def act(states, perm):
    out = np.zeros_like(states)
    for i, t in enumerate(perm):
        out |= ((states >> i) & 1) << t
    return out


def check(kind, A1, A2, J, nups):
    cl = L.LatticeCluster(kind, A1, A2); N = cl.N; model = cl.heisenberg(*J); worst = 0.0; nblk = nreal = 0; rows = []
    for nup in nups:
        states = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)], np.int64); states.sort(); S = len(states)
        r, c, v = [], [], []                                       # H in the whole S_z sector
        for sh, Jv in enumerate(J, start=1):
            for a, b in cl.bonds(sh):
                sa, sb = (states >> a) & 1, (states >> b) & 1; par = sa == sb
                r.append(np.arange(S)); c.append(np.arange(S)); v.append(np.where(par, Jv/4, -Jv/4))
                fl = np.nonzero(~par)[0]; r.append(fl); c.append(np.searchsorted(states, states[fl] ^ ((1 << a) | (1 << b)))); v.append(np.full(len(fl), Jv/2))
        H = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(S, S))
        for k, ir, fl, pops, mult in hs.sectors(cl, nup, N-nup):
            if fl:
                continue
            perms, chars, _ = cl.group(k, ir, allowed=pops) if pops is not None else cl.group(k, ir)
            if max(abs(complex(x).imag) for x in chars) < 1e-12:
                nreal += 1; continue
            e = edc_sub.SubEngine(model, nup, cl, k, ir, 0, device='cpu', point_ops=pops, stored=0); D = e.dim
            if D == 0:
                continue
            f = find_f(cl, perms, chars)
            if f is None:
                rows.append((nup, k, ir, D, None)); continue
            x = np.zeros(D, complex); y = np.zeros(D, complex); Hc = np.zeros((D, D), complex)
            for j in range(D):
                x[:] = 0; x[j] = 1; e.matvec(x, y); Hc[:, j] = y
            ref = np.linalg.eigvalsh(Hc)
            idx = [np.searchsorted(states, act(states, p)) for p in perms]; idf = np.searchsorted(states, act(states, cl.point_perm(f)))
            # P psi = (1/|G|) sum_g conj(chi(g)) U_g psi with (U_g psi)(g s) = psi(s); T psi = conj(U_f psi)
            seen = np.zeros(S, bool); gens = []; nself = nfree2 = 0
            for s0 in range(S):
                if seen[s0]:
                    continue
                b = np.zeros(S, complex)
                for ix, ch in zip(idx, chars):
                    b[ix[s0]] += np.conj(ch); seen[ix[s0]] = True
                if np.abs(b).max() < 1e-9:
                    continue
                Tb = np.zeros(S, complex); Tb[idf] = np.conj(b)
                selfc = seen[idf[s0]] and bool(np.abs(Tb).max() > 0) and any(ix[s0] == idf[s0] for ix in idx)
                nself += selfc; nfree2 += not selfc
                gens.append(b+Tb); gens.append(1j*b-1j*Tb)         # (1 + T) b and (1 + T)(i b)
            M = np.array([np.concatenate([g.real, g.imag]) for g in gens]).T
            U, sv, _ = np.linalg.svd(M, full_matrices=False); rank = int((sv > 1e-9*sv[0]).sum()); W = U[:, :rank]
            HW = np.vstack([H @ W[:S], H @ W[S:]]); Hr = W.T @ HW; lev = np.linalg.eigvalsh((Hr+Hr.T)/2)
            leak = float(np.linalg.norm(HW-W @ Hr))                 # H maps the real space onto itself
            assert rank == D, (kind, nup, k, ir, rank, D)
            d = float(np.abs(lev-ref).max()); worst = max(worst, d, leak); nblk += 1
            assert d < 1e-9 and leak < 1e-9, (kind, nup, k, ir, d, leak)
            rows.append((nup, k, ir, D, (f, nself, nfree2//2)))
    nof = [r for r in rows if r[4] is None]; yes = [r for r in rows if r[4] is not None]
    stored = sum(r[4][1]+r[4][2] for r in yes); tot = sum(r[3] for r in yes)
    print(f'  {kind} {A1},{A2}, {N} sites, J {J}, N_up {list(nups)}: {nreal} real blocks; {len(yes)} complex blocks with an antiunitary partner '
          f'(real dimension = D in all, levels and invariance to {worst:.1e}; stored complex amplitudes {stored:,d} for {tot:,d} states, ratio {stored/tot:.3f}); '
          f'{len(nof)} complex blocks without one' + (f': {[(r[0], tuple(round(v, 3) for v in r[1]), r[2], r[3]) for r in nof]}' if nof else ''), flush=True)


def census(kind, A1, A2, nup):
    cl = L.LatticeCluster(kind, A1, A2); N = cl.N; tot = {'real': 0.0, 'complex, real form exists': 0.0, 'complex, none': 0.0}; nb = dict.fromkeys(tot, 0); big = dict.fromkeys(tot, 0.0)
    for k, ir, fl, pops, mult in hs.sectors(cl, nup, N-nup):
        perms, chars, _ = cl.group(k, ir, allowed=pops) if pops is not None else cl.group(k, ir); dim = math.comb(N, nup)/len(perms)/(2 if fl else 1)
        if max(abs(complex(x).imag) for x in chars) < 1e-12:
            key = 'real'
        else:
            key = 'complex, real form exists' if find_f(cl, perms, chars) else 'complex, none'
        tot[key] += dim; nb[key] += 1; big[key] = max(big[key], dim)
    S = sum(tot.values()); print(f'{kind} {A1},{A2}, {N} sites, N_up {nup}: point operations {cl.point_ops()}')
    for key in tot:
        print(f'  {key:28s} {nb[key]:3d} blocks, {tot[key]/S:6.1%} of the rows solved, largest block about {big[key]:.3e} states')
    b_now = sum(tot[k_]*(8 if k_ == 'real' else 16) for k_ in tot); b_new = sum(tot[k_]*(16 if k_ == 'complex, none' else 8) for k_ in tot)
    print(f'  bytes of one vector summed over the blocks: {b_now/2**30:.1f} GiB now, {b_new/2**30:.1f} GiB with real forms; '
          f'largest vector {max(big["real"]*8, big["complex, real form exists"]*16, big["complex, none"]*16)/2**30:.2f} -> '
          f'{max(big["real"]*8, big["complex, real form exists"]*8, big["complex, none"]*16)/2**30:.2f} GiB')


if sys.argv[1] == 'check':
    check('kagome', (2, 0), (0, 2), (1.0, 0.3), (7, 8))
    check('triangular', (3, 0), (0, 3), (1.0, 0.15), (5, 6))
    check('triangular', (2, 2), (-2, 4), (1.0, 0.1), (7, 8))
    check('square', (4, 0), (0, 4), (1.0, 0.5), (11, 12))
    check('kagome', (3, 0), (0, 2), (1.0, -0.2), (13, 14))
    check('square', (4, 2), (-2, 4), (1.0, 0.4), (15, 16))
else:
    census(sys.argv[2], tuple(int(v) for v in sys.argv[3].split(',')), tuple(int(v) for v in sys.argv[4].split(',')), int(sys.argv[5]))
