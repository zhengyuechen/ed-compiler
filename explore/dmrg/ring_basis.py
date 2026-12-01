#!/usr/bin/env python3
"""Rings as supersites: the ring basis with (S_z, k) labels and the ring operators, checked on small cylinders.

ring_basis(L): unitary U from the product basis of a ring of L spins 1/2 to momentum states (orbits of the translation
T around the ring; T |m, k, a> = exp(-2 pi i k / L) |m, k, a>), with the charge (m, k) of every state, m = number of
up spins.
ring_ops(L): H_ring and the momentum components S_q^c = L^(-1/2) sum_j exp(2 pi i q j / L) S_j^c, c in (z, +, -), in
that basis.  S_q^c changes the charge by (0 or +-1, q).  The coupling of two neighbouring rings is
sum_j S_j(r).S_j(r+1) = sum_q [ S_q^z S_-q^z + (S_q^+ S_-q^- + S_q^- S_-q^+)/2 ].
The check: H of a cylinder of a few rings assembled from these ring operators, block by block in the total (m, k), against
the product-basis Hamiltonian."""
import sys, itertools, math
import numpy as np


def ring_basis(L):
    d = 1 << L
    shift = lambda c: ((c << 1) | (c >> (L-1))) & (d-1)               # site y -> y + 1
    seen = np.zeros(d, bool); cols = []; charges = []
    for c in range(d):
        if seen[c]:
            continue
        orb = [c]; x = shift(c)
        while x != c:
            orb.append(x); x = shift(x)
        for x in orb:
            seen[x] = True
        p = len(orb); m = bin(c).count('1')
        for k in range(L):
            if (k*p) % L:
                continue                                              # this momentum does not exist on this orbit
            v = np.zeros(d, complex)
            for t, x in enumerate(orb):
                v[x] = np.exp(2j*np.pi*k*t/L)/math.sqrt(p)            # T v = exp(-2 pi i k / L) v
            cols.append(v); charges.append((m, k))
    order = sorted(range(d), key=lambda i: charges[i])
    return np.array([cols[i] for i in order]).T, [charges[i] for i in order]


def site_ops(L):
    d = 1 << L; sz = np.zeros((L, d, d)); sp = np.zeros((L, d, d))
    for c in range(d):
        for j in range(L):
            b = (c >> j) & 1; sz[j, c, c] = 0.5 if b else -0.5
            if not b:
                sp[j, c | (1 << j), c] = 1.0
    return sz, sp, sp.transpose(0, 2, 1).copy()


def ring_ops(L, J=1.0):
    U, ch = ring_basis(L); sz, sp, sm = site_ops(L)
    Hr = sum(J*(sz[j] @ sz[(j+1) % L] + 0.5*(sp[j] @ sm[(j+1) % L] + sm[j] @ sp[(j+1) % L])) for j in range(L)) if L > 2 else \
        J*(sz[0] @ sz[1] + 0.5*(sp[0] @ sm[1] + sm[0] @ sp[1]))
    ph = lambda q: np.exp(2j*np.pi*q*np.arange(L)/L)/math.sqrt(L)
    Sq = {(c, q): U.conj().T @ np.tensordot(ph(q), s, axes=(0, 0)) @ U for c, s in (('z', sz), ('+', sp), ('-', sm)) for q in range(L)}
    return U, ch, U.conj().T @ Hr @ U, Sq


if __name__ == '__main__':
    L = int(sys.argv[1]); Lx = int(sys.argv[2])
    U, ch, Hr, Sq = ring_ops(L); d = 1 << L
    assert np.allclose(U.conj().T @ U, np.eye(d)), 'ring basis not unitary'
    viol = 0.0                                                         # charge selection rules of the ring operators
    dm = {'z': 0, '+': 1, '-': -1}
    for (c, q), O in Sq.items():
        for a in range(d):
            for b in np.nonzero(np.abs(O[:, a]) > 1e-12)[0]:
                if ch[b] != (ch[a][0]+dm[c], (ch[a][1]+q) % L):
                    viol = max(viol, abs(O[b, a]))
    nnz = np.mean([np.sum(np.abs(O) > 1e-12)/d for O in Sq.values()])
    sizes = {}
    for q in ch:
        sizes[q] = sizes.get(q, 0)+1
    print(f'ring of {L}: {d} states in {len(sizes)} charge sectors (largest {max(sizes.values())}); ring operators S_q^c: '
          f'largest element breaking the selection rule {viol:.1e}, {nnz:.1f} non-zeros per column on average; H_ring off-block {np.abs(Hr - np.diag(np.diag(Hr))).max():.2f}')
    # cylinder of Lx rings from ring operators, one total-charge block at a time
    N = L*Lx; target_m = N//2
    states = [s for s in itertools.product(range(d), repeat=Lx) if sum(ch[x][0] for x in s) == target_m]
    Eprod = None
    if N <= 16:                                                        # product-basis reference, resolved by momentum
        sz, sp, sm = site_ops(N)
        site = lambda x, y: x*L + (y % L)
        H = sum(sz[site(x, y)] @ sz[site(x, y+1)] + 0.5*(sp[site(x, y)] @ sm[site(x, y+1)] + sm[site(x, y)] @ sp[site(x, y+1)])
                for x in range(Lx) for y in range(L) if L > 2 or y == 0)
        H = H + sum(sz[site(x, y)] @ sz[site(x+1, y)] + 0.5*(sp[site(x, y)] @ sm[site(x+1, y)] + sm[site(x, y)] @ sp[site(x+1, y)])
                    for x in range(Lx-1) for y in range(L))
        T = np.zeros((1 << N, 1 << N))
        for c in range(1 << N):
            t = 0
            for x in range(Lx):
                for y in range(L):
                    if (c >> site(x, y)) & 1:
                        t |= 1 << site(x, y+1)
            T[t, c] = 1.0
        sel = [c for c in range(1 << N) if bin(c).count('1') == target_m]; Hs = H[np.ix_(sel, sel)]; Ts = T[np.ix_(sel, sel)]
        Eprod = {}
        for k in range(L):
            Pk = sum(np.exp(2j*np.pi*k*t/L)*np.linalg.matrix_power(Ts, t) for t in range(L))/L   # projector on T = exp(-2 pi i k / L)
            w, v = np.linalg.eigh(Pk); V = v[:, w > 0.5]
            Eprod[k] = float(np.linalg.eigvalsh(V.conj().T @ Hs @ V)[0])
    print(f'cylinder of {Lx} rings x {L}, S_z = 0: lowest level in each momentum sector, from ring operators' + (' / from the product basis' if Eprod else ''))
    for k in range(L):
        blk = [s for s in states if sum(ch[x][1] for x in s) % L == k]; idx = {s: i for i, s in enumerate(blk)}; n = len(blk)
        Hk = np.zeros((n, n), complex)
        for i, s in enumerate(blk):
            for r in range(Lx):
                for b in np.nonzero(np.abs(Hr[:, s[r]]) > 1e-12)[0]:
                    Hk[idx[s[:r]+(b,)+s[r+1:]], i] += Hr[b, s[r]]
            for r in range(Lx-1):
                for q in range(L):
                    for c1, c2, cf in (('z', 'z', 1.0), ('+', '-', 0.5), ('-', '+', 0.5)):
                        A, B = Sq[(c1, q)][:, s[r]], Sq[(c2, (-q) % L)][:, s[r+1]]
                        for a in np.nonzero(np.abs(A) > 1e-12)[0]:
                            for b in np.nonzero(np.abs(B) > 1e-12)[0]:
                                Hk[idx[s[:r]+(a, b)+s[r+2:]], i] += cf*A[a]*B[b]
        assert np.abs(Hk-Hk.conj().T).max() < 1e-10
        e = float(np.linalg.eigvalsh(Hk)[0])
        print(f'  k = {k}: block of {n:5d} states, E = {e:.10f}' + (f' / {Eprod[k]:.10f}  (difference {abs(e-Eprod[k]):.1e})' if Eprod else ''))
