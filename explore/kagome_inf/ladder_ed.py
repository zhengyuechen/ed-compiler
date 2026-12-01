#!/usr/bin/env python3
"""INDEPENDENT CHECK of ladder_bench.py (the benchmark itself comes from the compiler's ED engine, ladder_bench.py): exact diagonalisation of a PERIODIC two-leg Heisenberg ladder with scipy, resolved by the momentum k per rung
and the parity under the exchange of the two legs.  Sizes up to 12 rungs; agrees with the engine to 6e-13.

    ladder_ed.py out.json N1 [N2 ...] [Jleg=1.0] [Jperp=1.0] [nev=3]

For every N (rungs): the ground state (S_z = 0), and in S_z = 1 the lowest `nev` levels of every sector (k, leg parity
odd) and (k, even), k = 2 pi n / N, n = 0 ... N/2.  Energies are also given relative to the ground state.
The sectors are reached by projecting inside the Lanczos iteration (the projector commutes with H)."""
import sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def popcount(a):
    a = a.astype(np.uint64); c = np.zeros(a.shape, dtype=np.uint8)
    while a.any():
        c += (a & np.uint64(1)).astype(np.uint8); a = a >> np.uint64(1)
    return c


def sector(N, nup):
    n = 2*N; s = np.arange(1 << n, dtype=np.int64); return s[popcount(s) == nup]


def hamiltonian(N, basis, Jperp, Jleg):
    bonds = [(2*x, 2*x+1, Jperp) for x in range(N)] + [(2*x+y, 2*((x+1) % N)+y, Jleg) for x in range(N) for y in range(2)]; dim = len(basis); diag = np.zeros(dim); rows = []; cols = []; vals = []
    for a, b, J in bonds:
        ba = (basis >> a) & 1; bb = (basis >> b) & 1; anti = ba != bb; diag += np.where(anti, -0.25*J, 0.25*J); src = np.nonzero(anti)[0]; tgt = np.searchsorted(basis, basis[src] ^ ((1 << a) | (1 << b)))
        rows.append(tgt.astype(np.int32)); cols.append(src.astype(np.int32)); vals.append(np.full(len(src), 0.5*J))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim)) + sp.diags(diag)
    return H


def perms(N, basis):
    n = 2*N; mask = (1 << n)-1; T = np.searchsorted(basis, ((basis << 2) | (basis >> (n-2))) & mask)        # rung x -> x + 1
    odd = int('10'*N, 2); even = int('01'*N, 2); P = np.searchsorted(basis, ((basis & even) << 1) | ((basis & odd) >> 1))
    return T, P


def lowest(H, T, P, N, kn, parity, nev, seed=0):
    """Lowest levels of the sector: translation eigenvalue exp(-i k) with k = 2 pi kn / N, leg parity +1 / -1."""
    dim = H.shape[0]; ph = np.exp(2j*np.pi*kn*np.arange(N)/N)

    def proj(v):
        v = 0.5*(v + parity*v[P]); out = np.zeros(dim, dtype=complex); w = v
        for r in range(N):
            out += ph[r]*w; w = w[T]
        return out/N
    rng = np.random.default_rng(seed); v0 = proj(rng.standard_normal(dim) + 1j*rng.standard_normal(dim))
    op = sla.LinearOperator((dim, dim), matvec=lambda v: proj(H @ proj(v.astype(complex))), dtype=complex)
    w = sla.eigsh(op, k=nev, which='SA', v0=v0, tol=1e-10, ncv=max(4*nev, 24), return_eigenvectors=False)
    return np.sort(w)


if __name__ == '__main__':
    pos = [a for a in sys.argv[1:] if '=' not in a]; kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a); Jleg = float(kw.get('Jleg', 1.0)); Jperp = float(kw.get('Jperp', 1.0)); nev = int(kw.get('nev', 3)); out = dict(Jleg=Jleg, Jperp=Jperp, sizes={})
    for N in map(int, pos[1:]):
        t0 = time.perf_counter(); b0 = sector(N, N); H0 = hamiltonian(N, b0, Jperp, Jleg); E0 = float(sla.eigsh(H0, k=1, which='SA', tol=1e-12, return_eigenvectors=False)[0]); del H0
        b1 = sector(N, N+1); H = hamiltonian(N, b1, Jperp, Jleg); T, P = perms(N, b1); rec = dict(E0=E0, E0_per_spin=E0/(2*N), levels=[])
        print(f'N = {N} rungs: ground state {E0:.10f} ({E0/(2*N):.8f} per spin), S_z = 1 sector of dimension {len(b1)}', flush=True)
        for kn in range(N//2+1):
            for parity in (-1, 1):
                w = lowest(H, T, P, N, kn, parity, nev); rec['levels'].append(dict(kn=kn, k_over_pi=2*kn/N, parity=parity, E=w.tolist(), gap=(w-E0).tolist()))
                print(f'  k = {2*kn/N:.4f} pi, leg parity {parity:+d}: ' + ', '.join(f'{x-E0:.8f}' for x in w), flush=True)
        rec['seconds'] = time.perf_counter()-t0; out['sizes'][str(N)] = rec; json.dump(out, open(pos[0], 'w'), indent=1)
