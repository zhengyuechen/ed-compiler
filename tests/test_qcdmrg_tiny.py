#!/usr/bin/env python3
"""edc.qcdmrg (CPU reference engine) against references built only from the integrals.

Gate 1a, the MPO: contracted to the whole Fock space (K = 6-8 orbitals) and compared element by element with H built
by bit-string second quantization from eps, E_core and the listed (pr|qs) (same-spin terms included); the S^2 channels
against T- T+; [H_MPO, S^2] with S^2 = T- T+ + S_z(S_z+1) built the same way.  On the synthetic models (and on any
model whose H fails) every channel of every cut is also compared with its definition, so a wrong recurrence shows by
name.  Required: max |difference| < 1e-13.

Gate 1b, the DMRG: two-site DMRG from a random MPS on every tiny exported sector, with and without a lambda S^2
penalty in the (n, n) sectors, against dense ED of the same sector: |E_DMRG - E_ED| < 1e-8, |<H> - E_DMRG| < 1e-11
(<H> + lambda <S^2> with the penalty), |<S^2> - S(S+1)| < 1e-8, and the Delta k = 0 f occupation n_f(k) of the ground
state within 1e-8 when the ground state is not degenerate.  Also: the MPS of a few determinants on a permuted chain
against the dense <psi|H|psi>, and DMRG from that start.

    EDC_QCDMRG_DATA=<directory of tiny_*.npz> python tests/test_qcdmrg_tiny.py [--gate 1a|1b|all] [--json FILE]

Without EDC_QCDMRG_DATA only the synthetic models run (random eps, f, momenta on 2x2x1, 3x1x2 and 2x2x2 grids, one
orbital with f = 0, permuted chains).
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sps

from edc.qcdmrg.model import Model, load_npz, build_mpo
from edc.qcdmrg.engine import QCDMRG

POP = np.array([bin(i).count('1') for i in range(1 << 16)], dtype=np.int64)
TOL_A = 1e-13
SCHEDULE = [(16, 2, 1e-3), (64, 2, 1e-4), (256, 2, 1e-6), (256, 12, 0.0)]   # (M, sweeps, noise)
FAIL = []


def popcount(x):
    x = np.asarray(x, dtype=np.int64)
    return POP[x & 0xFFFF] + POP[(x >> 16) & 0xFFFF]


def check(name, value, tol):
    ok = bool(np.isfinite(value) and value < tol)
    print(f'  {"PASS" if ok else "FAIL"} {name}: {value:.3e} (< {tol:.0e})', flush=True)
    if not ok:
        FAIL.append((name, float(value)))
    return ok


# ------------------------------------------------------------------ bit-string second quantization
def apply_ops(bits, ops):
    """prod of ops (mode, dagger), the last one acting first, on every state of bits: (new bits, sign, valid)."""
    b = bits.copy(); sign = np.ones(len(bits)); ok = np.ones(len(bits), dtype=bool)
    for mode, dag in reversed(ops):
        occ = (b >> mode) & 1
        ok &= occ == (0 if dag else 1)
        sign *= 1 - 2*(popcount(b & ((1 << mode)-1)) & 1)
        b = b ^ (1 << mode)
    return b, sign, ok


class Fock:
    """Basis states as bit strings (mode 2 site + spin) in a given order, with the map back to their index."""

    def __init__(self, bits):
        self.bits = np.asarray(bits, dtype=np.int64)
        self.n = len(self.bits)
        self.sorted = np.argsort(self.bits); self.keys = self.bits[self.sorted]

    def index(self, b):
        i = np.searchsorted(self.keys, b)
        i = np.minimum(i, self.n-1)
        found = self.keys[i] == b
        return np.where(found, self.sorted[i], -1)

    def op(self, terms):
        """sum_t coef_t prod(ops_t) as a sparse matrix on this basis."""
        R, C, V = [], [], []
        cols = np.arange(self.n)
        for coef, ops in terms:
            nb, sg, ok = apply_ops(self.bits, ops)
            j = self.index(nb)
            ok &= j >= 0
            R.append(j[ok]); C.append(cols[ok]); V.append(coef*sg[ok])
        if not R:
            return sps.csr_matrix((self.n, self.n))
        return sps.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(self.n, self.n))


def mpo_basis(nsites):
    """Bit strings of the MPO's Kronecker index (site 0 most significant, local |0>, |u>, |d>, |ud>)."""
    idx = np.arange(4**nsites, dtype=np.int64); bits = np.zeros_like(idx)
    for p in range(nsites):
        s = (idx >> (2*(nsites-1-p))) & 3
        bits |= (s & 1) << (2*p) | ((s >> 1) & 1) << (2*p+1)
    return Fock(bits)


def ham_terms(model, pos, idx=None, val=None, sites=None):
    """H from eps, E_core and the (pr|qs) list, orbital o on mode 2 pos[o] + spin (orbitals restricted to `sites`)."""
    if idx is None:
        idx, val = model.g2e_coo()
    m = lambda o, s: 2*int(pos[o]) + s
    keep = (lambda o: True) if sites is None else (lambda o: pos[o] in sites)
    T = []
    for o in range(model.K):
        if keep(o):
            for s in (0, 1):
                T.append((model.eps[o], [(m(o, s), True), (m(o, s), False)]))
    for (p, r, q, s_), v in zip(idx, val):
        if not all(keep(x) for x in (p, r, q, s_)):
            continue
        for a in (0, 1):
            for b in (0, 1):
                T.append((0.5*v, [(m(p, a), True), (m(q, b), True), (m(s_, b), False), (m(r, a), False)]))
    return T


def spin_terms(K, pos=None, sites=None):
    pos = np.arange(K) if pos is None else pos
    sites = range(K) if sites is None else sites
    T = []
    for i in sites:
        for j in sites:                                               # T- T+ = sum c+_{id} c_{iu} c+_{ju} c_{jd}
            T.append((1.0, [(2*i+1, True), (2*i, False), (2*j, True), (2*j+1, False)]))
    return T


def sz_diag(fock):
    b = fock.bits
    nu = popcount(b & 0x55555555); nd = popcount(b & 0xAAAAAAAA)
    return 0.5*(nu-nd)


def maxabs(A):
    A = sps.csr_matrix(A); A.eliminate_zeros()
    return float(np.max(np.abs(A.data))) if A.nnz else 0.0


# ------------------------------------------------------------------ the MPO contracted to the whole Fock space
def contract(mpo, upto):
    """Channel operators of the cuts 1..upto as sparse matrices on the Kronecker basis of the first sites."""
    ops = [sps.csr_matrix(np.ones((1, 1)))]
    out = {}
    for p in range(upto):
        W = mpo.W[p]
        loc = {}
        for a, b, so, si, v in zip(W.a, W.b, W.so, W.si, W.val):
            loc.setdefault((int(a), int(b)), np.zeros((4, 4)))[so, si] += v
        new = [None]*W.nb
        for (a, b), w in loc.items():
            t = sps.kron(ops[a], sps.csr_matrix(w), format='csr')
            new[b] = t if new[b] is None else new[b] + t
        dim = 4**(p+1)
        ops = [x if x is not None else sps.csr_matrix((dim, dim)) for x in new]
        out[p+1] = ops
    return out


def channel_reference(model, order, c, fock, h=True):
    """The definition of every channel kind on the first c sites (odd channels times the parity of the block)."""
    mom = model.mom; Nc = mom.n
    sites = list(range(c)); pos = np.empty(model.K, dtype=np.int64); pos[order] = np.arange(model.K)
    kp = model.kp[order]; f = model.f[order]
    Pd = sps.diags(1.0-2.0*(popcount(fock.bits) & 1))
    F = {}; Fd = {}
    for k in range(Nc):
        for s in (0, 1):
            F[k, s] = fock.op([(f[p], [(2*p+s, False)]) for p in sites if kp[p] == k])
            Fd[k, s] = F[k, s].T.tocsr()
    D = {}
    for s in (0, 1):
        for t in (0, 1):
            for d in range(Nc):
                D[s, t, d] = sum((Fd[int(mom.add[k, d]), s] @ F[k, t] for k in range(Nc)), sps.csr_matrix(F[0, 0].shape))
    P = {}
    for Pm in range(Nc):
        P[Pm] = sum((Fd[ka, 0] @ Fd[int(mom.sub(Pm, ka)), 1] for ka in range(Nc)), sps.csr_matrix(F[0, 0].shape))
    A = {}
    for k in range(Nc):
        for s in (0, 1):
            A[k, s] = sum((D[1-s, 1-s, d] @ Fd[int(mom.sub(k, d)), s] for d in range(Nc)), sps.csr_matrix(F[0, 0].shape))
    ref = {}
    ref['I'] = lambda key: sps.identity(fock.n, format='csr')
    ref['F'] = lambda key: F[key[1], key[2]] @ Pd
    ref['Fd'] = lambda key: Fd[key[1], key[2]] @ Pd
    ref['D'] = lambda key: D[key[1], key[2], key[3]]
    ref['Pd'] = lambda key: P[key[1]]
    ref['P'] = lambda key: P[key[1]].T.tocsr()
    ref['A'] = lambda key: A[key[1], key[2]] @ Pd
    ref['Ad'] = lambda key: A[key[1], key[2]].T.tocsr() @ Pd
    ref['T+'] = lambda key: fock.op([(1.0, [(2*p, True), (2*p+1, False)]) for p in sites])
    ref['T-'] = lambda key: fock.op([(1.0, [(2*p+1, True), (2*p, False)]) for p in sites])
    if h:
        HL = fock.op(ham_terms(model, pos, sites=set(sites))) + model.ecore*sps.identity(fock.n)
        ref['H'] = lambda key: HL
    return ref


def gate_1a(name, model, order, idx=None, val=None, diagnose=False):
    print(f'Gate 1a: {name} (K = {model.K}, N_c = {model.mom.n}, order {np.asarray(order).tolist()})', flush=True)
    t0 = time.time()
    K = model.K
    pos = np.empty(K, dtype=np.int64); pos[order] = np.arange(K)
    fock = mpo_basis(K)
    Href = fock.op(ham_terms(model, pos, idx, val)) + model.ecore*sps.identity(fock.n)
    mpo = build_mpo(model, order, h=1.0)
    print(f'  D_W per cut: {mpo.DW}', flush=True)
    full = contract(mpo, K)
    Hm = full[K][0]
    ok = check(f'{name}: max|H_MPO - H_integrals|', maxabs(Hm - Href), TOL_A)
    # same-spin terms of the integral form sum to zero
    m = lambda o, s: 2*int(pos[o]) + s
    if idx is None:
        idx, val = model.g2e_coo()
    same = fock.op([(0.5*v, [(m(p, a), True), (m(q, a), True), (m(s_, a), False), (m(r, a), False)])
                    for (p, r, q, s_), v in zip(idx, val) for a in (0, 1)])
    check(f'{name}: max|same-spin part of the integral form|', maxabs(same), TOL_A)
    s2m = build_mpo(model, order, h=0.0, s2=1.0)
    S2 = contract(s2m, K)[K][0]
    TT = fock.op(spin_terms(K))
    check(f'{name}: max|(T- T+)_MPO - T- T+|', maxabs(S2 - TT), TOL_A)
    S2ref = TT + sps.diags(sz_diag(fock)*(sz_diag(fock)+1))
    check(f'{name}: max|[H_MPO, S^2]|', maxabs(Hm @ S2ref - S2ref @ Hm), TOL_A)
    check(f'{name}: max|H_MPO - H_MPO^T|', maxabs(Hm - Hm.T), TOL_A)
    pm = build_mpo(model, order, h=1.0, s2=0.37, s2_const=0.0)
    check(f'{name}: max|(H + 0.37 T- T+)_MPO - (H + 0.37 T- T+)|', maxabs(contract(pm, K)[K][0] - Href - 0.37*TT), TOL_A)
    if diagnose or not ok:
        worst = {}
        for c in range(1, K+1):
            fc = mpo_basis(c)
            ref = channel_reference(model, order, c, fc)
            for key, op in zip(mpo.keys[c], full[c]):
                e = maxabs(op - ref[key[0]](key))
                worst[key[0]] = max(worst.get(key[0], 0.0), e)
        for kind, e in sorted(worst.items()):
            check(f'{name}: channel {kind} (all cuts)', e, TOL_A)
    print(f'  ({time.time()-t0:.1f} s)', flush=True)


# ------------------------------------------------------------------ dense ED of one sector (orbital-index order)
def sector_basis(model, nu, nd, q):
    K, mom = model.K, model.mom
    bits = []
    for up in itertools.combinations(range(K), nu):
        for dn in itertools.combinations(range(K), nd):
            k = 0
            for o in up + dn:
                k = mom.add[k, model.kp[o]]
            if k == q:
                bits.append(sum(1 << (2*o) for o in up) + sum(1 << (2*o+1) for o in dn))
    return Fock(np.array(bits, dtype=np.int64))


def dense_sector(model, nu, nd, q, idx=None, val=None):
    fock = sector_basis(model, nu, nd, q)
    pos = np.arange(model.K)
    H = (fock.op(ham_terms(model, pos, idx, val)) + model.ecore*sps.identity(fock.n)).toarray()
    sz = 0.5*(nu-nd)
    S2 = fock.op(spin_terms(model.K)).toarray() + sz*(sz+1)*np.eye(fock.n)
    return fock, H, S2


def nf_dense(model, fock, v):
    K, Nc = model.K, model.mom.n
    nf = np.zeros((2, Nc))
    for s in (0, 1):
        for p in range(K):
            for q in range(K):
                if model.kp[p] != model.kp[q]:
                    continue
                g = fock.op([(1.0, [(2*p+s, True), (2*q+s, False)])])
                nf[s, model.kp[p]] += model.f[p]*model.f[q]*float(v @ (g @ v))
    return nf


def ground(H):
    w, V = np.linalg.eigh(H)
    return w, V


def dmrg_case(name, model, nu, nd, q, order=None, penalty=0.0, ref=None, seed=1, idx=None, val=None, results=None):
    t0 = time.time()
    fock, H, S2 = dense_sector(model, nu, nd, q, idx, val)
    Ht = H + penalty*S2
    w, V = np.linalg.eigh(Ht)
    E_ed = float(w[0])
    gap = float(w[1]-w[0]) if len(w) > 1 else np.inf
    v0 = V[:, 0]
    S2_ed = float(v0 @ S2 @ v0)
    S_ed = 0.5*(-1+np.sqrt(1+4*max(S2_ed, 0.0)))
    print(f'Gate 1b: {name} (n_up {nu}, n_down {nd}, q {q}, D = {fock.n}, penalty {penalty}, order '
          f'{"identity" if order is None else np.asarray(order).tolist()})', flush=True)
    if ref is not None:
        check(f'{name}: dense ED here vs exported ED (lowest {"S=0" if penalty else "level"})', abs(E_ed - ref), 1e-10)
    eng = QCDMRG(model, nu, nd, q, order=order, penalty=penalty, seed=seed)
    eng.init_random(M=4)
    E = eng.run(SCHEDULE, etol=1e-13)
    Eh = eng.energy(); s2 = eng.s2()
    gam, nf = eng.rdm1()
    print(f'  E_DMRG {E:.14f}  E_ED {E_ed:.14f}  <H> {Eh:.14f}  <S^2> {s2:.12f}  S_ED {S_ed:.6f}  gap {gap:.2e}  '
          f'max bond dim {max(int(b.dims.sum()) for b in eng.bonds)}  sweeps {len(eng.log)}', flush=True)
    if not check(f'{name}: |E_DMRG - E_ED|', abs(E - E_ed), 1e-8):
        for row in eng.log:
            print(f"    M={row['M']} noise={row['noise']:.0e} E={row['E']:.14f} disc={row['disc']:.1e} D={row['D']} "
                  f"Davidson max residual {row['res']:.1e} max iterations {row['its']}")
        if order is None:
            heff_check(name, eng, fock, Ht, w, V)
    check(f'{name}: |<H> + lambda <S^2> - E_DMRG|', abs(Eh + penalty*s2 - E), 1e-11)
    if penalty:
        check(f'{name}: |<H> - E_ED(S=0)|', abs(Eh - E_ed), 1e-8)
    if gap > 1e-6:
        check(f'{name}: |<S^2> - S(S+1)|', abs(s2 - S2_ed), 1e-8)
        nref = nf_dense(model, fock, v0)
        check(f'{name}: max|n_f(k) - n_f,ED(k)|', float(np.max(np.abs(nf - nref))), 1e-8)
    else:
        print(f'  (ground level degenerate within {gap:.1e}: <S^2> and n_f(k) not compared)', flush=True)
    if results is not None:
        results.append(dict(case=name, n_up=nu, n_down=nd, q=q, D=fock.n, penalty=penalty, E_dmrg=E, E_ed=E_ed, H=Eh,
                            S2=s2, gap=gap, sweeps=len(eng.log), seconds=time.time()-t0))
    print(f'  ({time.time()-t0:.1f} s)', flush=True)
    return eng


def mps_right_vectors(eng, fock, c0):
    """For every basis state (identity chain): its label index at cut c0 and the vector B_c0 ... B_{K-1} of its sites
    (None where a block is missing)."""
    K, sp = eng.K, eng.space
    out = []
    for b in fock.bits:
        s = [int((b >> (2*p)) & 1) + 2*int((b >> (2*p+1)) & 1) for p in range(K)]
        labs = [sp.code(0, 0, 0)]
        nu = nd = k = 0
        for p in range(K):
            q = sp.sq[p][s[p]]; nu += q[0]; nd += q[1]; k = int(sp.mom.add[k, q[2]])
            labs.append(int(sp.code(nu, nd, k)))
        v = np.ones(1)
        ok = True
        for p in range(K-1, c0-1, -1):
            li = int(eng.bonds[p].table[labs[p]]); ri = int(eng.bonds[p+1].table[labs[p+1]])
            if li < 0 or ri < 0 or eng.lays[p].off[li*4+s[p]] < 0:
                ok = False; break
            dl, dr = eng.bonds[p].dims[li], eng.bonds[p+1].dims[ri]
            o = eng.lays[p].off[li*4+s[p]]
            v = eng.T[p][o:o+dl*dr].reshape(dl, dr) @ v
        out.append((s, int(eng.bonds[c0].table[labs[c0]]) if ok else -1, v if ok else None))
    return out


def heff_check(name, eng, fock, H, w, V):
    """Diagnostics at the final center (sites 0, 1): the effective Hamiltonian against P^T H P of the dense sector,
    its diagonal against the preconditioner, its lowest eigenvalue, and the bond dimensions against the Schmidt ranks of
    the exact ground state."""
    th, x = eng._theta(0)
    L0 = eng._left0(); R2 = eng.R[2]
    apply, diag = eng._operator(0, th, L0, R2)
    n = th.size
    Hd = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n); e[i] = 1.0; Hd[:, i] = apply(e)
    P = np.zeros((fock.n, n))
    for row, (s, ri, v) in enumerate(mps_right_vectors(eng, fock, 2)):
        if ri < 0:
            continue
        t = (0*16 + 4*s[0] + s[1])
        if th.off[t] < 0 or th.right[t] != ri:
            continue
        P[row, th.off[t]:th.off[t]+len(v)] = v
    print(f'    diag: theta size {n}, |P^T P - 1| {np.max(np.abs(P.T @ P - np.eye(n))):.1e}, '
          f'|H_eff - H_eff^T| {np.max(np.abs(Hd - Hd.T)):.1e}, |H_eff - P^T H P| {np.max(np.abs(Hd - P.T @ H @ P)):.1e}, '
          f'|preconditioner - diag H_eff| {np.max(np.abs(diag - np.diag(Hd))):.1e}', flush=True)
    print(f'    diag: lowest of H_eff {np.linalg.eigvalsh(0.5*(Hd+Hd.T))[0]:.14f}, of P^T H P '
          f'{np.linalg.eigvalsh(P.T @ H @ P)[0]:.14f}, exact {w[0]:.14f}, |P P^T psi_ED| {np.linalg.norm(P.T @ V[:, 0]):.12f}')
    print(f'    diag: bond dimensions {[int(b.dims.sum()) for b in eng.bonds]}', flush=True)


def determinant_case(name, model, nu, nd, q, order, seed=3, idx=None, val=None):
    """MPS of a few determinants (permuted chain) against the dense <psi|H|psi>; then DMRG from it."""
    fock, H, S2 = dense_sector(model, nu, nd, q, idx, val)
    rng = np.random.default_rng(seed)
    pick = rng.choice(fock.n, size=min(3, fock.n), replace=False)
    c = rng.standard_normal(len(pick))
    dets = []
    for i in pick:
        b = int(fock.bits[i])
        dets.append(([o for o in range(model.K) if (b >> (2*o)) & 1], [o for o in range(model.K) if (b >> (2*o+1)) & 1]))
    psi = np.zeros(fock.n); psi[pick] = c; psi /= np.linalg.norm(psi)
    eng = QCDMRG(model, nu, nd, q, order=order, seed=seed)
    eng.init_determinants(dets, c)
    print(f'Gate 1b: {name} determinants {dets} on the chain {np.asarray(order).tolist()}', flush=True)
    check(f'{name}: |<psi|H|psi>_MPS - dense|', abs(eng.energy() - float(psi @ H @ psi)), 1e-12)
    check(f'{name}: |<psi|S^2|psi>_MPS - dense|', abs(eng.s2() - float(psi @ S2 @ psi)), 1e-12)
    eng.init_determinants(dets, c, mix=1e-3, M=2)
    E = eng.run(SCHEDULE, etol=1e-13)
    check(f'{name}: DMRG from determinants, |E - E_ED|', abs(E - float(np.linalg.eigvalsh(H)[0])), 1e-8)


def synthetic(seed, shape, K):
    rng = np.random.default_rng(seed)
    Nc = int(np.prod(shape))
    kp = rng.integers(0, Nc, size=K)
    f = rng.uniform(0.3, 1.0, size=K); f[rng.integers(K)] = 0.0
    eps = rng.uniform(-1.0, 1.0, size=K)
    return Model(eps, f, kp, shape, U=2.0, cells=Nc, ecore=-0.7)


def any_sector(model, nu, nd, seed):
    rng = np.random.default_rng(seed)
    up = rng.choice(model.K, nu, replace=False); dn = rng.choice(model.K, nd, replace=False)
    k = 0
    for o in list(up) + list(dn):
        k = model.mom.add[k, model.kp[o]]
    return int(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', default='all', choices=['1a', '1b', 'all'])
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    data = os.environ.get('EDC_QCDMRG_DATA')
    files = sorted(glob.glob(os.path.join(data, 'tiny_*.npz'))) if data else []
    if data and not files:
        print(f'no tiny_*.npz in {data}'); return 1
    t0 = time.time()
    syn = [('synthetic 2x2x1 K=6', synthetic(11, (2, 2, 1), 6), np.random.default_rng(5).permutation(6)),
           ('synthetic 3x1x2 K=7', synthetic(12, (3, 1, 2), 7), np.arange(7)),
           ('synthetic 2x2x2 K=8', synthetic(13, (2, 2, 2), 8), np.random.default_rng(6).permutation(8))]
    models = {}
    for fn in files:
        model, sector, z = load_npz(fn)
        stem = os.path.basename(fn).rsplit('_up', 1)[0]
        models.setdefault(stem, (model, z['g2e_coo_idx'].astype(np.int64), z['g2e_coo_val']))
    results = []
    if a.gate in ('1a', 'all'):
        for name, model, order in syn:
            gate_1a(name, model, order, diagnose=True)
        for stem, (model, idx, val) in models.items():
            gate_1a(stem, model, np.arange(model.K), idx, val)
            gate_1a(stem + ' (permuted chain)', model, np.random.default_rng(7).permutation(model.K), idx, val)
    if a.gate in ('1b', 'all'):
        for i, (name, model, order) in enumerate(syn[:2]):
            q = any_sector(model, 2, 2, i)
            dmrg_case(name, model, 2, 2, q, order=order, results=results)
            dmrg_case(name + ' S=0 penalty', model, 2, 2, q, order=order, penalty=0.5, results=results)
            dmrg_case(name, model, 3, 1, any_sector(model, 3, 1, i), order=order, results=results)
            determinant_case(name, model, 2, 2, q, order)
        for fn in files:
            model, sector, z = load_npz(fn)
            nu, nd, q = sector['n_up'], sector['n_down'], sector['q']
            idx, val = z['g2e_coo_idx'].astype(np.int64), z['g2e_coo_val']
            e = np.asarray(z['ed_energies'], dtype=np.float64); S = np.asarray(z['ed_S'], dtype=np.float64)
            name = os.path.basename(fn)[:-4]
            dmrg_case(name, model, nu, nd, q, ref=float(e.min()), idx=idx, val=val, results=results)
            if nu == nd:
                dmrg_case(name + ' S=0 penalty', model, nu, nd, q, penalty=0.5, ref=float(e[np.isclose(S, 0.0)].min()),
                          idx=idx, val=val, results=results)
        for stem, (model, idx, val) in list(models.items())[:2]:
            fn = [f for f in files if os.path.basename(f).startswith(stem)][0]
            _, sector, _ = load_npz(fn)
            determinant_case(stem, model, sector['n_up'], sector['n_down'], sector['q'],
                             np.random.default_rng(8).permutation(model.K), idx=idx, val=val)
    print(f'\n{len(FAIL)} failures, {time.time()-t0:.1f} s')
    for n, v in FAIL:
        print('  FAIL', n, v)
    if a.json:
        json.dump(dict(failures=FAIL, dmrg=results, seconds=time.time()-t0), open(a.json, 'w'), indent=1)
    print('test_qcdmrg_tiny: ' + ('all checks passed' if not FAIL else 'FAILED'))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
