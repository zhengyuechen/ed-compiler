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
against the dense <psi|H|psi>, and DMRG from that start.  The first sweeps use White's correction (alpha > 0); no floor.

Gate 1c, getting unstuck: the floor (one state per label) off, DMRG from the single determinant of lowest diagonal
energy, with White's correction alpha = 1e-3 -> 1e-5 -> 0.  (A) M below the number of labels N_sec first (M = N_sec/2,
then the full M): the full-M energy within 1e-12 of dense ED, the small-M energy not below ED; (B) the full M (the
Schmidt capacity, so no truncation) from the start, within 1e-12.  A random start at the small M is reported next to
(A) (multi-start check).  Negative control, reported and not gated: path (A) with alpha = 0 throughout (floor off too);
plain two-site DMRG is expected to stay above ED at the full M (by > 1e-8 in milestone 1).  White's Delta rho of the C kernel against a dense numpy contraction of the same environments
and site tensors, at every split position and both sides: max difference < 1e-13 of max |Delta rho|.

Gate fold, the Hermitian folding law of the environments (milestone 2b stores half the channels): for every channel a
of every cut with adj(a) also at that cut, L[adj(a)](l, l') = eta_a L[a](l', l)^T and the same for R, eta = -1 for the
odd channels (F, Fd, A, Ad), +1 else; on the 13 Gate 1a models (random MPS, penalty 0 and 0.3): max difference < 1e-14
of max |L|.  Channels whose adjoint is not at the same cut are counted.

Gate 2b0, kept environments and selected-CI starts: (R) the same sweeps with the right environments kept between run()
calls and with them rebuilt at every call (invalidate()), alpha > 0 and alpha = 0, a penalty change in between (it
must drop them): every sweep energy, discarded weight and final site tensor within 1e-14; a change of the MPS by hand
without invalidate() must be refused.  (S) the dense ground state of a tiny sector as a list of determinants
(init_sci, batches smaller than the list): on the identity chain the MPS vector equals it within 1e-12; on a permuted
chain with the up-then-down sign convention <H> and <S^2> equal the dense values within 1e-12; the batched build equals
the one-batch build; a compression below the exact bond dimension stays variational.

    EDC_QCDMRG_DATA=<directory of tiny_*.npz> python tests/test_qcdmrg_tiny.py [--gate 1a|1b|1c|fold|2b0|extrap|all] [--json FILE]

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

from edc.qcdmrg.model import Model, load_npz, build_mpo, adjoint, ODD
from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg.bond import SplitLayout, EnvLayout, excl, group_offsets

POP = np.array([bin(i).count('1') for i in range(1 << 16)], dtype=np.int64)
TOL_A = 1e-13
SCHEDULE = [(64, 2, 1e-4), (256, 2, 1e-6), (256, 12, 0.0)]   # (M, sweeps, alpha of White's correction)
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
        print_log(eng)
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


def print_log(eng, indent='    '):
    for row in eng.log:
        top = row['eta_top'][0] if row['eta_top'] else None
        print(f"{indent}M={row['M']} alpha={row['alpha']:.0e} E={row['E']:.14f} disc={row['disc']:.1e} D={row['D']} "
              f"res {row['res']:.1e} its {row['its']} eta_max {row['eta_max']:.1e} (cut {row['eta_cut']}"
              f"{', top ' + str(top) if top else ''}) N_act {max(row['n_act'])} floor {row['floor_hits']}", flush=True)


def lowest_determinant(model, fock, H):
    i = int(np.argmin(np.diag(H)))
    b = int(fock.bits[i])
    return ([o for o in range(model.K) if (b >> (2*o)) & 1], [o for o in range(model.K) if (b >> (2*o+1)) & 1])


def pert_dense(eng, p, to_right, env):
    """White's Delta rho at the split (p, p+1) from the C kernel and from a dense numpy contraction of the same
    environment, site tensors and theta (rho = Psi Psi^T per middle label, O_b assembled block by block)."""
    th, x = eng._theta(p)
    x = x/np.linalg.norm(x)
    mid = eng.space.full(p+1)
    sl = SplitLayout(th, mid)
    A = eng._pack(th, x, sl); Psi = A.copy()
    U, S, VT = np.zeros(sl.usize), np.zeros(sl.ssize), np.zeros(sl.vsize)
    eng._svd(sl.rows[sl.present], sl.cols[sl.present], sl.aoff, A, sl.uoff, U, sl.soff, S, sl.voff, VT)
    phioff, phik, phi = eng._phi(sl, U, S, VT, to_right)
    outs, doff, D, tr = eng._delta_rho(p, th, sl, phioff, phik, phi, env, to_right)
    if to_right:
        bond, bmid, W = th.bl, sl.mrow, eng.mpo.W[p]
        ech, cch = W.a, W.b
    else:
        bond, bmid, W = th.br, sl.mcol, eng.mpo.W[p+1]
        ech, cch = W.b, W.a
    dims, nl = bond.dims, bond.n
    goff, N = excl(np.repeat(dims, 4))
    idx = {}
    for f in range(4*nl):
        if bmid[f] >= 0:
            idx.setdefault(int(bmid[f]), []).append(goff[f] + np.arange(dims[f // 4]))
    idx = {q: np.concatenate(v) for q, v in idx.items()}
    rho = np.zeros((N, N))
    for z, q in enumerate(sl.present):
        r, c = sl.rows[q], sl.cols[q]
        P = Psi[sl.aoff[z]:sl.aoff[z]+r*c].reshape(r, c)
        rho[np.ix_(idx[q], idx[q])] = P @ P.T if to_right else P.T @ P
    chw = eng._channel_weights(p+1)
    O = {}
    for e in range(len(W.val)):
        a, b = int(ech[e]), int(cch[e])
        if chw[b] == 0.0:
            continue
        so, si, v = int(W.so[e]), int(W.si[e]), float(W.val[e])
        Ob = O.setdefault(b, np.zeros((N, N)))
        for l in range(nl):
            off = env.lay.off[a*nl + l]
            if off < 0:
                continue
            lp = int(env.lay.bra[a*nl + l])
            blk = env.data[off:off+dims[lp]*dims[l]].reshape(dims[lp], dims[l])
            Ob[goff[lp*4+so]:goff[lp*4+so]+dims[lp], goff[l*4+si]:goff[l*4+si]+dims[l]] += v*blk
    Dfull = np.zeros((N, N))
    for b, Ob in O.items():
        Dfull += chw[b]*(Ob @ rho @ Ob.T)
    scale = max(float(np.max(np.abs(Dfull))), 1e-300)
    err = 0.0
    for z, q in enumerate(outs):
        n = len(idx[int(q)])
        err = max(err, float(np.max(np.abs(D[doff[z]:doff[z]+n*n].reshape(n, n) - Dfull[np.ix_(idx[int(q)], idx[int(q)])]))))
    outside = np.ones(N, dtype=bool)
    for v in idx.values():
        outside[v] = False
    leak = float(np.max(np.abs(Dfull[outside]))) if outside.any() else 0.0
    present = np.zeros(mid.n, dtype=bool); present[sl.present] = True
    opened = int(np.sum((~present[outs]) & (tr > 1e-14*max(float(tr.sum()), 1e-300))))
    return err/scale, leak/scale, opened, len(outs)


def gate_1c_case(name, model, nu, nd, q, penalty=0.0, order=None, idx=None, val=None, results=None, stuck=False):
    t0 = time.time()
    fock, H, S2 = dense_sector(model, nu, nd, q, idx, val)
    Ht = H + penalty*S2
    w = np.linalg.eigvalsh(Ht)
    E_ed = float(w[0])
    det = lowest_determinant(model, fock, Ht)
    probe = QCDMRG(model, nu, nd, q, order=order, penalty=penalty)
    nsec = max(len(a) for a in probe.space.allowed)
    mfull = int(max(c.sum() for c in probe.space.cap))
    msmall = max(2, nsec // 2)
    print(f'Gate 1c: {name} (n_up {nu}, n_down {nd}, q {q}, D = {fock.n}, penalty {penalty}{", stuck in milestone 1" if stuck else ""}): '
          f'N_sec {nsec}, M small {msmall}, M full {mfull}, start {det}', flush=True)
    small = [(msmall, 3, 1e-3), (msmall, 3, 1e-5), (msmall, 4, 0.0)]
    # (A) small M, then the full M
    eng = QCDMRG(model, nu, nd, q, order=order, penalty=penalty, seed=1, eta=True)   # eta_small is recorded
    eng.init_determinants([det])
    E_small = eng.run(small, etol=1e-13)
    disc_small = eng.log[-1]['disc']; eta_small = eng.log[-1]['eta_max']
    check(f'{name}: small M not below ED (E_small - E_ED > -1e-12)', max(0.0, E_ed - E_small), 1e-12)
    E_a = eng.run([(mfull, 2, 1e-5), (mfull, 12, 0.0)], etol=1e-14)
    print(f'  (A) E_small {E_small:.14f} (disc {disc_small:.1e}, eta_max {eta_small:.1e})  E {E_a:.14f}  E_ED {E_ed:.14f}', flush=True)
    check(f'{name}: (A) M = N_sec/2 then full M, |E - E_ED|', abs(E_a - E_ed), 1e-12)
    print_log(eng)
    Eh, s2 = eng.energy(), eng.s2()
    check(f'{name}: (A) |<H> + lambda <S^2> - E|', abs(Eh + penalty*s2 - E_a), 1e-11)
    check(f'{name}: (A) floor never acted', float(sum(r['floor_hits'] for r in eng.log)), 0.5)
    # White's Delta rho: C kernel against the dense contraction, every split position, both sides
    L = [eng._left0()]
    for p in range(eng.K-1):
        L.append(eng.grow_left(L[-1], p))
    errs, leaks, opened = [], [], 0
    for p in range(eng.K-1):
        for to_right in (True, False):
            e, lk, op, _ = pert_dense(eng, p, to_right, L[p] if to_right else eng.R[p+2])
            errs.append(e); leaks.append(lk); opened += op
    check(f'{name}: Delta rho, C kernel vs dense (relative)', max(errs), 1e-13)
    print(f'  Delta rho: {2*(eng.K-1)} splits, largest weight outside the allowed labels {max(leaks):.1e} (relative), '
          f'labels with weight that theta does not reach: {opened}', flush=True)
    # (B) the full M from the start
    eng_b = QCDMRG(model, nu, nd, q, order=order, penalty=penalty, seed=2)
    eng_b.init_determinants([det])
    E_b = eng_b.run([(mfull, 2, 1e-3), (mfull, 2, 1e-5), (mfull, 12, 0.0)], etol=1e-14)
    if not check(f'{name}: (B) full M from the determinant, |E - E_ED|', abs(E_b - E_ed), 1e-12):
        print_log(eng_b)
    check(f'{name}: (B) floor never acted', float(sum(r['floor_hits'] for r in eng_b.log)), 0.5)
    # multi-start at the small M
    eng_c = QCDMRG(model, nu, nd, q, order=order, penalty=penalty, seed=3)
    eng_c.init_random(M=4)
    E_c = eng_c.run(small, etol=1e-13)
    print(f'  multi-start at M = {msmall}: determinant {E_small:.14f}, random {E_c:.14f}, |difference| '
          f'{abs(E_small - E_c):.1e}, discarded weight {disc_small:.1e} / {eng_c.log[-1]["disc"]:.1e}', flush=True)
    # negative control: path (A) without White's correction
    eng_n = QCDMRG(model, nu, nd, q, order=order, penalty=penalty, seed=1)
    eng_n.init_determinants([det])
    eng_n.run([(msmall, 10, 0.0)], etol=1e-13)
    E_n = eng_n.run([(mfull, 14, 0.0)], etol=1e-14)
    print(f'  negative control (alpha = 0, no floor, M = {msmall} then {mfull}): E - E_ED = {E_n - E_ed:.3e} '
          f'({"stuck" if E_n - E_ed > 1e-8 else "not stuck"}), max bond {max(int(b.dims.sum()) for b in eng_n.bonds)}',
          flush=True)
    if results is not None:
        results.append(dict(case=name, n_up=nu, n_down=nd, q=q, D=fock.n, penalty=penalty, stuck_m1=stuck, n_sec=nsec,
                            E_negative_control=E_n,
                            m_small=msmall, m_full=mfull, E_ed=E_ed, E_small=E_small, disc_small=disc_small,
                            eta_small=eta_small, E_a=E_a, E_b=E_b, E_random_small=E_c, dr_err=max(errs),
                            dr_leak=max(leaks), opened=opened, sweeps_a=len(eng.log), sweeps_b=len(eng_b.log),
                            log_a=eng.log, seconds=time.time()-t0))
    print(f'  ({time.time()-t0:.1f} s)', flush=True)


def gate_fold(name, model, nu, nd, q, order, penalty):
    """L[adj(a)](l, l') = eta_a L[a](l', l)^T and the same for R, on a random MPS."""
    eng = QCDMRG(model, nu, nd, q, order=order, penalty=penalty, seed=5)
    eng.init_random(M=4)
    K, mpo = eng.K, eng.mpo
    L = [eng._left0()]
    for p in range(K):
        L.append(eng.grow_left(L[-1], p))
    eng._build_right()
    envs = [('L', c, L[c]) for c in range(K+1)] + [('R', c, eng.R[c]) for c in range(1, K+1)]
    err, scale, unpaired, pairs = 0.0, 0.0, 0, 0
    for side, c, env in envs:
        keys = mpo.keys[c]; index = {k: i for i, k in enumerate(keys)}
        dims, n = env.lay.bond.dims, env.lay.bond.n
        scale = max(scale, float(np.max(np.abs(env.data))) if env.data.size else 0.0)
        for a, key in enumerate(keys):
            adj = adjoint(key, model.mom)
            if adj not in index:
                unpaired += 1
                continue
            b = index[adj]; eta = -1.0 if key[0] in ODD else 1.0
            pairs += 1
            for l in range(n):
                off = env.lay.off[a*n + l]
                if off < 0:
                    continue
                lp = int(env.lay.bra[a*n + l])
                X = env.data[off:off+dims[lp]*dims[l]].reshape(dims[lp], dims[l])
                off2 = env.lay.off[b*n + lp]
                if off2 < 0 or int(env.lay.bra[b*n + lp]) != l:
                    err = max(err, float(np.max(np.abs(X))))
                    continue
                Y = env.data[off2:off2+dims[l]*dims[lp]].reshape(dims[l], dims[lp])
                err = max(err, float(np.max(np.abs(Y - eta*X.T))))
    check(f'{name} (penalty {penalty}): fold law L/R[adj(a)] = eta L/R[a]^T (relative)', err/max(scale, 1e-300), 1e-14)
    print(f'  {pairs} channel-cut pairs checked, {unpaired} channels without their adjoint at the same cut', flush=True)
    return unpaired


def gate_tables(name, model, nu, nd, q, order):
    """The C index tables against the numpy ones they replaced: EnvLayout (bra, inv, off), group_offsets, the block orders
    of the GPU stacks and growth, and the Hermitian folding pairs, on random label subsets and dimensions."""
    from edc.qcdmrg.gpu import block_order
    from edc.qcdmrg.engine import library
    eng = QCDMRG(model, nu, nd, q, order=order, seed=5)
    sp, rng, bad = eng.space, np.random.default_rng(9), 0
    for c in range(eng.K+1):
        codes = sp.allowed[c]
        for trial in range(3):
            keep = rng.random(len(codes)) < (1.0 if trial == 0 else 0.7)
            if not keep.any():
                keep[0] = True
            bond = sp.bond(codes[keep], rng.integers(1, 40, size=int(keep.sum())))
            qc = eng.mpo.q[c]
            lay = EnvLayout(bond, qc)
            bra = bond.shift(qc, +1); ok = bra >= 0
            off, size = excl(np.where(ok, bond.dims[np.maximum(bra, 0)]*bond.dims[None, :], 0)); off[~ok.ravel()] = -1
            bad += int(lay.size != size) + int(np.any(lay.off != off)) + int(np.any(lay.bra != np.where(ok, bra, -1).ravel()))
            bad += int(np.any(lay.inv != bond.shift(qc, -1).ravel()))
            n, nch = bond.n, len(qc)
            idx = np.nonzero(off >= 0)[0]; ch, x, y = idx // n, idx % n, lay.bra[idx].astype(np.int64)
            refs = [idx[np.lexsort((ch, y, x))], idx[np.lexsort((ch, x, y))], idx[np.lexsort((x,))]]
            mask = rng.random(nch) < 0.5
            for mode in range(3):
                bad += int(not np.array_equal(block_order(lay, mode), refs[mode]))
                bad += int(not np.array_equal(block_order(lay, mode, mask), refs[mode][mask[refs[mode] // n]]))
            # folding pairs, with a random channel pairing
            adj = rng.permutation(nch).astype(np.int64); adj[rng.random(nch) < 0.2] = -1
            comp = rng.random(nch) < 0.5
            blk = refs[0]; a, xx = blk // n, blk % n
            sel = ~comp[a] & (adj[a] >= 0); b_, a_, x_ = blk[sel], a[sel], xx[sel]
            y_ = lay.bra[b_].astype(np.int64); part = adj[a_]*n + y_
            ok2 = (lay.off[part] >= 0) & (lay.bra[part] == x_)
            ref = [b_[ok2], a_[ok2], x_[ok2], y_[ok2], part[ok2]]
            o = [np.empty(max(len(blk), 1), dtype=np.int64) for _ in range(5)]
            m = library().fold_pairs(len(blk), np.ascontiguousarray(blk).ctypes.data, n, comp.astype(np.uint8).ctypes.data,
                                     adj.ctypes.data, lay.bra.ctypes.data, lay.off.ctypes.data, *[z.ctypes.data for z in o])
            bad += int(m != len(ref[0])) + sum(int(not np.array_equal(z[:m], r)) for z, r in zip(o, ref))
    # group_offsets against the bincount / stable argsort version
    for trial in range(20):
        nk = int(rng.integers(1, 50)); m = int(rng.integers(0, 500))
        keys = rng.integers(-1, nk, size=m); sizes = rng.integers(0, 30, size=m)
        ok = keys >= 0
        tot = np.bincount(keys[ok], weights=sizes[ok], minlength=nk).astype(np.int64)
        start, _ = excl(tot); i = np.nonzero(ok)[0]; i = i[np.argsort(keys[i], kind='stable')]
        cs, _ = excl(sizes[i]); within = np.full(m, -1, dtype=np.int64); within[i] = cs - start[keys[i]]
        w, t = group_offsets(keys, sizes, nk)
        bad += int(not np.array_equal(w, within)) + int(not np.array_equal(t, tot))
    check(f'{name}: C index tables differing from the numpy ones', bad, 0.5)


def mps_side_vectors(eng, fock, c, side):
    """For every basis state (identity chain): its label index at cut c, the key of its sites on that side of the cut
    and the vector of those sites (left: T_0 ... T_{c-1}, a row; right: T_c ... T_{K-1}, a column); index -1 where a
    block is missing."""
    K, sp = eng.K, eng.space
    out = []
    for b in fock.bits:
        s = [int((b >> (2*p)) & 1) + 2*int((b >> (2*p+1)) & 1) for p in range(K)]
        labs = [sp.code(0, 0, 0)]
        nu = nd = k = 0
        for p in range(K):
            q = sp.sq[p][s[p]]; nu += q[0]; nd += q[1]; k = int(sp.mom.add[k, q[2]])
            labs.append(int(sp.code(nu, nd, k)))
        sites = range(c) if side == 'L' else range(K-1, c-1, -1)
        v = np.ones(1); ok = True
        for p in sites:
            li = int(eng.bonds[p].table[labs[p]]); ri = int(eng.bonds[p+1].table[labs[p+1]])
            if li < 0 or ri < 0 or eng.lays[p].off[li*4+s[p]] < 0:
                ok = False; break
            dl, dr = eng.bonds[p].dims[li], eng.bonds[p+1].dims[ri]
            o = eng.lays[p].off[li*4+s[p]]
            blk = eng.T[p][o:o+dl*dr].reshape(dl, dr)
            v = v @ blk if side == 'L' else blk @ v
        key = tuple(s[:c]) if side == 'L' else tuple(s[c:])
        out.append((int(eng.bonds[c].table[labs[c]]) if ok else -1, key, v if ok else None))
    return out


def side_projector(eng, fock, c, side):
    """The projector (dense, on the sector) onto (states of the MPS on that side of cut c) x (anything on the other)."""
    vec = mps_side_vectors(eng, fock, c, side)
    P = np.zeros((fock.n, fock.n))
    groups = {}
    for i, (l, key, v) in enumerate(vec):
        if l >= 0:
            other = tuple(int((fock.bits[i] >> (2*p)) & 3) for p in (range(c, eng.K) if side == 'L' else range(c)))
            groups.setdefault((l, other), []).append((i, v))
    for (l, other), items in groups.items():
        idx = [i for i, _ in items]
        U = np.array([v for _, v in items])                           # (configurations) x d_l
        u, sv, _ = np.linalg.svd(U, full_matrices=False)
        Q = u[:, sv > 1e-12*max(sv.max(), 1e-300)] if len(sv) else u[:, :0]
        P[np.ix_(idx, idx)] += Q @ Q.T
    return P


def gate_var(name, model, nu, nd, q, M, idx=None, val=None, penalty=0.0, seed=4):
    """Delta_1 and Delta_2 of a truncated MPS against the dense projector formulas
    Delta_2 = sum_p |(P^L_p - P^L_{p+1})(P^R_{p+2} - P^R_{p+1}) Z|^2, Delta_1 = sum_p |(P^L_p - P^L_{p+1}) P^R_{p+1} Z|^2 +
    |P^L_{K-1} Z|^2, Z = (H - E) psi, P^L_c / P^R_c the projectors onto the MPS's states left / right of cut c; and both
    below the full variance <H^2> - E^2."""
    fock, H, S2 = dense_sector(model, nu, nd, q, idx, val)
    if fock.n > 1500:
        print(f'Gate var: {name}: sector dimension {fock.n} (dense projectors skipped above 1500)', flush=True)
        return None
    Ht = H + penalty*S2
    eng = QCDMRG(model, nu, nd, q, penalty=penalty, seed=seed)
    eng.init_random(M=4)
    eng.run([(M, 3, 0.0)], etol=0.0)
    T0 = [t.copy() for t in eng.T]; E0 = eng.energy()
    d1, d2 = eng.variance()
    same = all(np.array_equal(a, b) for a, b in zip(T0, eng.T)) and eng.energy() == E0
    psi = np.array([v[0] if l >= 0 else 0.0 for l, _, v in mps_side_vectors(eng, fock, eng.K, 'L')])
    psi /= np.linalg.norm(psi)
    E = float(psi @ Ht @ psi)
    Z = Ht @ psi - E*psi
    K = eng.K
    PL = [side_projector(eng, fock, c, 'L') for c in range(K+1)]
    PR = [side_projector(eng, fock, c, 'R') for c in range(K+1)]
    r2 = sum(float(np.sum(((PL[p] - PL[p+1]) @ (PR[p+2] - PR[p+1]) @ Z)**2)) for p in range(K-1))
    r1 = sum(float(np.sum(((PL[p] - PL[p+1]) @ PR[p+1] @ Z)**2)) for p in range(K-1)) + float(np.sum((PL[K-1] @ Z)**2))
    var = float(Z @ Z)
    print(f'Gate var: {name} (penalty {penalty}, M {M}, D = {fock.n}): Delta_1 {d1:.6e} (dense {r1:.6e}), Delta_2 {d2:.6e} '
          f'(dense {r2:.6e}), variance {var:.6e}, bonds {[int(b.dims.sum()) for b in eng.bonds]}', flush=True)
    check(f'{name}: |Delta_1 - dense|', abs(d1 - r1), 1e-12)
    check(f'{name}: |Delta_2 - dense|', abs(d2 - r2), 1e-12)
    check(f'{name}: Delta_1 + Delta_2 - variance (<= 0)', max(d1 + d2 - var, 0.0), 1e-12)
    check(f'{name}: the variance pass leaves the MPS unchanged', 0.0 if same else 1.0, 0.5)
    return d1, d2, var


def gate_seed2(name, model, nu, nd, q, nf_max=None):
    """Seed 2 of bench/dmrg/qcdmrg/probe64.py: every configuration spin-adapted to S = S_z, so <S^2> = S (S + 1) of the
    MPS; and its <H> against the dense sector."""
    pr = bench_module('probe64')
    dets, coefs, info = pr.seed2(model, nu, nd, q, n=12, window=model.K, nf_min=0, nf_max=nf_max)
    if nf_max is not None:
        name = f'{name} nf_max {nf_max}'
        check(f'{name}: Seed 2 configurations with more than nf_max f electrons',
              0.0 if not dets or info['nf_configs'][1] <= nf_max else 1.0, 0.5)
    if not dets:
        print(f'Gate seed2: {name}: no configuration', flush=True)
        return
    eng = QCDMRG(model, nu, nd, q, seed=1)
    eng.init_determinants(dets, coefs)
    S = 0.5*(nu - nd)
    fock, H, S2 = dense_sector(model, nu, nd, q)
    v = np.zeros(fock.n)
    for (up, dn), c in zip(dets, coefs):
        i = int(fock.index(np.array([sum(1 << (2*o) for o in up) + sum(1 << (2*o+1) for o in dn)]))[0])
        v[i] += c
    v /= np.linalg.norm(v)
    print(f'Gate seed2: {name} ({nu}, {nd}): {info["configs"]} configurations, {info["dets"]} determinants, <S^2> MPS '
          f'{eng.s2():.3e}, dense {float(v @ S2 @ v):.3e}', flush=True)
    check(f'{name}: Seed 2 <S^2> - S(S+1) (MPS)', abs(eng.s2() - S*(S+1)), 1e-12)
    check(f'{name}: Seed 2 <S^2> - S(S+1) (dense, interleaved convention)', abs(float(v @ S2 @ v) - S*(S+1)), 1e-12)
    check(f'{name}: Seed 2 <H> MPS - dense', abs(eng.energy() - float(v @ H @ v)), 1e-11)


def bench_module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                                                      'bench', 'dmrg', 'qcdmrg', name + '.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def gate_extrap():
    """bench/dmrg/qcdmrg/extrapolate.py and the kappa calibration of probe64.py on synthetic stage ends: an exact line is
    reproduced; a window across a branch change (a BRANCH_JUMP, <S^2> or n_f moving by more than the threshold, the rung
    density n(x) of a lattice run moving by more than max_dnx at one rung: a stripe shifted by one rung) is invalid and
    gives no E_inf, a uniform 1e-3 drift of n(x) is not; a 2-stage window gives no error bar; --energy pen uses E_Davidson - lambda S (S + 1); a
    kappa pair across a branch change falls back to the last valid kappa (50 if none)."""
    ex, pr = bench_module('extrapolate'), bench_module('probe64')
    E0, lam = -10.0, 0.01

    def rows(S2=(2.0, 2.0, 2.0), nf=(3.0, 3.0, 3.0), v3=('CONVERGED',)*3, pen=(0.0, 0.0, 0.0), nx=None):
        out = []
        for i, M in enumerate((1000, 2000, 4000)):
            v2 = 4e-6/2**(2*i)
            H = E0 + 30.0*v2
            out.append(dict(stage_end=M, H=H, E_dav=H + pen[i]*S2[i], penalty=pen[i], var1=0.03*v2, var2=v2,
                            disc_sum=0.5*v2, S2=S2[i], pulse=dict(verdict3=v3[i])))
            if nx is None:
                out[-1]['nf'] = [[nf[i]/2], [nf[i]/2]]
            else:                                                       # a lattice run: the rung density, no n_f
                out[-1]['nx'] = list(nx[i])
        return out
    r = ex.extrapolate(rows())
    check('extrap: exact line, valid', 0.0 if r['valid'] else 1.0, 0.5)
    check('extrap: exact line, |E_inf - E0|', abs(r['E_inf'] - E0), 1e-12)
    check('extrap: exact line, error bar - |E(M_max) - E_inf| / 2', abs(r['err'] - 0.5*abs(r['E'][-1] - E0)), 1e-12)
    for name, kw in (('BRANCH_JUMP in the window', dict(v3=('BRANCH_JUMP', 'CONVERGED', 'CONVERGED'))),
                     ('<S^2> 6 -> 2', dict(S2=(2.0, 6.0, 2.0))), ('n_f +0.89', dict(nf=(3.0, 3.0, 3.89)))):
        r = ex.extrapolate(rows(**kw))
        check(f'extrap: {name}: invalid without E_inf', 0.0 if not r['valid'] and 'E_inf' not in r and r['reasons'] else 1.0, 0.5)
    r = ex.extrapolate(rows(nf=(3.0, 3.0, 3.3)))
    check('extrap: n_f +0.3 (below the threshold 0.5): valid', 0.0 if r['valid'] else 1.0, 0.5)
    r = ex.extrapolate(rows(nf=(3.0, 3.0, 3.3)), max_dnf=0.2)
    check('extrap: n_f +0.3 with max_dnf 0.2: invalid', 0.0 if not r['valid'] else 1.0, 0.5)
    stripe = 0.875 + 0.1*np.cos(np.pi*np.arange(16)/4)                 # a period-8 hole stripe on L_x = 16
    r = ex.extrapolate(rows(nx=(stripe, stripe, np.roll(stripe, 1))))
    check('extrap: n(x) stripe shifted by one rung: invalid without E_inf',
          0.0 if not r['valid'] and 'E_inf' not in r and r['reasons'] else 1.0, 0.5)
    r = ex.extrapolate(rows(nx=(stripe, stripe + 1e-3, stripe + 2e-3)))
    check('extrap: n(x) uniform 1e-3 per stage: valid, |E_inf - E0|', abs(r['E_inf'] - E0) if r['valid'] else 1.0, 1e-12)
    check('extrap: n(x) uniform 1e-3: dnx_max, dnx_sum', abs(r['dnx_max'][1] - 1e-3) + abs(r['dnx_sum'][2] - 16e-3)
          + (0.0 if r['dnx_max'][0] is None else 1.0), 1e-12)
    one = np.zeros(16); one[5] = 0.021                                  # a jump at one rung (L7h N15, M 1000 -> 2000: 2.1e-2)
    r = ex.extrapolate(rows(nx=(stripe, stripe, stripe + one)))
    check('extrap: n(x) moved by 0.021 at one rung, default max_dnx 0.01: invalid without E_inf',
          0.0 if not r['valid'] and 'E_inf' not in r and r['reasons'] else 1.0, 0.5)
    r = ex.extrapolate(rows(nx=(stripe, stripe + 1e-3, stripe + 2e-3)), max_dnx=5e-4)
    check('extrap: n(x) uniform 1e-3 with max_dnx 5e-4: invalid', 0.0 if not r['valid'] else 1.0, 0.5)
    r = ex.extrapolate(rows(), last=2)
    check('extrap: window 2: |E_inf - E0|, no error bar', abs(r['E_inf'] - E0) + (0.0 if r['err'] is None else 1.0), 1e-12)
    r = ex.extrapolate(rows(pen=(lam, 0.0, 0.0)), energy='pen', sz=1.0)
    check('extrap: energy pen, S = S_z = 1: |E_inf - E0|', abs(r['E_inf'] - E0), 1e-12)
    r = ex.extrapolate(rows(S2=(2.0000001,)*3, pen=(lam, lam, lam)), energy='pen', target_s=1.0)
    check('extrap: energy pen, target S 1: E - (<H> + lambda (<S^2> - 2))',
          max(abs(e - (h + lam*1e-7)) for e, h in zip(r['E'], r['H'])), 1e-12)
    prev = dict(E=-1.0, disc_sum=1e-5, S2=2.0, nf=3.0, verdict3='CONVERGED')
    now = dict(E=-1.0 - 4e-4, disc_sum=2e-6, S2=2.0, nf=3.0)
    k, kv, why = pr.kappa_calib(prev, now, None)
    check('kappa: valid pair, |kappa - 4e-4 / 8e-6|', abs(k - 50.0) + abs(kv - 50.0) + (0.0 if why is None else 1.0), 1e-9)
    for name, p_, n_ in (('previous BRANCH_JUMP', dict(prev, verdict3='BRANCH_JUMP'), now), ('<S^2> 6 -> 2', dict(prev, S2=6.0), now),
                         ('n_f -0.89', dict(prev, nf=6.85), dict(now, nf=5.96))):
        k, kv, why = pr.kappa_calib(p_, dict(n_, E=-1.01), 120.0)
        check(f'kappa: {name}: falls back to the last valid kappa', abs(k - 120.0) + abs(kv - 120.0) + (1.0 if why is None else 0.0), 1e-12)
        k, kv, why = pr.kappa_calib(p_, dict(n_, E=-1.01), None)
        check(f'kappa: {name}, no valid kappa yet: 50', abs(k - 50.0) + (0.0 if kv is None else 1.0), 1e-12)
    for w in (0.0, 1e-30):
        k, kv, why = pr.kappa_calib(dict(prev, disc_sum=w), dict(now, disc_sum=0.0), 120.0)
        check(f'kappa: previous stage at exact rank (disc_sum {w:g}): falls back to the last valid kappa',
              abs(k - 120.0) + (0.0 if why and 'exact rank' in why else 1.0), 1e-12)
    k, kv, why = pr.kappa_calib(dict(prev, disc_sum=0.0), dict(now, disc_sum=0.0), None)
    check('kappa: previous stage at exact rank, no valid kappa yet: 50', abs(k - 50.0) + (0.0 if kv is None else 1.0), 1e-12)
    rc = bench_module('run_cylinder')                                   # the lattice driver's copy (n(x) in place of n_f)
    prx, nwx = dict(prev, nx=list(stripe)), dict(now, nx=list(stripe))
    k, kv, why = rc.kappa_calib(prx, nwx, None)
    check('kappa (run_cylinder): valid pair, |kappa - 4e-4 / 8e-6|', abs(k - 50.0) + abs(kv - 50.0) + (0.0 if why is None else 1.0),
          1e-9)
    for w in (0.0, 1e-30):
        k, kv, why = rc.kappa_calib(dict(prx, disc_sum=w), dict(nwx, disc_sum=0.0), 120.0)
        check(f'kappa (run_cylinder): previous stage at exact rank (disc_sum {w:g}): falls back to the last valid kappa',
              abs(k - 120.0) + abs(kv - 120.0) + (0.0 if why and 'exact rank' in why else 1.0), 1e-12)
    k, kv, why = rc.kappa_calib(dict(prx, disc_sum=0.0), dict(nwx, disc_sum=0.0), None)
    check('kappa (run_cylinder): previous stage at exact rank, no valid kappa yet: 50',
          abs(k - 50.0) + (0.0 if kv is None and why and 'exact rank' in why else 1.0), 1e-12)


def gate_pulse_eps():
    """The eps floor of the pulse's three-way verdict (edc.qcdmrg.engine.pulse_verdict3, eps = max(kappa disc_sum, etol)):
    rounding-level drops at exact rank (disc_sum = 0) are CONVERGED, not BRANCH_JUMP; a real drop, dnf or dS2 still makes a
    BRANCH_JUMP; and the pulse of an exact-rank tiny run (M = 256, disc_sum = 0) gives CONVERGED."""
    from edc.qcdmrg.engine import pulse_verdict3
    for name, args, want in (('drop 3.2e-14, eps_kappa 0, etol 1e-12', (3.2e-14, 0.0, 1e-12), 'CONVERGED'),
                             ('drop 3.5e-11, eps_kappa 1e-30, etol 1e-10', (3.5e-11, 1e-30, 1e-10), 'CONVERGED'),
                             ('drop 5.8e-2, eps_kappa 1e-30, etol 1e-10', (5.8e-2, 1e-30, 1e-10), 'BRANCH_JUMP'),
                             ('drop 1e-14, dnf 0.1', (1e-14, 0.0, 1e-12, 0.1, 0.0), 'BRANCH_JUMP'),
                             ('drop 1e-14, dS2 -0.2', (1e-14, 0.0, 1e-12, 0.0, -0.2), 'BRANCH_JUMP'),
                             ('drop 5e-6, eps_kappa 1e-6 above etol', (5e-6, 1e-6, 1e-10), 'SLOW_BASIS')):
        v3, eps = pulse_verdict3(*args)
        check(f'pulse eps floor: {name}: {v3} (expected {want})', 0.0 if v3 == want else 1.0, 0.5)
    model = synthetic(11, (2, 2, 1), 6)
    eng = QCDMRG(model, 2, 2, any_sector(model, 2, 2, 0), seed=1)
    eng.init_random(M=4)
    eng.run(SCHEDULE, etol=1e-13)
    r = eng.pulse(256, alpha=1e-4, etol=1e-12, measure=True, kappa=50.0)
    print(f"Gate pulse eps: synthetic 2x2x1 (2,2) M 256: drop {r['drop']:+.2e}, disc_sum {r['disc_sum']:.1e}, eps_kappa "
          f"{r['eps_kappa']:.1e}, eps {r['eps_trunc']:.1e}, dnf {r['dnf']:.1e}, dS2 {r['dS2']:+.1e}: {r['verdict3']}", flush=True)
    check('pulse eps floor: exact-rank tiny pulse is CONVERGED', 0.0 if r['verdict3'] == 'CONVERGED' else 1.0, 0.5)


def gate_2b0_keep(name, model, nu, nd, q, order=None):
    """(R): kept right environments against rebuilt ones."""
    t0 = time.time()
    print(f'Gate 2b0 (R): {name} (n_up {nu}, n_down {nd}, q {q})', flush=True)
    plan = [(0.0, (16, 1, 1e-3)), (0.0, (16, 1, 1e-3)), (0.0, (32, 1, 0.0)), (0.3, (32, 1, 1e-4)), (0.3, (32, 1, 0.0)),
            (0.0, (32, 1, 0.0)), (0.0, (32, 1, 0.0))]
    engs = []
    for rebuild in (False, True):
        eng = QCDMRG(model, nu, nd, q, order=order, seed=4)
        eng.init_random(M=2)
        for pen, stage in plan:
            if pen != eng.penalty:
                eng.set_penalty(pen)
            if rebuild:
                eng.invalidate()
            eng.run([stage], etol=0.0)
        engs.append(eng)
    a, b = engs
    dE = max(abs(x['E'] - y['E']) for x, y in zip(a.log, b.log))
    dd = max(max(abs(x['disc'] - y['disc']), abs(x['disc_sum'] - y['disc_sum'])) for x, y in zip(a.log, b.log))
    same = all(np.array_equal(x.codes, y.codes) and np.array_equal(x.dims, y.dims) for x, y in zip(a.bonds, b.bonds))
    dT = max(float(np.max(np.abs(x - y))) if len(x) else 0.0 for x, y in zip(a.T, b.T)) if same else np.inf
    check(f'{name}: kept vs rebuilt environments, every sweep energy', dE, 1e-14)
    check(f'{name}: kept vs rebuilt environments, discarded weights', dd, 1e-14)
    check(f'{name}: kept vs rebuilt environments, final site tensors', dT, 1e-14)
    # a change of the MPS outside a sweep without invalidate() is refused
    p = a.K // 2
    keep = a.bonds[p]
    a.bonds[p] = a.space.bond(keep.codes, keep.dims + 1)
    try:
        a.sweep(32)
        refused = False
    except RuntimeError:
        refused = True
    a.bonds[p] = keep
    check(f'{name}: a bond changed by hand without invalidate() is refused', 0.0 if refused else 1.0, 0.5)
    print(f'  ({time.time()-t0:.1f} s)', flush=True)


def sign_up_then_down(up, dn):
    """(-1)^(number of (up at a, down at b) with a > b), one determinant at a time (the reference for det_signs)."""
    return -1.0 if sum(1 for a in up for b in dn if a > b) % 2 else 1.0


def gate_2b0_sci(name, model, nu, nd, q, idx=None, val=None):
    """(S): a dense eigenvector as a selected-CI list of determinants."""
    t0 = time.time()
    fock, H, S2 = dense_sector(model, nu, nd, q, idx, val)
    w, V = np.linalg.eigh(H)
    v0 = V[:, 0]
    keep = np.nonzero(np.abs(v0) > 1e-14)[0]
    K = model.K
    bits = fock.bits[keep]
    up = ((bits[:, None] >> (2*np.arange(K))[None, :]) & 1).astype(bool)
    dn = ((bits[:, None] >> (2*np.arange(K)+1)[None, :]) & 1).astype(bool)
    c = v0[keep]
    print(f'Gate 2b0 (S): {name} (n_up {nu}, n_down {nd}, q {q}, D = {fock.n}, {len(keep)} determinants)', flush=True)
    # identity chain, interleaved convention, batches of 7: the vector itself
    # svd_floor = 0 where the result must be exact: the floor drops singular values below 1e-11 of their label's largest
    eng = QCDMRG(model, nu, nd, q, svd_floor=0.0)
    info = eng.init_sci(up, dn, c, M=10**6, batch=7)
    amp = np.zeros(fock.n)
    for i, (_, lab, v) in enumerate(mps_right_vectors(eng, fock, 0)):
        if v is not None:
            amp[i] = v[0]
    sgn = 1.0 if amp @ v0 >= 0 else -1.0
    check(f'{name}: init_sci on the identity chain, max |psi_MPS - psi_dense|', float(np.max(np.abs(sgn*amp - v0))), 1e-12)
    check(f'{name}: init_sci, discarded weight with M above the exact bond dimension', info['disc_sum'], 1e-14)
    # permuted chain, up-then-down convention (coefficients carry the sign of that convention)
    order = np.random.default_rng(9).permutation(K)
    cu = c*np.array([sign_up_then_down(np.nonzero(u)[0], np.nonzero(d)[0]) for u, d in zip(up, dn)])
    one = QCDMRG(model, nu, nd, q, order=order, svd_floor=0.0)
    one.init_sci(up, dn, cu, M=10**6, batch=len(c), convention='up_then_down')
    eb = QCDMRG(model, nu, nd, q, order=order, svd_floor=0.0)
    eb.init_sci(up, dn, cu, M=10**6, batch=5, convention='up_then_down')
    for tag, e in (('one batch', one), ('batches of 5', eb)):
        check(f'{name}: init_sci permuted chain, up-then-down, {tag}: |<H> - E_ED|', abs(e.energy() - float(w[0])), 1e-12)
        check(f'{name}: init_sci permuted chain, up-then-down, {tag}: |<S^2> - dense|', abs(e.s2() - float(v0 @ S2 @ v0)), 1e-12)
    # compressed below the exact bond dimension: variational, and the reported discarded weight
    exact = max(int(b.dims.sum()) for b in one.bonds)
    small = QCDMRG(model, nu, nd, q, order=order)
    si = small.init_sci(up, dn, cu, M=max(2, exact // 3), batch=5, convention='up_then_down')
    Es = small.energy()
    print(f'  exact bond {exact}; M = {max(2, exact // 3)}: <H> - E_ED {Es - float(w[0]):+.3e}, discarded {si["disc_sum"]:.2e} '
          f'(last compression {si["disc_final"]:.2e})', flush=True)
    check(f'{name}: compressed init_sci not below E_ED', max(0.0, float(w[0]) - Es), 1e-12)
    print(f'  ({time.time()-t0:.1f} s)', flush=True)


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
    ap.add_argument('--gate', default='all', choices=['1a', '1b', '1c', 'fold', '2b0', 'tables', 'var', 'seed2', 'extrap', 'all'])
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
    if a.gate in ('1c', 'all'):
        stuck = {'tiny_L3_w3_core0_q0_up3_dn3', 'tiny_L4_w3_core0_q0_up4_dn4', 'tiny_L4_w3_core0_q0_up4_dn4 S=0 penalty',
                 'tiny_L4_w3_core0_q0_up5_dn3', 'tiny_L4_w3_core1_q0_up3_dn3', 'tiny_L4_w3_core1_q0_up3_dn3 S=0 penalty',
                 'tiny_L4_w4_core0_q0_up4_dn4', 'tiny_L4_w4_core0_q0_up4_dn4 S=0 penalty', 'tiny_L4_w4_core0_q0_up5_dn3',
                 'tiny_L4_w4_core0_q1_up4_dn4', 'tiny_L4_w4_core0_q1_up4_dn4 S=0 penalty', 'synthetic 2x2x1 K=6'}
        for i, (name, model, order) in enumerate(syn[:2]):
            gate_1c_case(name, model, 2, 2, any_sector(model, 2, 2, i), order=order, results=results, stuck=name in stuck)
        for fn in files:
            model, sector, z = load_npz(fn)
            nu, nd, q = sector['n_up'], sector['n_down'], sector['q']
            idx, val = z['g2e_coo_idx'].astype(np.int64), z['g2e_coo_val']
            name = os.path.basename(fn)[:-4]
            gate_1c_case(name, model, nu, nd, q, idx=idx, val=val, results=results, stuck=name in stuck)
            if nu == nd:
                gate_1c_case(name + ' S=0 penalty', model, nu, nd, q, penalty=0.5, idx=idx, val=val, results=results,
                             stuck=name + ' S=0 penalty' in stuck)
    if a.gate in ('fold', 'all'):
        unpaired = 0
        for i, (name, model, order) in enumerate(syn):
            q = any_sector(model, 2, 2, i)
            for pen in (0.0, 0.3):
                print(f'Gate fold: {name}', flush=True)
                unpaired += gate_fold(name, model, 2, 2, q, order, pen)
        for stem, (model, idx, val) in models.items():
            fn = [f for f in files if os.path.basename(f).startswith(stem)][0]
            _, sector, _ = load_npz(fn)
            for oname, order in (('', np.arange(model.K)), (' (permuted chain)', np.random.default_rng(7).permutation(model.K))):
                for pen in (0.0, 0.3):
                    print(f'Gate fold: {stem}{oname}', flush=True)
                    unpaired += gate_fold(stem + oname, model, sector['n_up'], sector['n_down'], sector['q'], order, pen)
        print(f'Gate fold: channels without their adjoint at the same cut, all models: {unpaired}', flush=True)
    if a.gate in ('tables', 'all'):
        for i, (name, model, order) in enumerate(syn):
            gate_tables(name, model, 2, 2, any_sector(model, 2, 2, i), order)
        for fn in files[:4]:
            model, sector, z = load_npz(fn)
            gate_tables(os.path.basename(fn)[:-4], model, sector['n_up'], sector['n_down'], sector['q'], None)
    if a.gate in ('var', 'all'):
        for i, (name, model, order) in enumerate(syn):
            for M in (2, 4):
                gate_var(name, model, 2, 2, any_sector(model, 2, 2, i), M)
            gate_var(name, model, 2, 2, any_sector(model, 2, 2, i), 4, penalty=0.3)
        for fn in files[:4]:
            model, sector, z = load_npz(fn)
            idx, val = z['g2e_coo_idx'].astype(np.int64), z['g2e_coo_val']
            gate_var(os.path.basename(fn)[:-4], model, sector['n_up'], sector['n_down'], sector['q'], 6, idx=idx, val=val)
    if a.gate in ('seed2', 'all'):
        for i, (name, model, order) in enumerate(syn):
            for nu_, nd_ in ((2, 2), (3, 1), (3, 2)):
                gate_seed2(name, model, nu_, nd_, any_sector(model, nu_, nd_, i))
        for fn in files[:4]:
            model, sector, z = load_npz(fn)
            gate_seed2(os.path.basename(fn)[:-4], model, sector['n_up'], sector['n_down'], sector['q'])
            gate_seed2(os.path.basename(fn)[:-4], model, sector['n_up'], sector['n_down'], sector['q'], nf_max=2)
    if a.gate in ('extrap', 'all'):
        gate_extrap()
        gate_pulse_eps()
    if a.gate in ('2b0', 'all'):
        for i, (name, model, order) in enumerate(syn[:2]):
            gate_2b0_keep(name, model, 2, 2, any_sector(model, 2, 2, i), order=order)
            gate_2b0_sci(name, model, 2, 2, any_sector(model, 2, 2, i))
        for fn in files[:3]:
            model, sector, z = load_npz(fn)
            idx, val = z['g2e_coo_idx'].astype(np.int64), z['g2e_coo_val']
            name = os.path.basename(fn)[:-4]
            gate_2b0_keep(name, model, sector['n_up'], sector['n_down'], sector['q'])
            gate_2b0_sci(name, model, sector['n_up'], sector['n_down'], sector['q'], idx=idx, val=val)
    print(f'\n{len(FAIL)} failures, {time.time()-t0:.1f} s')
    for n, v in FAIL:
        print('  FAIL', n, v)
    if a.json:
        json.dump(dict(failures=FAIL, dmrg=results, seconds=time.time()-t0), open(a.json, 'w'), indent=1)
    print('test_qcdmrg_tiny: ' + ('all checks passed' if not FAIL else 'FAILED'))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
