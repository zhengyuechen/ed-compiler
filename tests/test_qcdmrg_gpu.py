#!/usr/bin/env python3
"""edc.qcdmrg GPU engine (QCDMRGGPU) against the CPU reference engine (QCDMRG), element by element.  The CPU side runs
first, on a CPU node, and stores its results with the MPS it started from (--make-ref); the GPU side loads the same MPS
and compares (--check).

G0  grouped GEMM: edc.qcdmrg.gpu.gemm (raw pointers, leading dimensions) and edc.dmrg.gpu.Grouped (cupy views) with
    transA / transB in all four combinations and beta = 0, 1, random sizes: max |C - numpy| < 1e-14 max |C|.
G1-G3 run on two MPS per model and penalty: a random one and a label-sparse one (a determinant and half a sweep with
    White's correction: labels without blocks, C = 0 labels, single-label cuts, buckets without rows).
G1  environments: from the same MPS, every L and R of the GPU (copied back to the CPU layout) against the CPU
    ones, and the diagonal of the two-site effective Hamiltonian at every bond: < 1e-13 of the largest entry.
G2  matvec: at every bond, theta and 3 random vectors, G = 1, 2, 4, 7 buckets of left labels:
    max |y_GPU - y_CPU| < 1e-13 ||y||_2.
G3  White's correction: at every bond and both sides, Delta rho of every middle label (labels theta does not reach
    included): < 1e-13 of max |Delta rho|, the same labels; a full split with alpha = 1e-3 at three positions and both
    sides: the same new bond (labels and dimensions), discarded weight and eta within 1e-12.
G4  sweeps: from the same determinant and from the same random MPS, penalty 0 and 0.3, 2 sweeps with alpha = 1e-3 and 2
    with alpha = 0: every sweep energy within 1e-12, the same bond dimensions, <S^2> within 1e-12, n_f(k) within 1e-11,
    the one- and two-site variances (QCDMRG.variance) within 1e-12.
    Tiny models with M above the Schmidt capacity; medium ones with M = 64 in sectors with n_up != n_down (in S_z = 0
    sectors the spin-flip partners of a label carry equal weights, and a cut between them depends on rounding).

Models: synthetic tiny (K = 6, 8) and medium (K = 20 and 24 on a 4x2x2 grid, the Tier 2 shape), and the first four
exported tiny sectors when EDC_QCDMRG_DATA is set.

    EDC_QCDMRG_DATA=<dir of tiny_*.npz> python tests/test_qcdmrg_gpu.py --make-ref DIR      (CPU)
    EDC_QCDMRG_DATA=<dir of tiny_*.npz> python tests/test_qcdmrg_gpu.py --check DIR [--gate G0|...|all] [--json FILE]
    python tests/test_qcdmrg_gpu.py          (on a GPU node: the references in a temporary directory, then every gate)

Without --make-ref and --check (as bench/regression.py runs it) both sides run in one process: the CPU references go to
a temporary directory, then all gates are checked against them (about 5 min on 4 cores and one H100 with the exported
sectors, less without).
"""
import argparse
import glob
import itertools
import json
import os
import pickle
import shutil
import sys
import tempfile
import time

import numpy as np

from edc.qcdmrg.model import Model, load_npz
from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg.bond import SplitLayout

FAIL, ROWS = [], []
MAXIT = 400
MULT = 1e-8
TOL = 1e-12


def check(name, value, tol):
    ok = bool(np.isfinite(value) and value < tol)
    print(f'  {"PASS" if ok else "FAIL"} {name}: {value:.3e} (< {tol:.0e})', flush=True)
    if not ok:
        FAIL.append((name, float(value)))
    ROWS.append(dict(name=name, value=float(value), tol=tol, ok=ok))
    return ok


# ------------------------------------------------------------------ models
def synthetic(seed, shape, K):
    rng = np.random.default_rng(seed)
    Nc = int(np.prod(shape))
    kp = rng.integers(0, Nc, size=K)
    f = rng.uniform(0.3, 1.0, size=K)
    eps = np.sort(rng.uniform(-1.0, 1.0, size=K))
    return Model(eps, f, kp, shape, U=2.0, cells=Nc, ecore=-0.7)


def lowest_det(model, nu, nd):
    """Up and down electrons in the lowest orbitals (eps ascending): a determinant and its momentum."""
    o = np.argsort(model.eps, kind='stable')
    up, dn = sorted(o[:nu].tolist()), sorted(o[:nd].tolist())
    k = 0
    for x in up + dn:
        k = int(model.mom.add[k, model.kp[x]])
    return (up, dn), k


def cases():
    """(name, model, (n_up, n_down, q) for G1-G3, order, (n_up, n_down, q, determinant) for G4, M of G4, bond M of G1-G3)."""
    out = []
    for name, seed, shape, K, s13, s4, order in [
            ('synthetic 2x2x1 K=6', 11, (2, 2, 1), 6, (2, 2), (2, 2), np.random.default_rng(5).permutation(6)),
            ('synthetic 2x2x2 K=8', 13, (2, 2, 2), 8, (3, 2), (3, 2), None),
            ('medium 4x2x2 K=20', 21, (4, 2, 2), 20, (4, 4), (5, 3), None),
            ('medium 4x2x2 K=24', 22, (4, 2, 2), 24, (3, 3), (4, 2), None)]:
        model = synthetic(seed, shape, K)
        det13, q = lowest_det(model, *s13)
        det4, q4 = lowest_det(model, *s4)
        medium = 'medium' in name
        out.append((name, model, (s13[0], s13[1], q, det13), order, (s4[0], s4[1], q4, det4), 64 if medium else 4096,
                    1 if medium else 2))
    data = os.environ.get('EDC_QCDMRG_DATA')
    for fn in sorted(glob.glob(os.path.join(data, 'tiny_*.npz')))[:4] if data else []:
        model, sec, _ = load_npz(fn)
        cands = []
        for up in itertools.combinations(range(model.K), sec['n_up']):
            for dn in itertools.combinations(range(model.K), sec['n_down']):
                k = 0
                for x in up + dn:
                    k = int(model.mom.add[k, model.kp[x]])
                if k == sec['q']:
                    cands.append((float(sum(model.eps[list(up)]) + sum(model.eps[list(dn)])), list(up), list(dn)))
        det = tuple(min(cands)[1:])
        s = (sec['n_up'], sec['n_down'], sec['q'])
        out.append((os.path.basename(fn)[:-4], model, s + (det,), None, s + (det,), 4096, 2))
    return out


def state(eng):
    return dict(codes=[b.codes.copy() for b in eng.bonds], dims=[b.dims.copy() for b in eng.bonds], T=[t.copy() for t in eng.T])


def load(eng, st):
    sp = eng.space
    eng.bonds = [sp.bond(c, d) for c, d in zip(st['codes'], st['dims'])]
    eng.lays = [eng._layout(p) for p in range(eng.K)]
    eng.T = [t.copy() for t in st['T']]
    eng.center = 0
    eng.R = None


def sparse_state(eng, det):
    """A label-sparse MPS: one determinant, then the first half of a left-to-right sweep with White's correction at
    M = 8 (labels without blocks, labels with C = 0 at the center, cuts with a single label, buckets without rows)."""
    eng.init_determinants([det])
    K = eng.K
    eng._build_right()
    eng._res, eng._its = 0.0, 0
    L = [eng._left0()]
    for p in range(K//2):
        th, v, E, _ = eng._solve(p, L[p], eng.R[p+2], 1e-10, 400)
        eng._split(p, th, v, 8, 1e-14, True, 0.0, 1e-3, L[p])
        L.append(eng.grow_left(L[p], p))


def split_inputs(eng, p, to_right):
    th, x = eng._theta(p)
    x = x/np.linalg.norm(x)
    mid = eng.space.full(p+1)
    sl = SplitLayout(th, mid)
    A = eng._pack(th, x, sl)
    U, S, VT = np.zeros(sl.usize), np.zeros(sl.ssize), np.zeros(sl.vsize)
    eng._svd(sl.rows[sl.present], sl.cols[sl.present], sl.aoff, A, sl.uoff, U, sl.soff, S, sl.voff, VT)
    phioff, phik, phi = eng._phi(sl, U, S, VT, to_right)
    return th, x, sl, phioff, phik, phi


def split_positions(K):
    return sorted(set([0, K//2 - 1, K-2]))


def rel(a, b):
    s = max(float(np.max(np.abs(b))) if np.size(b) else 0.0, 1e-300)
    return float(np.max(np.abs(a - b)))/s if np.size(a) else 0.0


# ------------------------------------------------------------------ CPU references
def make_ref(case):
    name, model, s13, order, s4, M4, M13 = case
    nu, nd, q, det13 = s13
    ref = dict(name=name, g13={}, g4={})
    for pen, kind in itertools.product((0.0, 0.3), ('random', 'sparse')):
        t0 = time.time()
        cpu = QCDMRG(model, nu, nd, q, order=order, penalty=pen, seed=1)
        if kind == 'random':
            cpu.init_random(M=M13)
        else:
            sparse_state(cpu, det13)
        st = state(cpu)
        K = cpu.K
        L = [cpu._left0()]
        for p in range(K):
            L.append(cpu.grow_left(L[-1], p))
        cpu._build_right()
        r = dict(state=st, L=[e.data.copy() for e in L], R=[None] + [cpu.R[c].data.copy() for c in range(1, K+1)],
                 diag=[], vs=[], ys=[], dr={}, split={})
        rng = np.random.default_rng(4)
        for p in range(K-1):
            th, x = cpu._theta(p)
            apply, diag = cpu._operator(p, th, L[p], cpu.R[p+2])
            vs = [x] + [rng.standard_normal(th.size) for _ in range(3)]
            r['diag'].append(diag.copy()); r['vs'].append(vs); r['ys'].append([apply(v) for v in vs])
            for to_right in (True, False):
                th, x, sl, phioff, phik, phi = split_inputs(cpu, p, to_right)
                outs, doff, D, tr = cpu._delta_rho(p, th, sl, phioff, phik, phi, L[p] if to_right else cpu.R[p+2], to_right)
                present = np.zeros(sl.mid.n, dtype=bool); present[sl.present] = True
                opened = int(np.sum(~present[outs] & (tr > 1e-14*max(float(tr.sum()), 1e-300))))
                r['dr'][p, to_right] = (outs.copy(), doff.copy(), D.copy(), tr.copy(), opened)
        for p in split_positions(K):
            for to_right in (True, False):
                c = QCDMRG(model, nu, nd, q, order=order, penalty=pen, seed=1)
                load(c, st)
                Lc = [c._left0()]
                for pp in range(p):
                    Lc.append(c.grow_left(Lc[-1], pp))
                c._build_right()
                th, x = c._theta(p)
                x = x/np.linalg.norm(x)
                disc = c._split(p, th, x, 10**6, 1e-14, to_right, 0.0, 1e-3, Lc[p] if to_right else c.R[p+2])
                r['split'][p, to_right] = (c.bonds[p+1].codes.copy(), c.bonds[p+1].dims.copy(), disc, c._diag[-1]['eta'])
        ref['g13'][pen, kind] = r
        print(f'  {name} penalty {pen} {kind} MPS: bond dims {[int(b.dims.sum()) for b in cpu.bonds]}, G1-G3 references '
              f'({time.time()-t0:.1f} s)', flush=True)
    nu, nd, q, det = s4
    for pen in (0.0, 0.3):
        for start in ('determinant', 'random'):
            t0 = time.time()
            c = QCDMRG(model, nu, nd, q, order=order, penalty=pen, seed=7, multiplet=MULT)
            if start == 'determinant':
                c.init_determinants([det])
            else:
                c.init_random(M=2)
            st = state(c)
            sched = [(M4, 2, 1e-3), (M4, 2, 0.0)]
            c.run(sched, etol=0.0, tol=TOL, maxit=MAXIT)
            gam, nf = c.rdm1()
            ref['g4'][pen, start] = dict(state=st, sched=sched, E=[row['E'] for row in c.log],
                                         log=[{k: row[k] for k in ('M', 'alpha', 'E', 'disc', 'res', 'its', 'D', 'cut_gap_min',
                                                                   'cut_gap_small', 'multiplet_extra', 'splits_by_cut')} for row in c.log],
                                         codes=[b.codes.copy() for b in c.bonds], dims=[b.dims.copy() for b in c.bonds],
                                         s2=c.s2(), nf=nf, H=c.energy(), var=c.variance())
            for i, row in enumerate(c.log):
                print(f"    sweep {i}: M {row['M']} alpha {row['alpha']:.0e} E {row['E']:.15f} res {row['res']:.1e} its "
                      f"{row['its']} D {row['D']} gap {row['cut_gap_min']:.1e} extra {row['multiplet_extra']} (max "
                      f"{row['multiplet_extra_max']})", flush=True)
            print(f'  {name} G4 penalty {pen} from {start}: E {c.log[-1]["E"]:.14f}, max bond '
                  f'{max(int(b.dims.sum()) for b in c.bonds)} ({time.time()-t0:.1f} s)', flush=True)
    return ref


# ------------------------------------------------------------------ GPU checks
def gate_g0():
    import cupy as cp
    import edc.dmrg.gpu as eg
    from edc.qcdmrg.gpu import gemm
    print('G0: grouped GEMM', flush=True)
    rng = np.random.default_rng(0)
    for ta in (0, 1):
        for tb in (0, 1):
            for beta in (0.0, 1.0):
                n = 37
                m, nn, k = rng.integers(1, 40, n), rng.integers(1, 40, n), rng.integers(1, 48, n)
                A = [rng.standard_normal((k[i], m[i]) if ta else (m[i], k[i])) for i in range(n)]
                B = [rng.standard_normal((nn[i], k[i]) if tb else (k[i], nn[i])) for i in range(n)]
                C0 = [rng.standard_normal((m[i], nn[i])) for i in range(n)]
                ref = [(a.T if ta else a) @ (b.T if tb else b) + beta*c for a, b, c in zip(A, B, C0)]
                pad = 3                                                    # leading dimension > width
                lda = np.array([a.shape[1] + pad for a in A]); ldb = np.array([b.shape[1] + pad for b in B])
                ldc = nn + pad
                aoff = np.concatenate([[0], np.cumsum([a.shape[0]*l for a, l in zip(A, lda)])[:-1]]).astype(np.int64)
                boff = np.concatenate([[0], np.cumsum([b.shape[0]*l for b, l in zip(B, ldb)])[:-1]]).astype(np.int64)
                coff = np.concatenate([[0], np.cumsum(m*ldc)[:-1]]).astype(np.int64)
                Ah = np.zeros(int(sum(a.shape[0]*l for a, l in zip(A, lda))))
                Bh = np.zeros(int(sum(b.shape[0]*l for b, l in zip(B, ldb))))
                Ch = np.zeros(int(np.sum(m*ldc)))
                for i in range(n):
                    Ah[aoff[i]:aoff[i]+A[i].shape[0]*lda[i]].reshape(A[i].shape[0], lda[i])[:, :A[i].shape[1]] = A[i]
                    Bh[boff[i]:boff[i]+B[i].shape[0]*ldb[i]].reshape(B[i].shape[0], ldb[i])[:, :B[i].shape[1]] = B[i]
                    Ch[coff[i]:coff[i]+m[i]*ldc[i]].reshape(m[i], ldc[i])[:, :nn[i]] = C0[i]
                Ad, Bd, Cd = cp.asarray(Ah), cp.asarray(Bh), cp.asarray(Ch)
                gemm(ta, tb, m, nn, k, Ad, aoff, lda, Bd, boff, ldb, Cd, coff, ldc, beta=beta)
                Cr = cp.asnumpy(Cd)
                scale = max(float(np.max(np.abs(r))) for r in ref)
                err = max(float(np.max(np.abs(Cr[coff[i]:coff[i]+m[i]*ldc[i]].reshape(m[i], ldc[i])[:, :nn[i]] - ref[i])))
                          for i in range(n))
                check(f'G0 gemm ta={ta} tb={tb} beta={beta:g}', err/scale, 1e-14)
                Av = [cp.asarray(a) for a in A]; Bv = [cp.asarray(b) for b in B]; Cv = [cp.asarray(c) for c in C0]
                eg.Grouped(list(zip(Av, Bv, Cv)), beta, ta=bool(ta), tb=bool(tb))()
                err = max(float(np.max(np.abs(cp.asnumpy(c) - r))) for c, r in zip(Cv, ref))
                check(f'G0 Grouped ta={ta} tb={tb} beta={beta:g}', err/scale, 1e-14)


def check_case(case, ref, gates):
    from edc.qcdmrg.gpu import QCDMRGGPU
    name, model, s13, order, s4, M4, M13 = case
    nu, nd, q, _ = s13
    print(f'{name}: K = {model.K}, N_c = {model.mom.n}, sector ({nu}, {nd}) q {q}', flush=True)
    for (pen, kind), r in (ref['g13'].items() if gates & {'G1', 'G2', 'G3'} else ()):
        t0 = time.time()
        tag = f'{name} penalty {pen} {kind} MPS'
        g = QCDMRGGPU(model, nu, nd, q, order=order, penalty=pen, seed=1)
        load(g, r['state'])
        K = g.K
        print(f'  {tag}: bond dims {[int(b.dims.sum()) for b in g.bonds]}', flush=True)
        gL = [g._gleft0()]
        for p in range(K):
            gL.append(g.ggrow_left(gL[-1], p))
        g._gbuild_right()
        if 'G1' in gates:
            check(f'G1 {tag}: L, all cuts', max(rel(gL[c].to_cpu(), r['L'][c]) for c in range(K+1)), 1e-13)
            check(f'G1 {tag}: R, all cuts', max(rel(g.R[c].to_cpu(), r['R'][c]) for c in range(1, K+1)), 1e-13)
        ed, e2 = 0.0, {}
        for p in range(K-1):
            th, x = g._theta(p)
            if 'G1' in gates:
                op = g._goperator(p, th, gL[p], g.R[p+2], buckets=1)
                ed = max(ed, rel(op.to_cpu(op.diag), r['diag'][p]))
            if 'G2' in gates:
                for G in (1, 2, 4, 7):
                    op = g._goperator(p, th, gL[p], g.R[p+2], buckets=G)
                    for v, y in zip(r['vs'][p], r['ys'][p]):
                        yg = op.to_cpu(op.apply(op.to_row(v)))
                        e2[G] = max(e2.get(G, 0.0), float(np.max(np.abs(yg - y)))/max(float(np.linalg.norm(y)), 1e-300))
        if 'G1' in gates:
            check(f'G1 {tag}: diagonal of H_eff, all bonds', ed, 1e-13)
        if 'G2' in gates:
            for G, e in sorted(e2.items()):
                check(f'G2 {tag}: matvec, G = {G} buckets', e, 1e-13)
        if 'G3' in gates:
            err, same, opened = 0.0, True, 0
            for p in range(K-1):
                for to_right in (True, False):
                    th, x, sl, phioff, phik, phi = split_inputs(g, p, to_right)
                    outs, doff, D, tr = g._delta_rho(p, th, sl, phioff, phik, phi, gL[p] if to_right else g.R[p+2], to_right)
                    co, cd, cD, ctr, cop = r['dr'][p, to_right]
                    same &= np.array_equal(outs, co) and np.array_equal(doff, cd)
                    n = int(cd[-1] + (sl.rows if to_right else sl.cols)[co[-1]]**2) if len(co) else 0
                    err = max(err, rel(D[:n], cD[:n]))
                    opened += cop
            check(f'G3 {tag}: Delta rho, all bonds and sides', err, 1e-13)
            check(f'G3 {tag}: the same middle labels and offsets', 0.0 if same else 1.0, 0.5)
            print(f'  labels with weight that theta does not reach (CPU count): {opened}', flush=True)
            for p in split_positions(K):
                for to_right in (True, False):
                    c = QCDMRGGPU(model, nu, nd, q, order=order, penalty=pen, seed=1)
                    load(c, r['state'])
                    Lc = [c._gleft0()]
                    for pp in range(p):
                        Lc.append(c.ggrow_left(Lc[-1], pp))
                    c._gbuild_right()
                    th, x = c._theta(p)
                    x = x/np.linalg.norm(x)
                    disc = c._split(p, th, x, 10**6, 1e-14, to_right, 0.0, 1e-3, Lc[p] if to_right else c.R[p+2])
                    codes, dims, dref, eref = r['split'][p, to_right]
                    side = 'L->R' if to_right else 'R->L'
                    ok = np.array_equal(c.bonds[p+1].codes, codes) and np.array_equal(c.bonds[p+1].dims, dims)
                    check(f'G3 {tag}: split p={p} {side}, the same new bond', 0.0 if ok else 1.0, 0.5)
                    check(f'G3 {tag}: split p={p} {side}, |disc_GPU - disc_CPU|', abs(disc - dref), 1e-12)
                    check(f'G3 {tag}: split p={p} {side}, |eta_GPU - eta_CPU|', abs(c._diag[-1]['eta'] - eref), 1e-12)
        g._check_dev()
        print(f'  ({time.time()-t0:.1f} s)', flush=True)
    if 'G4' in gates:
        nu, nd, q, det = s4
        for (pen, start), r in ref['g4'].items():
            t0 = time.time()
            g = QCDMRGGPU(model, nu, nd, q, order=order, penalty=pen, seed=7, multiplet=MULT)
            load(g, r['state'])
            g.run(r['sched'], etol=0.0, tol=TOL, maxit=MAXIT)
            tag = f'G4 {name} penalty {pen} from {start}'
            for i, row in enumerate(g.log):
                cr = r.get('log', [{}]*len(g.log))[i] if i < len(r['E']) else {}
                print(f"    sweep {i}: M {row['M']} alpha {row['alpha']:.0e} E_GPU {row['E']:.15f} E_CPU {r['E'][i]:.15f} "
                      f"diff {row['E'] - r['E'][i]:+.2e} | Davidson max residual GPU {row['res']:.1e} CPU "
                      f"{cr.get('res', float('nan')):.1e}, max iterations GPU {row['its']} CPU {cr.get('its', -1)} | smallest relative gap at "
                      f"the M boundary GPU {row['cut_gap_min']:.1e} CPU {cr.get('cut_gap_min', float('nan')):.1e}, splits with gap "
                      f"< 1e-8 GPU {row['cut_gap_small']} CPU {cr.get('cut_gap_small', -1)} | states kept beyond M for multiplets GPU "
                      f"{row['multiplet_extra']} CPU {cr.get('multiplet_extra', -1)} | splits ended by the cut GPU {row['splits_by_cut']} CPU "
                      f"{cr.get('splits_by_cut', -1)}", flush=True)
            check(f'{tag}: the same number of sweeps', 0.0 if len(g.log) == len(r['E']) else 1.0, 0.5)
            check(f'{tag}: every sweep energy', max(abs(a['E'] - b) for a, b in zip(g.log, r['E'])), 1e-12)
            same = all(np.array_equal(b.codes, c) and np.array_equal(b.dims, d) for b, c, d in zip(g.bonds, r['codes'], r['dims']))
            check(f'{tag}: the same bonds', 0.0 if same else 1.0, 0.5)
            check(f'{tag}: <S^2>', abs(g.s2() - r['s2']), 1e-12)
            check(f'{tag}: n_f(k)', float(np.max(np.abs(g.rdm1()[1] - r['nf']))), 1e-11)
            if 'var' in r:
                v = g.variance()
                print(f"    Delta_1 GPU {v[0]:.6e} CPU {r['var'][0]:.6e}, Delta_2 GPU {v[1]:.6e} CPU {r['var'][1]:.6e}", flush=True)
                check(f'{tag}: Delta_1, Delta_2 (two-site variance)', max(abs(v[0] - r['var'][0]), abs(v[1] - r['var'][1])), 1e-12)
            print(f'  E {g.log[-1]["E"]:.14f} (CPU {r["E"][-1]:.14f}), max bond {max(int(b.dims.sum()) for b in g.bonds)} '
                  f'({time.time()-t0:.1f} s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--make-ref', default=None)
    ap.add_argument('--check', default=None)
    ap.add_argument('--gate', default='all', choices=['G0', 'G1', 'G2', 'G3', 'G4', 'all'])
    ap.add_argument('--json', default=None)
    ap.add_argument('--only', default=None, help='run only the cases whose name contains this')
    ap.add_argument('--maxit', type=int, default=400, help='Davidson iterations per step in G4')
    ap.add_argument('--tol', type=float, default=1e-12, help='Davidson residual tolerance in G4')
    ap.add_argument('--multiplet', type=float, default=1e-8, help='QCDMRG(multiplet=...) in G4 (the default; 0 = plain top M)')
    a = ap.parse_args()
    global MAXIT, MULT, TOL
    MAXIT, MULT, TOL = a.maxit, a.multiplet, a.tol
    t0 = time.time()
    cs = cases()
    if a.only:
        cs = [c for c in cs if a.only in c[0]]
    tmp = None
    if a.make_ref is None and a.check is None:                       # standalone: references here, then the checks
        import cupy  # noqa: F401  (fail before the CPU references if there is no GPU stack)
        tmp = a.make_ref = a.check = tempfile.mkdtemp(prefix='qcdmrg_gpuref_')
    try:
        return run(a, cs, t0)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def run(a, cs, t0):
    if a.make_ref:
        os.makedirs(a.make_ref, exist_ok=True)
        for i, case in enumerate(cs):
            ref = make_ref(case)
            pickle.dump(ref, open(os.path.join(a.make_ref, f'ref{i:02d}.pkl'), 'wb'), protocol=4)
        print(f'references of {len(cs)} cases in {a.make_ref} ({time.time()-t0:.1f} s)', flush=True)
        if not a.check:
            return 0
    import cupy as cp
    import edc.dmrg.gpu as eg
    gates = {'G0', 'G1', 'G2', 'G3', 'G4'} if a.gate == 'all' else {a.gate}
    print(f'cupy {cp.__version__}, device {cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}, grouped cuBLAS: '
          f'{eg._cublas() is not None}', flush=True)
    if 'G0' in gates:
        gate_g0()
    if gates - {'G0'}:
        for i, case in enumerate(cs):
            ref = pickle.load(open(os.path.join(a.check, f'ref{i:02d}.pkl'), 'rb'))
            assert ref['name'] == case[0], (ref['name'], case[0])
            check_case(case, ref, gates)
    print(f'\n{len(FAIL)} failures, {time.time()-t0:.1f} s')
    for n, v in FAIL:
        print('  FAIL', n, v)
    if a.json:
        json.dump(dict(failures=FAIL, rows=ROWS, seconds=time.time()-t0), open(a.json, 'w'), indent=1)
    print('test_qcdmrg_gpu: ' + ('all checks passed' if not FAIL else 'FAILED'))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
