#!/usr/bin/env python3
"""A probe of a large active-space sector with the GPU engine (edc.qcdmrg.gpu.QCDMRGGPU): an M ladder, each stage some
sweeps with White's correction, alpha = 0 sweeps until converged, then a perturbation pulse test; per sweep one JSON line
(energy, discarded weight, eta, labels, N_eff,2, multiplet extras, splits ended by the floors, Davidson residual and
iterations, sweep time, peak device memory); at the end of every stage <H>, <S^2> and n_f(k) from the MPO, and a
checkpoint of the MPS, read back into a fresh engine and its energy checked.  With the GPU engine each sweep also logs
the time split (eng.timers: matvec, the rest of Davidson, theta, layout tables, transfers, environment growth, the
rebuild of the right environments, White's correction on the device, the host part of the split).  Files with exact
references (ref_sector_E, ref_nf_k) are compared at every stage end.  Stops (after writing why) on a NaN, an alpha = 0 sweep that raises E by more than 1e-5, a stage end
with |E_Davidson - <H>| > 1e-7, a sweep slower than --max-sweep-s for its M, or peak device memory above --max-vram-gib (peak: the high water of
QCDMRGGPU.need_hw, the pool in use plus the memory outside it; the pool total read after the sweep is not, since the
engine returns the cached blocks at the end of every sweep).

    python bench/dmrg/qcdmrg/probe64.py --npz FILE [--engine gpu|cpu] [--start A|B|SCI] [--penalty 0] [--anneal 0.03,0.01,0]
        [--order default|kx_shift|eps_k_asc|eps_asc] [--ladder default|smoke] [--mmin M] [--mmax M] [--resume mps_M500.npz]
        [--out DIR]

Starts: A = the --ndet determinants of lowest sum of eps in the sector (equal weights); B = a random MPS (one state per
label); SCI = the selected-CI vector of --sci FILE (an npz with alpha_occ, beta_occ or occ_up, occ_dn (ndet, K, bool,
orbital index), coeff or coeffs, optionally E_var), with the sign convention --sci-convention (up_then_down: all up
creators in orbital order left of all down creators, i.e. the Jordan-Wigner order up_0..up_{K-1}, down_0..down_{K-1};
interleaved: QCDMRG.init_determinants), compressed to --m0 (QCDMRG.init_sci, batches of --sci-batch); its <H> and <S^2>
are printed, and the run stops if at the largest M0 |<H> - E_var| > --sci-tol (1e-3) or <S^2> > 1e-3.
--m0-scan 2000,1000,500,250: the vector compressed to the largest, then down the list, <H>, <S^2> and a checkpoint
mps_sci_M{m}.npz at each, before the ladder starts from --m0 (one of the list).  --order: the chain order (edc.qcdmrg.model.orbital_order); a resumed
checkpoint must have been written with the same order.  --anneal: the penalty lambda of each stage of the ladder (the
last value for the stages beyond the list), instead of --penalty.  Ladder 'default' (M, alpha list, Davidson tol, maxit): (250, [1e-3, 1e-3, 1e-4], 1e-6, 24), (500, [1e-4, 1e-4],
1e-7, 30), (1000, [1e-4, 1e-5], 1e-8, 36), (2000, [1e-5], 1e-8, 40); 'smoke' (a driver test on small exports with exact
references, the schedule of bench/dmrg/qcdmrg/tier2.py): M = 100, 200, 400 with alpha 1e-3, 1e-3, 1e-5, 1e-5, Davidson tol
1e-10, maxit 400.  --mmin / --mmax cut the ladder; --resume starts from a checkpoint (the stages from --mmin on).
Ladder 'b2' (the 2b-1 design, sections B.2-B.3): 3-4 alpha sweeps per M with a looser Davidson tol (B2 below, up to
M = 4000); the closing alpha = 0 sweeps stop when the geometric tail |dE_t| r_t / (1 - r_t) (r_t = dE_t / dE_{t-1} clipped
to [0, 0.92]) is below max(--eps-stage, 0.05 |E(M_k) - E(M_{k-1})|) and the one-site variance Delta_1 <= 0.1 Delta_2 (at most
--closing sweeps); the pulse gets the run's own slope kappa = clip((E(M_{k-1}) - E(M_k)) / max(disc_sum(M_{k-1}) -
disc_sum(M_k), 0.2 disc_sum(M_{k-1})), 10, 1e4) (50 at the first stage; a pair across a branch change, the previous
pulse a BRANCH_JUMP or <S^2> / n_f moved by more than --kappa-max-ds2 / --kappa-max-dnf, keeps the last valid kappa, see
kappa_calib) and logs dn_f, d<S^2> and the three-way verdict;
every stage end logs Delta_1 and Delta_2 (QCDMRG.variance) with disc_sum.  --start S2: section E Seed 2 (seed2 below), the
spin-adapted configurations of lowest one-body energy with at least --seed2-nf-min (at most --seed2-nf-max) f electrons;
the start's <H>, <S^2> and n_f (unless --no-nf) go into the header.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

from edc.qcdmrg.model import load_npz
from edc.qcdmrg.engine import QCDMRG
try:
    from edc.qcdmrg.gpu import QCDMRGGPU
except ImportError:
    QCDMRGGPU = None

LADDER = [(250, [1e-3, 1e-3, 1e-4], 1e-6, 24), (500, [1e-4, 1e-4], 1e-7, 30), (1000, [1e-4, 1e-5], 1e-8, 36),
          (2000, [1e-5], 1e-8, 40)]
SMOKE = [(M, [1e-3, 1e-3, 1e-5, 1e-5], 1e-10, 400) for M in (100, 200, 400)]
# 2b-1 schedule (M, alphas, Davidson tol of the alpha sweeps, maxit, Davidson tol of the closing sweeps)
B2 = [(250, [1e-3, 1e-3, 3e-4, 1e-4], 1e-5, 24, 1e-5), (500, [3e-4, 1e-4, 3e-5], 1e-5, 30, 1e-6),
      (1000, [1e-4, 3e-5, 1e-5], 1e-6, 36, 1e-6), (2000, [1e-4, 3e-5, 1e-5, 3e-6], 1e-6, 40, 1e-7),
      (4000, [3e-5, 1e-5, 3e-6], 1e-7, 40, 1e-7)]
TIMERS = ('solve', 'theta', 'layout', 'matvec', 'transfer', 'split', 'pert', 'env', 'rebuild')


def save(eng, path):
    np.savez(path, **{f'codes{c}': b.codes for c, b in enumerate(eng.bonds)}, **{f'dims{c}': b.dims for c, b in enumerate(eng.bonds)},
             **{f'T{p}': t for p, t in enumerate(eng.T)})


def load(eng, path):
    z = np.load(path)
    eng.bonds = [eng.space.bond(z[f'codes{c}'], z[f'dims{c}']) for c in range(eng.K+1)]
    eng.lays = [eng._layout(p) for p in range(eng.K)]
    eng.T = [np.array(z[f'T{p}']) for p in range(eng.K)]
    eng.center = 0
    eng.invalidate()


def lowest_dets(model, nu, nd, q, n, window=14):
    """The n determinants of lowest sum of eps with momentum q, electrons in the `window` lowest orbitals."""
    o = np.argsort(model.eps, kind='stable')[:max(window, nu, nd)]
    mom = model.mom

    def combos(m):
        cs = np.array(list(itertools.combinations(o.tolist(), m)), dtype=np.int64).reshape(-1, m)
        k = np.zeros(len(cs), dtype=np.int64)
        for j in range(m):
            k = mom.add[k, model.kp[cs[:, j]]]
        return cs, k, model.eps[cs].sum(axis=1)
    cu, ku, eu = combos(nu)
    cd, kd, ed = combos(nd)
    e = np.where(mom.add[ku[:, None], kd[None, :]] == q, eu[:, None] + ed[None, :], np.inf)
    flat = np.argsort(e, axis=None)[:n]
    flat = flat[np.isfinite(e.ravel()[flat])]
    i, j = np.unravel_index(flat, e.shape)
    return [(sorted(cu[a].tolist()), sorted(cd[b].tolist())) for a, b in zip(i, j)]


class W2Stats:
    """For the effective bandwidth of w2_rows: on the first apply of every GOperator, per stage the number of outputs
    (xusize), the size of X, the W2 terms each output loops over (iters) and those that read X (valid), counted by a copy of
    the kernel, and the best of three timed w2_rows launches."""

    def __init__(self, path):
        import cupy as cp
        from edc.qcdmrg import gpu as G
        src = G._SRC
        for old, new in (('void w2_rows(', 'void w2_count('),
                         ('for (i64 q = gptr[g]; q < gptr[g+1]; q++) {', 'for (i64 q = gptr[g]; q < gptr[g+1]; q++) { s += 1.0;'),
                         ('s += gc[q] * X[xoff[l] + (lr - r0[l] + i)*Cl[l] + th_coloff[t] + j];', 's += 1e6;')):
            assert old in src, old
            src = src.replace(old, new, 1)
        self.count = cp.RawModule(code=src, options=('-std=c++14',)).get_function('w2_count')
        self.cp, self.G, self.f, self.on, self.done = cp, G, open(path, 'w'), False, False
        orig = G.GOperator.apply
        me = self

        def apply(op, v):
            if me.on and not getattr(op, '_w2_seen', False):
                op._w2_seen = True
                op.V[:op.n] = v
                for k, s in enumerate(op.stages):
                    s['g1']()
                    me.stage(op, k, s)
            return orig(op, v)
        G.GOperator.apply = apply

    def stage(self, op, k, s):
        cp, G = self.cp, self.G
        n = int(s['xusize'])
        if n <= 0:
            return
        grid, block = (int(s['nrows']),), (G.W2_THREADS,)
        self.count(grid, block, s['w2args'])
        c = op.XU[:n].get()
        valid = np.floor(c/1e6); iters = c - valid*1e6
        ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
        ts = []
        for _ in range(3):
            ev0.record(); G._kernel('w2_rows')(grid, block, s['w2args']); ev1.record(); ev1.synchronize()
            ts.append(cp.cuda.get_elapsed_time(ev0, ev1)*1e-3)
        self.f.write(json.dumps(dict(p=int(op.p), stage=k, G=int(op.G), nact=int(len(s['act'])), xusize=n, xsize=int(s['xsize']),
                                     n=int(op.n), iters=int(iters.sum()), valid=int(valid.sum()), iters_max=int(iters.max()),
                                     seconds=min(ts))) + '\n')
        self.f.flush()


def spin_square(dets):
    """S^2 on determinants (up orbitals, down orbitals) of one spatial configuration in the interleaved convention of
    QCDMRG.init_determinants (moving an electron between the up and down mode of one orbital has sign +1 there):
    S^2 = S_- S_+ + S_z (S_z + 1)."""
    key = {}                                                    # the determinants of S_z + 1 that S_+ reaches
    n = len(dets)
    rows, cols = [], []
    for j, (u, d) in enumerate(dets):
        for o in d:
            if o not in u:
                t = (tuple(sorted(list(u) + [o])), tuple(x for x in sorted(d) if x != o))
                rows.append(key.setdefault(t, len(key))); cols.append(j)
    Sp = np.zeros((len(key), n))
    np.add.at(Sp, (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)), 1.0)
    sz = 0.5*(len(dets[0][0]) - len(dets[0][1]))
    return Sp.T @ Sp + sz*(sz + 1.0)*np.eye(n)


def seed2(model, nu, nd, q, n=48, window=20, nf_min=6, shift=0.05, nf_max=None):
    """Section E Seed 2: the n spatial configurations of lowest one-body energy sum eps in the `window` lowest orbitals
    with total momentum q and at least nf_min (at most nf_max, if given) electrons in the f-like orbitals (f_p^2 > 0.5),
    each spin-adapted to
    S = S_z (the eigenvectors of S^2 with S (S + 1) on its determinants), weighted (E_I - E_min + shift)^{-1}.  Returns
    the determinants, their coefficients and a summary."""
    o = np.argsort(model.eps, kind='stable')[:window].tolist()
    fl = {p for p in o if model.f[p]**2 > 0.5}
    mom, N = model.mom, nu + nd
    S = 0.5*(nu - nd)
    cands = []
    for dbl in range(min(nd, N//2) + 1):
        ns = N - 2*dbl
        if nu - dbl < 0 or nu - dbl > ns:
            continue
        for D in itertools.combinations(o, dbl):
            rest = [p for p in o if p not in D]
            kD = 0
            for p in D:
                kD = mom.add[kD, mom.add[model.kp[p], model.kp[p]]]
            eD = 2.0*sum(model.eps[p] for p in D); fD = 2*sum(1 for p in D if p in fl)
            for O in itertools.combinations(rest, ns):
                nfI = fD + sum(1 for p in O if p in fl)
                if nfI < nf_min or (nf_max is not None and nfI > nf_max):
                    continue
                k = kD
                for p in O:
                    k = mom.add[k, model.kp[p]]
                if k != q:
                    continue
                cands.append((eD + sum(model.eps[p] for p in O), D, O, nfI))
    cands.sort(key=lambda c: c[0])
    dets, coefs, confs = [], [], []
    Emin = cands[0][0] if cands else 0.0
    for E, D, O, nfI in cands:
        if len(confs) >= n:
            break
        ups = [tuple(sorted(D + U)) for U in itertools.combinations(O, nu - len(D))]
        cd = [(u, tuple(sorted(D + tuple(p for p in O if p not in u)))) for u in ups]
        w, V = np.linalg.eigh(spin_square(cd))
        sel = np.abs(w - S*(S + 1)) < 1e-8
        if not sel.any():
            continue
        wt = 1.0/(E - Emin + shift)
        for v in V[:, sel].T:
            dets += [(list(u), list(d)) for u, d in cd]; coefs += list(wt*v/np.sqrt(sel.sum()))
        confs.append(dict(E=float(E), double=list(D), open=list(O), csf=int(sel.sum()), nf=int(nfI)))
    return dets, np.array(coefs), dict(configs=len(confs), dets=len(dets), window=window, nf_min=nf_min, nf_max=nf_max,
                                       E_min=float(Emin), E_max=confs[-1]['E'] if confs else None,
                                       nf_configs=[min(c['nf'] for c in confs), max(c['nf'] for c in confs)] if confs else None,
                                       first=confs[:5])


def kappa_calib(prev, now, last_valid=None, max_ds2=0.5, max_dnf=0.5, w_min=1e-14):
    """Ladder b2, section B.3: the pulse slope kappa = clip((E_prev - E_now) / max(w_prev - w_now, 0.2 w_prev), 10, 1e4) from
    the previous stage end prev and the state before the pulse now (dicts with E, disc_sum, S2 and nf, the total f
    occupation or None; prev also verdict3).  A pair across a branch change does not calibrate: if the previous stage's
    pulse was a BRANCH_JUMP, or <S^2> or n_f moved by more than max_ds2 / max_dnf in between, kappa falls back to the last
    valid one (50 if there is none).  Neither does a previous stage at exact rank (disc_sum <= w_min): the denominator
    vanishes and kappa would only hit a clip bound.  Returns (kappa, the last valid kappa, the reason of a fallback or None)."""
    why = []
    if prev.get('verdict3') == 'BRANCH_JUMP':
        why.append('previous stage BRANCH_JUMP')
    if prev.get('S2') is not None and now.get('S2') is not None and abs(now['S2'] - prev['S2']) > max_ds2:
        why.append(f"<S^2> moved by {now['S2'] - prev['S2']:+.3f}")
    if prev.get('nf') is not None and now.get('nf') is not None and abs(now['nf'] - prev['nf']) > max_dnf:
        why.append(f"n_f moved by {now['nf'] - prev['nf']:+.3f}")
    if prev['disc_sum'] <= w_min:
        why.append(f"previous stage at exact rank (disc_sum {prev['disc_sum']:.1e})")
    if why:
        return (last_valid if last_valid is not None else 50.0), last_valid, '; '.join(why)
    k = float(np.clip((prev['E'] - now['E'])/max(prev['disc_sum'] - now['disc_sum'], 0.2*prev['disc_sum'], 1e-300), 10.0, 1e4))
    return k, k, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--engine', default='gpu', choices=['gpu', 'cpu'])
    ap.add_argument('--ladder', default='default', choices=['default', 'smoke', 'b2'])
    ap.add_argument('--mmin', type=int, default=0)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--start', default='A', choices=['A', 'B', 'SCI', 'S2'])
    ap.add_argument('--seed2-n', type=int, default=48, help='Seed 2: spatial configurations')
    ap.add_argument('--seed2-window', type=int, default=20, help='Seed 2: lowest orbitals by eps')
    ap.add_argument('--seed2-nf-min', type=int, default=6, help='Seed 2: least electrons in f-like orbitals')
    ap.add_argument('--seed2-nf-max', type=int, default=None, help='Seed 2: most electrons in f-like orbitals')
    ap.add_argument('--eps-stage', type=float, default=1e-6, help='ladder b2: the closing target of the tail estimate')
    ap.add_argument('--sci', default=None, help='selected-CI vector for --start SCI')
    ap.add_argument('--m0', type=int, default=500, help='bond dimension of the compressed selected-CI start')
    ap.add_argument('--sci-tol', type=float, default=1e-3)
    ap.add_argument('--sci-convention', default='up_then_down', choices=['up_then_down', 'interleaved'])
    ap.add_argument('--sci-batch', type=int, default=2048)
    ap.add_argument('--m0-scan', default=None)
    ap.add_argument('--order', default='default')
    ap.add_argument('--anneal', default=None, help='penalty per ladder stage, e.g. 0.03,0.01,0')
    ap.add_argument('--ndet', type=int, default=32)
    ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--mmax', type=int, default=2000)
    ap.add_argument('--closing', type=int, default=8)
    ap.add_argument('--etol', type=float, default=None, help='closing tolerance floor (default 1e-9, smoke 1e-10)')
    ap.add_argument('--etol-disc', type=float, default=0.1,
                    help='closing stops when |dE| < max(etol, etol_disc x the largest discarded weight of the sweep)')
    ap.add_argument('--max-sweep-s', default='250:120,500:120,1000:180,2000:600,4000:1800')
    ap.add_argument('--max-vram-gib', type=float, default=65.0)
    ap.add_argument('--no-pulse', action='store_true')
    ap.add_argument('--kappa-max-ds2', type=float, default=0.5,
                    help='ladder b2: no kappa calibration across a change of <S^2> larger than this')
    ap.add_argument('--kappa-max-dnf', type=float, default=0.5,
                    help='ladder b2: no kappa calibration across a change of n_f larger than this')
    ap.add_argument('--no-nf', action='store_true', help='skip n_f(k) at the stage ends (the 1-RDM MPO is large)')
    ap.add_argument('--no-alpha', action='store_true', help='skip the alpha > 0 sweeps of every stage (closing sweeps only)')
    ap.add_argument('--profile', default=None,
                    help='profile the first alpha = 0 sweep: cProfile stats to this file, and cudaProfilerStart/Stop around it '
                         '(for nsys --capture-range=cudaProfilerApi)')
    ap.add_argument('--w2-stats', default=None,
                    help='first alpha = 0 sweep: for every stage of every two-site operator, the outputs, the W2 terms read and '
                         'the time of one w2_rows launch (JSON lines to this file)')
    ap.add_argument('--out', default='probe_out')
    a = ap.parse_args()
    gpu = a.engine == 'gpu'
    if gpu:
        import cupy as cp
    ladder = dict(default=LADDER, smoke=SMOKE, b2=B2)[a.ladder]
    b2 = a.ladder == 'b2'
    if a.etol is None:
        a.etol = 1e-9 if a.ladder == 'default' else 1e-10
    if a.ladder == 'smoke':
        a.closing = max(a.closing, 8)
    os.makedirs(a.out, exist_ok=True)
    model, sec, z = load_npz(a.npz)
    nu, nd, q = sec['n_up'], sec['n_down'], sec['q']
    Eref = float(np.asarray(z['ref_sector_E'])[0]) if 'ref_sector_E' in z else None
    nfref = np.asarray(z['ref_nf_k']) if 'ref_nf_k' in z else None
    Cls = QCDMRGGPU if gpu else QCDMRG
    anneal = [float(x) for x in a.anneal.split(',')] if a.anneal else None
    eng = Cls(model, nu, nd, q, order=a.order, penalty=anneal[0] if anneal else a.penalty, seed=11)
    nsec = max(len(x) for x in eng.space.allowed)
    limits = {int(k): float(v) for k, v in (x.split(':') for x in a.max_sweep_s.split(','))}
    log = open(os.path.join(a.out, 'sweeps.jsonl'), 'a')
    pool = cp.get_default_memory_pool() if gpu else None
    t0 = time.time()
    stop = None
    if a.resume:
        load(eng, a.resume)
        start = dict(kind='resume', file=a.resume)
    elif a.start == 'A':
        dets = lowest_dets(model, nu, nd, q, a.ndet)
        eng.init_determinants(dets)
        start = dict(kind='A', dets=dets)
    elif a.start == 'SCI':
        zs = np.load(a.sci, allow_pickle=False)
        ku, kd = ('alpha_occ', 'beta_occ') if 'alpha_occ' in zs else ('occ_up', 'occ_dn')
        up, dn = zs[ku].astype(bool), zs[kd].astype(bool)
        coef = np.asarray(zs['coeff'] if 'coeff' in zs else zs['coeffs'], dtype=np.float64)
        conv = a.sci_convention
        Evar = float(zs['E_var']) if 'E_var' in zs else None
        m0s = sorted({int(x) for x in a.m0_scan.split(',')} | {a.m0}, reverse=True) if a.m0_scan else [a.m0]
        t1 = time.time()
        info = eng.init_sci(up, dn, coef, M=m0s[0], batch=a.sci_batch, convention=conv)
        print(f"SCI start: {info['ndet']} determinants ({conv}, file convention "
              f"{str(zs['convention']) if 'convention' in zs else '-'}), {info['batches']} batches, bond -> {info['bond']}, "
              f"discarded {info['disc_sum']:.2e} ({time.time() - t1:.0f} s)", flush=True)
        scan, disc_tot = [], info['disc_sum']
        for m in m0s:
            t2 = time.time()
            if m != m0s[0]:
                disc_tot += sum(eng._compress(m))
            Eh0, s20 = eng.energy(), eng.s2()
            path = os.path.join(a.out, f'mps_sci_M{m}.npz')
            save(eng, path)
            if m == a.m0:
                keep_path = path
            scan.append(dict(M0=m, H=Eh0, S2=s20, disc=disc_tot, bond=int(max(b.dims.sum() for b in eng.bonds)),
                             H_minus_E_var=Eh0 - Evar if Evar is not None else None, seconds=time.time() - t2))
            print(f"  M0 {m}: <H> {Eh0:.12f}, <S^2> {s20:.3e}, discarded {disc_tot:.2e}" +
                  (f", <H> - E_var {Eh0 - Evar:+.3e}" if Evar is not None else '') + f" ({time.time() - t2:.0f} s)", flush=True)
            log.write(json.dumps(dict(sci_scan=scan[-1])) + '\n'); log.flush()
            if Evar is not None and abs(Eh0 - Evar) > a.sci_tol and m == m0s[0]:
                stop = f'the compressed SCI start has <H> - E_var = {Eh0 - Evar:+.2e} at M0 = {m}: check the conventions'
            if Evar is not None and m == m0s[0] and s20 > 1e-3:
                stop = f'the compressed SCI start has <S^2> = {s20:.2e} at M0 = {m}: check the conventions'
        if len(m0s) > 1:
            load(eng, keep_path)
        start = dict(kind='SCI', file=a.sci, convention=conv, m0=a.m0, E_var=Evar, scan=scan, seconds=time.time() - t1,
                     **info)
    elif a.start == 'S2':
        t1 = time.time()
        dets, coefs, info = seed2(model, nu, nd, q, a.seed2_n, a.seed2_window, a.seed2_nf_min, nf_max=a.seed2_nf_max)
        if not dets:
            raise SystemExit('Seed 2: no configuration in the window satisfies the constraints')
        eng.init_determinants(dets, coefs)
        Eh0, s20 = eng.energy(), eng.s2()
        nf0 = None if a.no_nf else [x.tolist() for x in eng.rdm1()[1]]
        print(f"Seed 2: {info['configs']} configurations, {info['dets']} determinants, one-body energies "
              f"{info['E_min']:.4f} .. {info['E_max']:.4f}, f electrons per configuration {info['nf_configs']}; <H> "
              f"{Eh0:.10f}, <S^2> {s20:.3e}" + (f", n_f {sum(map(sum, nf0)):.4f}" if nf0 is not None else '') +
              f", bond {int(max(b.dims.sum() for b in eng.bonds))} ({time.time() - t1:.0f} s)", flush=True)
        start = dict(kind='S2', H=Eh0, S2=s20, nf=nf0, **info)
    else:
        eng.init_random(M=1)
        start = dict(kind='B')
    head = dict(npz=a.npz, sector=[nu, nd, q], physical_Q=int(z['physical_Q']) if 'physical_Q' in z else None,
                penalty=a.penalty, anneal=anneal, order=a.order, K=model.K, N_sec=nsec, DW_max=max(eng.mpo.DW), start=start,
                engine=a.engine, ladder=a.ladder, E_ref=Eref,
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if gpu else None)
    print(json.dumps(head), flush=True)
    log.write(json.dumps(dict(header=head)) + '\n'); log.flush()
    peak = 0.0
    nsweep = 0

    w2 = W2Stats(a.w2_stats) if gpu and a.w2_stats else None

    def sweep(M, alpha, tol, maxit):
        nonlocal peak, nsweep
        t1 = time.time()
        tm0 = dict(eng.timers) if gpu else {}
        pool_peak0 = pool.total_bytes() if gpu else 0
        prof = None
        if a.profile and alpha == 0.0 and not getattr(sweep, 'profiled', False):
            import cProfile
            sweep.profiled = True
            prof = cProfile.Profile()
            if gpu:
                cp.cuda.Device().synchronize(); cp.cuda.profiler.start()
            prof.enable()
        if w2 is not None and alpha == 0.0 and not w2.done:
            w2.on = True
        eng.run([(M, 1, alpha)], tol=tol, maxit=maxit)
        if w2 is not None and w2.on:
            w2.on = False; w2.done = True; w2.f.close()
        if prof is not None:
            prof.disable()
            if gpu:
                cp.cuda.Device().synchronize(); cp.cuda.profiler.stop()
            prof.dump_stats(a.profile)
        r = eng.log[-1]
        if gpu:
            peak = max(peak, eng.need_hw)                               # pool in use + outside the pool (mem_sample)
        row = dict(i=nsweep, M=M, alpha=alpha, penalty=eng.penalty, E=r['E'], disc=r['disc'], disc_sum=r['disc_sum'], D=r['D'], maxdim=r['maxdim'],
                   eta_max=r['eta_max'], eta_cut=r['eta_cut'], eta_top=r['eta_top'][:5], n_act_mid=r['n_act'][model.K//2],
                   n_act_max=max(r['n_act']), n_eff2_mid=r['n_eff2'][model.K//2], multiplet_extra=r['multiplet_extra'],
                   multiplet_extra_max=r['multiplet_extra_max'], splits_by_cut=r['splits_by_cut'], res=r['res'],
                   its=r['its'], seconds=time.time() - t1, peak_vram_gib=peak/2**30, elapsed=time.time() - t0)
        st = r.get('steps', [])                                         # (p, E, its, residual, bond of cut p+1) per step
        if st:
            its_ = np.array([x[2] for x in st]); res_ = np.array([x[3] for x in st])
            row.update(maxit=maxit, tol=tol, solves=len(st), capped=int(np.sum(its_ >= maxit)),
                       res_median=float(np.median(res_)), res_max=float(res_.max()), its_median=float(np.median(its_)),
                       steps=[[x[0], x[1], x[2], x[3], x[4]] for x in st], bond=[int(b.dims.sum()) for b in eng.bonds])
        if gpu:
            tm = {k: eng.timers.get(k, 0.0) - tm0.get(k, 0.0) for k in TIMERS}
            tm['davidson_other'] = tm['solve'] - tm['theta'] - tm['layout'] - tm['matvec'] - tm['transfer']
            tm['split_host'] = tm['split'] - tm['pert']
            row['t'] = tm
        nsweep += 1
        log.write(json.dumps(row) + '\n'); log.flush()
        print(f"sweep {row['i']}: M {M} alpha {alpha:.0e} E {row['E']:.12f} disc {row['disc']:.1e} D {row['D']} eta_max "
              f"{row['eta_max']:.1e} labels mid {row['n_act_mid']} N_eff2 mid {row['n_eff2_mid']:.0f} extra "
              f"{row['multiplet_extra']} by-floor {row['splits_by_cut']} res {row['res']:.1e} its {row['its']} "
              f"{row['seconds']:.0f} s, peak {row['peak_vram_gib']:.1f} GiB", flush=True)
        if gpu:
            print('    time: ' + ', '.join(f'{k} {v:.1f}' for k, v in row['t'].items() if k != 'solve'), flush=True)
        return row

    hist = []                                                            # (E, disc_sum) at the end of every stage
    prevst, kappa_valid = None, None                                     # the previous stage end for kappa; the last valid kappa
    for istage, st_ in enumerate([s for s in ladder if a.mmin <= s[0] <= a.mmax]):
        M, alphas, tol, maxit = st_[:4]
        tolc = st_[4] if len(st_) > 4 else tol
        if stop:
            break
        if anneal and anneal[min(istage, len(anneal)-1)] != eng.penalty:
            eng.set_penalty(anneal[min(istage, len(anneal)-1)])
            print(f'stage M {M}: penalty lambda {eng.penalty}', flush=True)
        prev = None
        converged = False
        for al in ([] if a.no_alpha else alphas):
            row = sweep(M, al, tol, maxit)
            if not np.isfinite(row['E']):
                stop = 'NaN energy'
            elif row['seconds'] > limits.get(M, 1e9):
                stop = f'sweep {row["seconds"]:.0f} s > {limits[M]:.0f} s at M = {M}'
            elif row['peak_vram_gib'] > a.max_vram_gib:
                stop = f'peak device memory {row["peak_vram_gib"]:.1f} GiB'
            if stop:
                break
        Ec, var = [], None
        for i in range(a.closing if not stop else 0):
            row = sweep(M, 0.0, tolc, maxit)
            Ec.append(row['E'])
            if prev is not None and row['E'] > prev + 1e-5:
                stop = f'alpha = 0 sweep raised E by {row["E"] - prev:.2e}'
            elif not np.isfinite(row['E']):
                stop = 'NaN energy'
            elif row['seconds'] > limits.get(M, 1e9):
                stop = f'sweep {row["seconds"]:.0f} s > {limits[M]:.0f} s at M = {M}'
            elif row['peak_vram_gib'] > a.max_vram_gib:
                stop = f'peak device memory {row["peak_vram_gib"]:.1f} GiB'
            if b2 and not stop and len(Ec) >= 3:
                # section B.2: geometric tail of the closing decreases, then Delta_1 <= 0.1 Delta_2
                d1_, d0_ = Ec[-2] - Ec[-1], Ec[-3] - Ec[-2]
                r_ = min(max(d1_/d0_, 0.0), 0.92) if d0_ > 0 and d1_ > 0 else 0.0
                rem = abs(d1_)*r_/(1.0 - r_)
                thr = max(a.eps_stage, 0.05*abs(hist[-1][0] - row['E'])) if hist else a.eps_stage
                if rem < thr:
                    t1 = time.time()
                    var = eng.variance()
                    print(f"  closing: tail {rem:.1e} < {thr:.1e}, Delta_1 {var[0]:.3e}, Delta_2 {var[1]:.3e} "
                          f"({time.time() - t1:.1f} s)", flush=True)
                    if var[0] <= 0.1*var[1]:
                        converged = True
                        prev = row['E']
                        break
            if not b2 and (stop or (prev is not None and i >= 1 and abs(row['E'] - prev) < max(a.etol, a.etol_disc*row['disc']))):
                converged = not stop
                prev = row['E']
                break
            if stop:
                break
            prev = row['E']
        stage = dict(stage_end=M, penalty=eng.penalty)
        if not stop and not a.no_pulse and len(eng.log) >= 2 and eng.log[-1]['alpha'] == 0.0 and eng.log[-2]['alpha'] == 0.0:
            t1 = time.time()
            kappa, kskip = None, None
            if b2:                                                     # section B.3: the run's own slope
                kappa = 50.0
                if prevst is not None:
                    now = dict(E=eng.log[-1]['E'], disc_sum=eng.log[-1]['disc_sum'], S2=eng.s2(),
                               nf=None if a.no_nf else float(np.sum(eng.rdm1()[1])))
                    kappa, kappa_valid, kskip = kappa_calib(prevst, now, kappa_valid, a.kappa_max_ds2, a.kappa_max_dnf)
            pr = eng.pulse(M, alpha=1e-4, closing=a.closing, etol=max(a.etol, a.etol_disc*eng.log[-1]['disc']), tol=tolc,
                           maxit=maxit, converged=converged, kappa=kappa, measure=b2)
            stage['pulse'] = dict(pr, seconds=time.time() - t1)
            if kskip:
                stage['pulse']['kappa_fallback'] = kskip
                print(f'  pulse: no kappa calibration ({kskip}), kappa {kappa:.0f}', flush=True)
            print(f"  pulse at M {M}: {pr['E_before']:.12f} -> {pr['E_after']:.12f}, drop {pr['drop']:+.2e}, last change "
                  f"{pr['dE_last']:.1e}, disc {pr['disc']:.1e}, drop/disc {pr['drop_over_disc']:.2f}: {pr['verdict']}"
                  + (f"; kappa {pr['kappa']:.0f}, eps {pr['eps_trunc']:.1e}, dn_f {pr['dnf']:.3f}, d<S^2> {pr['dS2']:+.2e}: "
                     f"{pr['verdict3']}" if 'verdict3' in pr else ''), flush=True)
        if b2 and not stop:
            t1 = time.time()
            var = eng.variance()                                       # of the final state of the stage
            stage.update(var1=var[0], var2=var[1], var_seconds=time.time() - t1, disc_sum=eng.log[-1]['disc_sum'],
                         disc=eng.log[-1]['disc'], converged=converged)
            hist.append((eng.log[-1]['E'], eng.log[-1]['disc_sum']))
            print(f"  stage end: Delta_1 {var[0]:.4e}, Delta_2 {var[1]:.4e}, disc_sum {eng.log[-1]['disc_sum']:.4e} "
                  f"({time.time() - t1:.1f} s)", flush=True)
        t1 = time.time()
        Eh, s2 = eng.energy(), eng.s2()
        pen_s2 = eng.penalty*s2                                         # the penalty term of the Davidson energy (MPO H + penalty S^2)
        stage.update(E_dav=eng.log[-1]['E'], H=Eh, S2=s2, H_minus_dav=Eh + pen_s2 - eng.log[-1]['E'],
                     measure_seconds=time.time() - t1)
        if Eref is not None:
            stage['H_minus_ref'] = Eh - Eref
            if 'pulse' in stage:
                stage['before_pulse_minus_ref'] = stage['pulse']['E_before'] - pen_s2 - Eref
        if not a.no_nf:
            t1 = time.time()
            nf = eng.rdm1()[1]
            stage['nf'] = nf.tolist(); stage['nf_seconds'] = time.time() - t1
            if nfref is not None:
                stage['nf_err'] = float(np.max(np.abs(nf - nfref)))
        path = os.path.join(a.out, f'mps_M{M}.npz')
        save(eng, path)
        chk = QCDMRG(model, nu, nd, q, order=a.order, seed=11)          # read the checkpoint back
        load(chk, path)
        stage['checkpoint_H_diff'] = chk.energy() - Eh
        if abs(stage['checkpoint_H_diff']) > 1e-11 and not stop:
            stop = f'the checkpoint read back gives <H> off by {stage["checkpoint_H_diff"]:.1e}'
        if Eref is not None:
            print(f"  reference: <H> - E_ref {stage['H_minus_ref']:+.3e}" + (f", before the pulse {stage['before_pulse_minus_ref']:+.3e}"
                  if 'before_pulse_minus_ref' in stage else '') + (f", n_f max error {stage['nf_err']:.1e}" if 'nf_err' in stage else '')
                  + f", checkpoint <H> difference {stage['checkpoint_H_diff']:.1e}", flush=True)
        print(f"stage M {M}: E_Davidson {stage['E_dav']:.12f} <H> {Eh:.12f} <S^2> {s2:.3e} |<H> + lambda <S^2> - E| "
              f"{abs(stage['H_minus_dav']):.1e} (measure {stage['measure_seconds']:.0f} s)", flush=True)
        if abs(stage['H_minus_dav']) > 1e-7 and not stop:
            stop = f'|<H> - E_Davidson| = {abs(stage["H_minus_dav"]):.1e} at the end of M = {M}'
        if b2 and 'disc_sum' in stage:
            prevst = dict(E=hist[-1][0], disc_sum=hist[-1][1], S2=s2, nf=float(np.sum(stage['nf'])) if 'nf' in stage else None,
                          verdict3=stage.get('pulse', {}).get('verdict3'))
        log.write(json.dumps(stage) + '\n'); log.flush()
        if stop:
            break
    log.write(json.dumps(dict(end=True, stop=stop, elapsed=time.time() - t0, peak_vram_gib=peak/2**30)) + '\n')
    log.close()
    print(f'done: {"stopped: " + stop if stop else "complete"}, {time.time()-t0:.0f} s, peak {peak/2**30:.1f} GiB', flush=True)
    return 1 if stop else 0


if __name__ == '__main__':
    raise SystemExit(main())
