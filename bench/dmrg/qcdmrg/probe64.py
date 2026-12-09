#!/usr/bin/env python3
"""A probe of a large active-space sector with the GPU engine (edc.qcdmrg.gpu.QCDMRGGPU): an M ladder, each stage some
sweeps with White's correction, alpha = 0 sweeps until converged, then a perturbation pulse test; per sweep one JSON line
(energy, discarded weight, eta, labels, N_eff,2, multiplet extras, splits ended by the floors, Davidson residual and
iterations, sweep time, peak device memory); at the end of every stage <H>, <S^2> and n_f(k) from the MPO, and a
checkpoint of the MPS, read back into a fresh engine and its energy checked.  With the GPU engine each sweep also logs
the time split (eng.timers: matvec, the rest of Davidson, theta, layout tables, transfers, environment growth, the
rebuild of the right environments, White's correction on the device, the host part of the split).  Files with exact
references (ref_sector_E, ref_nf_k) are compared at every stage end.  Stops (after writing why) on a NaN, an alpha = 0 sweep that raises E by more than 1e-5, a stage end
with |E_Davidson - <H>| > 1e-7, a sweep slower than --max-sweep-s for its M, or peak device memory above --max-vram-gib.

    python bench/dmrg/qcdmrg/probe64.py --npz FILE [--engine gpu|cpu] [--start A|B] [--penalty 0] [--ladder default|smoke]
        [--mmin M] [--mmax M] [--resume mps_M500.npz] [--out DIR]

Starts: A = the --ndet determinants of lowest sum of eps in the sector (equal weights); B = a random MPS (one state per
label).  Ladder 'default' (M, alpha list, Davidson tol, maxit): (250, [1e-3, 1e-3, 1e-4], 1e-6, 24), (500, [1e-4, 1e-4],
1e-7, 30), (1000, [1e-4, 1e-5], 1e-8, 36), (2000, [1e-5], 1e-8, 40); 'smoke' (a driver test on small exports with exact
references, the schedule of bench/dmrg/qcdmrg/tier2.py): M = 100, 200, 400 with alpha 1e-3, 1e-3, 1e-5, 1e-5, Davidson tol
1e-10, maxit 400.  --mmin / --mmax cut the ladder; --resume starts from a checkpoint (the stages from --mmin on).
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
    eng.R = None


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--engine', default='gpu', choices=['gpu', 'cpu'])
    ap.add_argument('--ladder', default='default', choices=['default', 'smoke'])
    ap.add_argument('--mmin', type=int, default=0)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--start', default='A', choices=['A', 'B'])
    ap.add_argument('--ndet', type=int, default=32)
    ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--mmax', type=int, default=2000)
    ap.add_argument('--closing', type=int, default=8)
    ap.add_argument('--etol', type=float, default=None, help='closing tolerance floor (default 1e-9, smoke 1e-10)')
    ap.add_argument('--etol-disc', type=float, default=0.1,
                    help='closing stops when |dE| < max(etol, etol_disc x the largest discarded weight of the sweep)')
    ap.add_argument('--max-sweep-s', default='250:120,500:120,1000:180,2000:600')
    ap.add_argument('--max-vram-gib', type=float, default=65.0)
    ap.add_argument('--no-pulse', action='store_true')
    ap.add_argument('--no-nf', action='store_true', help='skip n_f(k) at the stage ends (the 1-RDM MPO is large)')
    ap.add_argument('--out', default='probe_out')
    a = ap.parse_args()
    gpu = a.engine == 'gpu'
    if gpu:
        import cupy as cp
    ladder = LADDER if a.ladder == 'default' else SMOKE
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
    eng = Cls(model, nu, nd, q, penalty=a.penalty, seed=11)
    nsec = max(len(x) for x in eng.space.allowed)
    limits = {int(k): float(v) for k, v in (x.split(':') for x in a.max_sweep_s.split(','))}
    log = open(os.path.join(a.out, 'sweeps.jsonl'), 'a')
    pool = cp.get_default_memory_pool() if gpu else None
    t0 = time.time()
    if a.resume:
        load(eng, a.resume)
        start = dict(kind='resume', file=a.resume)
    elif a.start == 'A':
        dets = lowest_dets(model, nu, nd, q, a.ndet)
        eng.init_determinants(dets)
        start = dict(kind='A', dets=dets)
    else:
        eng.init_random(M=1)
        start = dict(kind='B')
    head = dict(npz=a.npz, sector=[nu, nd, q], physical_Q=int(z['physical_Q']) if 'physical_Q' in z else None,
                penalty=a.penalty, K=model.K, N_sec=nsec, DW_max=max(eng.mpo.DW), start=start,
                engine=a.engine, ladder=a.ladder, E_ref=Eref,
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if gpu else None)
    print(json.dumps(head), flush=True)
    log.write(json.dumps(dict(header=head)) + '\n'); log.flush()
    stop = None
    peak = 0.0
    nsweep = 0

    def sweep(M, alpha, tol, maxit):
        nonlocal peak, nsweep
        t1 = time.time()
        tm0 = dict(eng.timers) if gpu else {}
        pool_peak0 = pool.total_bytes() if gpu else 0
        eng.run([(M, 1, alpha)], tol=tol, maxit=maxit)
        r = eng.log[-1]
        if gpu:
            peak = max(peak, pool.total_bytes(), pool_peak0)
        row = dict(i=nsweep, M=M, alpha=alpha, E=r['E'], disc=r['disc'], D=r['D'], maxdim=r['maxdim'],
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

    for M, alphas, tol, maxit in [s for s in ladder if a.mmin <= s[0] <= a.mmax]:
        prev = None
        converged = False
        for al in alphas:
            row = sweep(M, al, tol, maxit)
            if not np.isfinite(row['E']):
                stop = 'NaN energy'
            elif row['seconds'] > limits.get(M, 1e9):
                stop = f'sweep {row["seconds"]:.0f} s > {limits[M]:.0f} s at M = {M}'
            elif row['peak_vram_gib'] > a.max_vram_gib:
                stop = f'peak device memory {row["peak_vram_gib"]:.1f} GiB'
            if stop:
                break
        for i in range(a.closing if not stop else 0):
            row = sweep(M, 0.0, tol, maxit)
            if prev is not None and row['E'] > prev + 1e-5:
                stop = f'alpha = 0 sweep raised E by {row["E"] - prev:.2e}'
            elif not np.isfinite(row['E']):
                stop = 'NaN energy'
            elif row['seconds'] > limits.get(M, 1e9):
                stop = f'sweep {row["seconds"]:.0f} s > {limits[M]:.0f} s at M = {M}'
            elif row['peak_vram_gib'] > a.max_vram_gib:
                stop = f'peak device memory {row["peak_vram_gib"]:.1f} GiB'
            if stop or (prev is not None and i >= 1 and abs(row['E'] - prev) < max(a.etol, a.etol_disc*row['disc'])):
                converged = not stop
                prev = row['E']
                break
            prev = row['E']
        stage = dict(stage_end=M)
        if not stop and not a.no_pulse and len(eng.log) >= 2 and eng.log[-1]['alpha'] == 0.0 and eng.log[-2]['alpha'] == 0.0:
            t1 = time.time()
            pr = eng.pulse(M, alpha=1e-4, closing=a.closing, etol=max(a.etol, a.etol_disc*eng.log[-1]['disc']), tol=tol,
                           maxit=maxit, converged=converged)
            stage['pulse'] = dict(pr, seconds=time.time() - t1)
            print(f"  pulse at M {M}: {pr['E_before']:.12f} -> {pr['E_after']:.12f}, drop {pr['drop']:+.2e}, last change "
                  f"{pr['dE_last']:.1e}, disc {pr['disc']:.1e}, drop/disc {pr['drop_over_disc']:.2f}: {pr['verdict']}", flush=True)
        t1 = time.time()
        Eh, s2 = eng.energy(), eng.s2()
        stage.update(E_dav=eng.log[-1]['E'], H=Eh, S2=s2, H_minus_dav=Eh + a.penalty*s2 - eng.log[-1]['E'],
                     measure_seconds=time.time() - t1)
        if Eref is not None:
            stage['H_minus_ref'] = Eh - Eref
            if 'pulse' in stage:
                stage['before_pulse_minus_ref'] = stage['pulse']['E_before'] - a.penalty*s2 - Eref
        if not a.no_nf:
            t1 = time.time()
            nf = eng.rdm1()[1]
            stage['nf'] = nf.tolist(); stage['nf_seconds'] = time.time() - t1
            if nfref is not None:
                stage['nf_err'] = float(np.max(np.abs(nf - nfref)))
        path = os.path.join(a.out, f'mps_M{M}.npz')
        save(eng, path)
        chk = QCDMRG(model, nu, nd, q, penalty=a.penalty, seed=11)     # read the checkpoint back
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
        log.write(json.dumps(stage) + '\n'); log.flush()
        if stop:
            break
    log.write(json.dumps(dict(end=True, stop=stop, elapsed=time.time() - t0, peak_vram_gib=peak/2**30)) + '\n')
    log.close()
    print(f'done: {"stopped: " + stop if stop else "complete"}, {time.time()-t0:.0f} s, peak {peak/2**30:.1f} GiB', flush=True)
    return 1 if stop else 0


if __name__ == '__main__':
    raise SystemExit(main())
