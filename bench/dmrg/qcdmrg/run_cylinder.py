#!/usr/bin/env python3
"""Production driver of edc.qcdmrg for the single-band lattice models (edc.qcdmrg.lattice.RealSpaceHubbardModel) on an
L_x x L_y square cylinder (open x) or torus (pbc_x); L_x (--Lx) is the length, the open direction (periodic with
--bc pbc_x), L_y (--Ly) the circumference, the periodic direction (--theta-y), sites x L_y + y, so a 4-leg cylinder of
length 16 is --Lx 16 --Ly 4: an M ladder of two-site sweeps, each stage some sweeps with White's
correction, alpha = 0 sweeps until converged (the 2b-1 closing rule of bench/dmrg/qcdmrg/probe64.py --ladder b2), a
perturbation pulse test with the run's own slope kappa, and at every stage end <H>, <S^2>, the rung density n(x), the
one- and two-site variances Delta_1, Delta_2 (QCDMRG.variance) and a checkpoint.  Every sweep and every stage end is one
JSON line of OUT/sweeps.jsonl (the format bench/dmrg/qcdmrg/extrapolate.py reads); OUT/result.json holds the header and
all stage ends at the end of the run.

    python bench/dmrg/qcdmrg/run_cylinder.py --model L7e --Lx 16 --Ly 4 --nup 31 --ndn 31 [--bc open|pbc_x]
        [--theta-y 0|pi] [--order snake|col] [--ladder b2|ramp|smoke] [--mmin M] [--mmax M] [--penalty 0] [--seed 11]
        [--engine gpu|cpu] [--out DIR] [--t 1.0 --tp ... (any term overrides the preset)]

Models (--model): L5, L7, N5, N7 with the side e (electron gauge: the Lange parameters as given, N <= L) or h (the
particle-hole image, N <= L): t -> t + 2 t_n, t_n -> -t_n; t' -> -t' - 2 t'_n, t'_n -> t'_n; t'' -> -t'' - 2 t''_n,
t''_n -> t''_n; U, V, V_ud, t_c unchanged (the maps of plans/jobsheet-singleband-tn and -full-tpp; L7h = t 2.08, t' -0.17,
t'' 0.19, t_n -0.54, t'_n 0.05, t''_n -0.07).  'custom': all terms from the flags (default 0, t = 1).  Flags --t, --tp,
--tpp, --tn, --tnp, --tnpp, --U, --V, --Vud, --tc override single terms of the preset (of the side's own parameters).
Open x and side h: the edge columns get the on-site energy delta eps_edge = w_bulk - w_a with w_a = U + sum over the
neighbours of a of (2 V + V_ud) (delta eps = V_ud + 2 V on the two edge columns of a cylinder; zero on a torus), the
particle-hole identity of tests/test_qcdmrg_lattice.py gate r4.  With it E_e(2L - N) = E_h(N) + C - w_bulk N exactly
(C = sum U + 2 sum_<ab> (2 V + V_ud)); every stage end of an h run also records E_e_equiv = <H> + C - w_bulk N and
N_e_equiv = 2 L - N, so h energies compare with e energies directly.  --no-edge: no delta eps (not the PH image).

Start: QCDMRG.init_determinants of the model's Neel determinant with holes (or doublons) in the middle columns
(RealSpaceHubbardModel.neel), plus --mix (default 1e-3) times a random MPS of bond dimension 4.

Ladders (M, alphas, Davidson tol of the alpha sweeps, maxit, Davidson tol of the closing sweeps): 'b2' (probe64's 2b-1
schedule, M = 250 .. 4000, plus M = 8000 with alphas 1e-5, 3e-6 and tol 1e-7); 'ramp' (one alpha sweep per M, for timing
and memory probes: M = 250, 500, 1000, 2000, 4000, 6000, 8000; 6000 with alpha 1e-5); 'smoke' (M = 64, 256, tol 1e-10,
for tests).  --mmin / --mmax cut the ladder.  Closing (alpha = 0) sweeps stop when the remainder estimate (the tail) is below max(--eps-stage, 0.05
|E(M_k) - E(M_{k-1})|) and Delta_1 <= 0.1 Delta_2 (at most --closing sweeps; --no-variance: the tail alone).  With the
last two differences d_{t-1} = E_{t-2} - E_{t-1}, d_t = E_{t-1} - E_t the tail is the geometric |d_t| r_t / (1 - r_t)
(r_t = d_t / d_{t-1} clipped to [0, 0.92]) if both are positive, else (a non-monotone, oscillating energy) the
oscillation amplitude max(|d_{t-1}|, |d_t|); probe64.py keeps the old rule (r = 0, so a zero tail, when the energy is not
monotone).  The pulse (alpha 1e-4, QCDMRG.pulse(measure=True)) gets kappa = clip((E_prev - E_now) / max(w_prev - w_now,
0.2 w_prev), 10, 1e4) from the previous stage end (w = disc_sum; 50 at the first stage; a pair across a branch change,
the previous pulse a BRANCH_JUMP or <S^2> moved by more than 0.5 or n(x) by more than --max-dnx (default 0.01, as in
extrapolate.py) at one rung, keeps the last valid kappa, and so does a previous stage at exact rank, disc_sum <= 1e-14,
as in probe64.kappa_calib).  --probe-last N: at the last stage of the ladder only N
alpha sweeps, then stop (no closing, no measurements; for the memory probe of a large M).

Records.  Header: all model parameters (RealSpaceHubbardModel.params with the edge eps), the preset and side, the e-side
parameters, the boundary conditions, theta_y, the chain order, the sector [n_up, n_down, 0], the ladder (the stages as
run), penalty, seed, mix, the start determinant, the device, the edc git SHA (EDC_GIT_SHA, else git rev-parse of the
package's repository, with a dirty flag) and the sha256 of this file.  Per sweep: E, the largest discarded weight, disc_sum,
the bond, Davidson residual and iterations, wall time, the pool peak of device memory (cupy's pool high water, an upper
bound of the device memory in use; peak_vram_gib, the running maximum over the run) and per sweep pool_used_gib
(cupy pool used_bytes at the end of the sweep: the arrays still referenced), pool_total_gib (total_bytes at the same
moment; the engine returns the cached free blocks to the device at the end of every sweep, so total is then close to
used), pool_used_hw_gib (the high water of used_bytes inside the sweep, sampled at the end of every timed GPU section,
eng.timers, so a transient between two samples is missed), pool_total_hw_gib (the same for total_bytes),
dev_used_hw_gib (the high water inside the sweep of the device memory in use, cudaMemGetInfo total - free: the pool
with its cached blocks plus the CUDA context and the cuBLAS / cuSOLVER work spaces, about 0.5-1 GiB above the pool;
QCDMRGGPU.mem_sample after every solve and split and at every timer update; hw_sample_seconds is the time the
sampling took), and the GPU time split (eng.timers: solve and inside it theta, layout, matvec,
transfer and the rest of Davidson; split and inside it pert (White's correction on the device) and split_host; env;
rebuild).  A sweep that raises (out of device memory, say) writes one line with error, and on the GPU where (the
step: half, p, solve / split / env), dev_used_hw_gib, dev_last_gib (the last mem_sample before the error), dev_total_gib,
maxsub and the pool fields, then the exception ends the run.  Per stage end (stage_end = M): E_dav (the last Davidson energy, of H + penalty S^2), H = <H>, S2, H_minus_dav,
nx (the rung density n(x)), var1, var2 (Delta_1, Delta_2 of the MPO H + penalty S^2; Delta_2 is the two-site estimate of
<H^2> - <H>^2, the full variance needs an MPO with D_W^2 channels and is not computed), disc, disc_sum, converged, the
pulse record (E before and after, drop, dnf = sum_x |dn(x)|, dS2, kappa, verdict3), tail and tail_kind (the last
closing remainder estimate and 'geometric' or 'oscillation'; None with fewer than three closing sweeps), dnx_max
(max_x |n_x - n_x(previous stage)|), E_e_equiv (h side), timings and the pool peak.

Stops (after writing why) on a NaN, an alpha = 0 sweep that raises E by more than max(1e-5, disc |E|) (disc: the
largest discarded weight of that sweep; truncated two-site sweeps on a 4x4 torus at M = 250-500 rise by 6e-5 to 4e-4
with disc ~ 1e-3, the alpha = 0 sweeps of an exact-rank run do not rise), a stage end with |<H> + penalty
<S^2> - E_Davidson| > 1e-7, a sweep slower than --max-sweep-s for its M, or a sweep with dev_used_hw_gib above
--max-vram-gib.  --maxsub: the Davidson subspace of the GPU engine (default 24; 2 maxsub vectors of theta's size on the
device), in the header.  The cached free blocks of cupy's pool also go back to the device at the start of every stage.  Exit code
1 if it stopped, 0 if the ladder completed.
"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import time

import numpy as np

import edc
from edc.qcdmrg.lattice import RealSpaceHubbardModel
from edc.qcdmrg.engine import QCDMRG
from edc.qcdmrg import obs
try:
    from edc.qcdmrg.gpu import QCDMRGGPU
except ImportError:                                                     # importable without cupy (static checks)
    QCDMRGGPU = None

TERMS = ('t', 'tp', 'tpp', 'tn', 'tnp', 'tnpp', 'U', 'V', 'Vud', 'tc')
# Lange's single-band parameters (units of t), electron side; L = Lange with t_n, N = t_n off; 5 = up to t', 7 = with t''
E_PRESETS = {
    'L5': dict(t=1.0, tp=0.07, tn=0.54, tnp=0.05, U=12.93, Vud=0.09, tc=0.09),
    'L7': dict(t=1.0, tp=0.07, tpp=-0.05, tn=0.54, tnp=0.05, tnpp=-0.07, U=12.93, Vud=0.09, tc=0.09),
    'N5': dict(t=1.0, tp=0.07, U=12.93, Vud=0.09, tc=0.09),
    'N7': dict(t=1.0, tp=0.07, tpp=-0.05, U=12.93, Vud=0.09, tc=0.09),
}
B2 = [(250, [1e-3, 1e-3, 3e-4, 1e-4], 1e-5, 24, 1e-5), (500, [3e-4, 1e-4, 3e-5], 1e-5, 30, 1e-6),
      (1000, [1e-4, 3e-5, 1e-5], 1e-6, 36, 1e-6), (2000, [1e-4, 3e-5, 1e-5, 3e-6], 1e-6, 40, 1e-7),
      (4000, [3e-5, 1e-5, 3e-6], 1e-7, 40, 1e-7), (8000, [1e-5, 3e-6], 1e-7, 40, 1e-7)]
RAMP = [(250, [1e-3], 1e-5, 24, 1e-5), (500, [1e-4], 1e-5, 30, 1e-6), (1000, [1e-4], 1e-6, 36, 1e-6),
        (2000, [3e-5], 1e-6, 40, 1e-7), (4000, [1e-5], 1e-7, 40, 1e-7), (6000, [1e-5], 1e-7, 40, 1e-7),
        (8000, [3e-6], 1e-7, 40, 1e-7)]
SMOKE = [(64, [1e-3, 1e-5], 1e-10, 400, 1e-10), (256, [1e-5], 1e-10, 400, 1e-10)]
LADDERS = dict(b2=B2, ramp=RAMP, smoke=SMOKE)
TIMERS = ('solve', 'theta', 'layout', 'matvec', 'transfer', 'split', 'pert', 'env', 'rebuild')


def full(P):
    return {k: float(P.get(k, 0.0)) for k in TERMS}


def ph_map(P):
    """The hole-side parameters of the electron-side ones P (all ten terms)."""
    Q = dict(P)
    Q.update(t=P['t'] + 2*P['tn'], tn=-P['tn'], tp=-P['tp'] - 2*P['tnp'], tnp=P['tnp'], tpp=-P['tpp'] - 2*P['tnpp'],
             tnpp=P['tnpp'])
    return Q


def model_params(name, over):
    """(side, e-side parameters, parameters of the run) of --model and the term overrides."""
    if name == 'custom':
        P = full(dict(t=1.0, **over))
        return 'e', P, P
    if len(name) != 3 or name[:2] not in E_PRESETS or name[2] not in 'eh':
        raise SystemExit(f'--model: L5e, L5h, L7e, L7h, N5e, N5h, N7e, N7h or custom, not {name}')
    e = full(E_PRESETS[name[:2]])
    run = dict(e if name[2] == 'e' else ph_map(e))
    run.update(over)
    return name[2], e, run


def ph_tables(Lx, Ly, P, pbc_x):
    """For the run parameters P on the geometry: w_a = U + sum_b (2 V + V_ud) per site, w_bulk = max_a w_a, the edge
    potential w_bulk - w_a and C = sum U + 2 sum_<ab> (2 V + V_ud), from the bond tables of the model itself."""
    m = RealSpaceHubbardModel(Lx, Ly, pbc_x=pbc_x, allow_su2_breaking=True, **P)
    wa = np.array(m.U, dtype=np.float64)
    C = float(np.sum(m.U))
    for d, f in ((m.V, 2.0), (m.Vud, 1.0)):
        for (a, b), v in d.items():
            wa[a] += f*v; wa[b] += f*v
            C += 2*f*v
    wb = float(wa.max())
    return wa, wb, wb - wa, C


def git_sha():
    if os.environ.get('EDC_GIT_SHA'):
        return dict(sha=os.environ['EDC_GIT_SHA'], source='EDC_GIT_SHA')
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(edc.__file__))))
    try:
        sha = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', root, 'status', '--porcelain', '--untracked-files=no'], capture_output=True,
                                    text=True, timeout=30).stdout.strip())
        return dict(sha=sha or None, dirty=dirty, source='git')
    except Exception as e:                                              # no git, no repository (a code tarball)
        return dict(sha=None, source=f'unavailable ({type(e).__name__})')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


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


def kappa_calib(prev, now, last_valid=None, max_ds2=0.5, max_dnx=0.01, w_min=1e-14):
    """probe64.kappa_calib with the rung density n(x) (max_x |dn_x|) in place of n_f: (kappa, last valid kappa, reason
    of a fallback or None).  As there, a previous stage at exact rank (disc_sum <= w_min) does not calibrate either (the
    denominator vanishes and kappa would only hit a clip bound): the last valid kappa (50 if there is none).  max_dnx
    (default 0.01) is the n(x) threshold of bench/dmrg/qcdmrg/extrapolate.py, calibrated on the 4x4 torus L7 runs only
    (M2 report, section 5): runs without a jump move n(x) by at most 2.4e-3 at one rung between stages, the S jump of L7h
    N15 (M = 1000 to 2000) by 2.1e-2."""
    why = []
    if prev.get('verdict3') == 'BRANCH_JUMP':
        why.append('previous stage BRANCH_JUMP')
    if abs(now['S2'] - prev['S2']) > max_ds2:
        why.append(f"<S^2> moved by {now['S2'] - prev['S2']:+.3f}")
    d = float(np.max(np.abs(np.asarray(now['nx']) - np.asarray(prev['nx']))))
    if d > max_dnx:
        why.append(f'n(x) moved by {d:.3f} at one rung')
    if prev['disc_sum'] <= w_min:
        why.append(f"previous stage at exact rank (disc_sum {prev['disc_sum']:.1e})")
    if why:
        return (last_valid if last_valid is not None else 50.0), last_valid, '; '.join(why)
    k = float(np.clip((prev['E'] - now['E'])/max(prev['disc_sum'] - now['disc_sum'], 0.2*prev['disc_sum'], 1e-300), 10.0, 1e4))
    return k, k, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--model', required=True, help='L5e L5h L7e L7h N5e N5h N7e N7h custom')
    for k in TERMS:
        ap.add_argument('--' + k, type=float, default=None)
    ap.add_argument('--Lx', type=int, required=True,
                    help='length: the open direction (periodic with --bc pbc_x); a 4-leg cylinder of length 16 is --Lx 16 --Ly 4')
    ap.add_argument('--Ly', type=int, required=True, help='circumference: the periodic direction (boundary twist --theta-y)')
    ap.add_argument('--bc', choices=['open', 'pbc_x'], default='open', help='x direction (y is periodic)')
    ap.add_argument('--theta-y', choices=['0', 'pi'], default='0')
    ap.add_argument('--order', choices=['snake', 'col'], default='snake')
    ap.add_argument('--nup', type=int, required=True)
    ap.add_argument('--ndn', type=int, required=True)
    ap.add_argument('--no-edge', action='store_true', help='h side with open x: no delta eps_edge')
    ap.add_argument('--ladder', choices=sorted(LADDERS), default='b2')
    ap.add_argument('--mmin', type=int, default=0)
    ap.add_argument('--mmax', type=int, default=4000)
    ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--mix', type=float, default=1e-3)
    ap.add_argument('--engine', choices=['gpu', 'cpu'], default='gpu')
    ap.add_argument('--resume', default=None, help='a checkpoint mps_M*.npz of the same model, sector and order')
    ap.add_argument('--closing', type=int, default=8)
    ap.add_argument('--eps-stage', type=float, default=1e-6)
    ap.add_argument('--max-dnx', type=float, default=0.01,
                    help='largest change of n(x) at one rung for a kappa pair (default 0.01, see extrapolate.py)')
    ap.add_argument('--no-pulse', action='store_true')
    ap.add_argument('--no-variance', action='store_true')
    ap.add_argument('--no-checkpoint', action='store_true')
    ap.add_argument('--probe-last', type=int, default=None)
    ap.add_argument('--max-sweep-s', default='250:600,500:600,1000:900,2000:1800,4000:3600,8000:7200')
    ap.add_argument('--max-vram-gib', type=float, default=75.0,
                    help='stop after a sweep with dev_used_hw_gib above this (an 80 GB H100 has about 79.2 GiB in all, '
                         'so 80 never stops a sweep there)')
    ap.add_argument('--maxsub', type=int, default=24, help='Davidson subspace of the GPU engine')
    ap.add_argument('--out', default='cyl_out')
    a = ap.parse_args(argv)
    gpu = a.engine == 'gpu'
    if gpu:
        import cupy as cp
        if QCDMRGGPU is None:
            raise SystemExit('--engine gpu: edc.qcdmrg.gpu is not importable')
    over = {k: getattr(a, k) for k in TERMS if getattr(a, k) is not None}
    side, Pe, P = model_params(a.model, over)
    pbc_x = a.bc == 'pbc_x'
    theta = np.pi if a.theta_y == 'pi' else 0.0
    L = a.Lx*a.Ly
    wa, wbulk, edge, C = ph_tables(a.Lx, a.Ly, P, pbc_x)
    eps = edge if (side == 'h' and not a.no_edge and np.any(edge != 0.0)) else None
    su2_break = P['Vud'] != P['tc']
    model = RealSpaceHubbardModel(a.Lx, a.Ly, pbc_x=pbc_x, theta_y=theta, eps=eps, allow_su2_breaking=su2_break, **P)
    nu, nd = a.nup, a.ndn
    N = nu + nd
    os.makedirs(a.out, exist_ok=True)
    ladder = [s for s in LADDERS[a.ladder] if a.mmin <= s[0] <= a.mmax]
    if not ladder:
        raise SystemExit('the ladder is empty between --mmin and --mmax')
    limits = {int(k): float(v) for k, v in (x.split(':') for x in a.max_sweep_s.split(','))}
    Cls = QCDMRGGPU if gpu else QCDMRG
    eng = Cls(model, nu, nd, 0, order=a.order, penalty=a.penalty, seed=a.seed, **(dict(maxsub=a.maxsub) if gpu else {}))
    pool = cp.get_default_memory_pool() if gpu else None
    t0 = time.time()
    if a.resume:
        load(eng, a.resume)
        start = dict(kind='resume', file=a.resume)
    else:
        dets = model.neel(nu, nd)
        eng.init_determinants(dets, mix=a.mix, M=4)
        start = dict(kind='neel', dets=dets, mix=a.mix)
    ph = None
    if side == 'h':
        ph = dict(w_bulk=wbulk, C=C, edge_eps=None if eps is None else [float(x) for x in eps], N_e_equiv=2*L - N,
                  const=C - wbulk*N, note='E_e(2L - N) = E_h(N) + C - w_bulk N' + ('' if eps is not None or pbc_x else
                                                                                   ' (not exact: --no-edge)'))
    head = dict(driver='run_cylinder.py', model=a.model, side=side, params_e=Pe, params=P, model_params=model.params,
                Lx=a.Lx, Ly=a.Ly, bc=a.bc, pbc_x=pbc_x, pbc_y=True, theta_y=a.theta_y, order=a.order, sector=[nu, nd, 0],
                N=N, L=L, K=model.K, ladder=a.ladder, stages=[list(s[:1]) + [list(s[1])] + list(s[2:]) for s in ladder],
                penalty=a.penalty, seed=a.seed, start=start, engine=a.engine, DW_max=max(eng.mpo.DW), ph=ph,
                maxsub=eng.maxsub if gpu else None,
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if gpu else None,
                edc_git=git_sha(), driver_sha256=sha256(os.path.abspath(__file__)), argv=vars(a))
    head = jsonable(head)
    log = open(os.path.join(a.out, 'sweeps.jsonl'), 'a')
    log.write(json.dumps(dict(header=head)) + '\n'); log.flush()
    print(json.dumps(head), flush=True)
    peak = [0.0]
    nsweep = [0]
    hw = [0.0, 0.0, 0.0]                              # used_bytes high water in the sweep, sampling time, total_bytes h.w.
    if gpu:
        class HWTimers(collections.defaultdict):                       # every eng.timers update samples the pool and device
            def __setitem__(self, k, v):
                super().__setitem__(k, v)
                t = time.perf_counter()
                hw[0] = max(hw[0], float(pool.used_bytes()))
                hw[2] = max(hw[2], float(pool.total_bytes()))
                eng.mem_sample()
                hw[1] += time.perf_counter() - t
        eng.timers = HWTimers(float, eng.timers)

    def mem():
        if gpu:
            peak[0] = max(peak[0], float(pool.total_bytes()))
        return peak[0]/2**30

    def pool_now():
        if not gpu:
            return {}
        used, total = float(pool.used_bytes()), float(pool.total_bytes())
        return dict(pool_used_gib=used/2**30, pool_total_gib=total/2**30, pool_used_hw_gib=max(hw[0], used)/2**30,
                    pool_total_hw_gib=max(hw[2], total)/2**30, dev_used_hw_gib=eng.dev_used_hw/2**30,
                    hw_sample_seconds=hw[1])

    def sweep(M, alpha, tol, maxit):
        t1 = time.time()
        tm0 = dict(eng.timers) if gpu else {}
        if gpu:
            hw[0], hw[1], hw[2] = float(pool.used_bytes()), 0.0, float(pool.total_bytes())
        try:
            eng.run([(M, 1, alpha)], tol=tol, maxit=maxit)
        except BaseException as e:                                     # recorded, then raised again (the run ends)
            err = dict(i=nsweep[0], M=M, alpha=alpha, error=f'{type(e).__name__}: {e}'[:1000], seconds=time.time() - t1,
                       elapsed=time.time() - t0)
            if gpu:
                err.update(where=eng.where, dev_last_gib=eng.dev_last/2**30,
                           dev_total_gib=eng.dev_total/2**30, maxsub=eng.maxsub, **pool_now())
            log.write(json.dumps(jsonable(err)) + '\n'); log.flush()
            print(f"sweep {nsweep[0]} failed: M {M} alpha {alpha:.0e} " + json.dumps(jsonable(err)), flush=True)
            raise
        r = eng.log[-1]
        row = dict(i=nsweep[0], M=M, alpha=alpha, penalty=eng.penalty, E=r['E'], disc=r['disc'], disc_sum=r['disc_sum'], D=r['D'],
                   maxdim=r['maxdim'], res=r['res'], its=r['its'], tol=tol, maxit=maxit, multiplet_extra=r['multiplet_extra'],
                   eta_max=r['eta_max'], n_act_mid=r['n_act'][model.K//2], bond=[int(b.dims.sum()) for b in eng.bonds],
                   seconds=time.time() - t1, peak_vram_gib=mem(), elapsed=time.time() - t0, **pool_now())
        if gpu:
            tm = {k: eng.timers.get(k, 0.0) - tm0.get(k, 0.0) for k in TIMERS}
            tm['davidson_other'] = tm['solve'] - tm['theta'] - tm['layout'] - tm['matvec'] - tm['transfer']
            tm['split_host'] = tm['split'] - tm['pert']
            row['t'] = tm
        nsweep[0] += 1
        log.write(json.dumps(jsonable(row)) + '\n'); log.flush()
        print(f"sweep {row['i']}: M {M} alpha {alpha:.0e} E {row['E']:.12f} disc {row['disc']:.1e} D {row['D']} res {row['res']:.1e} "
              f"its {row['its']} {row['seconds']:.1f} s, pool peak {row['peak_vram_gib']:.1f} GiB" +
              (f" (used {row['pool_used_gib']:.1f}, total {row['pool_total_gib']:.1f}, used high water "
               f"{row['pool_used_hw_gib']:.1f}, total high water {row['pool_total_hw_gib']:.1f}, device high water "
               f"{row['dev_used_hw_gib']:.1f} GiB)" if gpu else ''), flush=True)
        if gpu:
            print('    time: ' + ', '.join(f'{k} {v:.2f}' for k, v in row['t'].items()), flush=True)
        return row

    def bad(row, M):
        if not np.isfinite(row['E']):
            return 'NaN energy'
        if row['seconds'] > limits.get(M, 1e9):
            return f'sweep {row["seconds"]:.0f} s > {limits[M]:.0f} s at M = {M}'
        if row.get('dev_used_hw_gib', 0.0) > a.max_vram_gib:
            return f'device memory high water {row["dev_used_hw_gib"]:.1f} GiB'
        return None

    stop, hist, stages = None, [], []
    prevst, kappa_valid = None, None
    for istage, (M, alphas, tol, maxit, tolc) in enumerate(ladder):
        last = istage == len(ladder) - 1
        if gpu:
            eng.release_pool()                                         # the cached blocks of the last stage's measurements
        tst = time.time()
        for al in alphas[:a.probe_last] if (last and a.probe_last) else alphas:
            row = sweep(M, al, tol, maxit)
            stop = bad(row, M)
            if stop:
                break
        if last and a.probe_last:
            stages.append(jsonable(dict(stage_end=M, probe=True, sweeps=a.probe_last, peak_vram_gib=mem(),
                                        seconds=time.time() - tst)))
            log.write(json.dumps(stages[-1]) + '\n'); log.flush()
            break
        Ec, converged, var, rem, kind = [], False, None, None, None
        for i in range(a.closing if not stop else 0):
            row = sweep(M, 0.0, tolc, maxit)
            Ec.append(row['E'])
            stop = bad(row, M)
            rise_tol = max(1e-5, row['disc']*abs(row['E']))              # a truncated sweep may rise by about disc |E|
            if not stop and len(Ec) >= 2 and Ec[-1] > Ec[-2] + rise_tol:
                stop = f'alpha = 0 sweep raised E by {Ec[-1] - Ec[-2]:.2e} (> {rise_tol:.1e})'
            if stop:
                break
            if len(Ec) >= 3:
                d1_, d0_ = Ec[-2] - Ec[-1], Ec[-3] - Ec[-2]
                if d0_ > 0 and d1_ > 0:
                    r_ = min(d1_/d0_, 0.92)
                    rem, kind = abs(d1_)*r_/(1.0 - r_), 'geometric'
                else:                                                   # not monotone: the oscillation amplitude
                    rem, kind = max(abs(d0_), abs(d1_)), 'oscillation'
                thr = max(a.eps_stage, 0.05*abs(hist[-1][0] - row['E'])) if hist else a.eps_stage
                if rem < thr:
                    if a.no_variance:
                        converged = True
                        break
                    t1 = time.time()
                    var = eng.variance()
                    print(f"  closing: tail ({kind}) {rem:.1e} < {thr:.1e}, Delta_1 {var[0]:.3e}, Delta_2 {var[1]:.3e} "
                          f"({time.time() - t1:.1f} s)", flush=True)
                    if var[0] <= 0.1*var[1]:
                        converged = True
                        break
        stage = dict(stage_end=M, penalty=eng.penalty, converged=converged, closing_sweeps=len(Ec), tail=rem, tail_kind=kind)
        if not stop and not a.no_pulse and len(eng.log) >= 2 and eng.log[-1]['alpha'] == 0.0 and eng.log[-2]['alpha'] == 0.0:
            t1 = time.time()
            kappa, kskip = 50.0, None
            if prevst is not None:
                now = dict(E=eng.log[-1]['E'], disc_sum=eng.log[-1]['disc_sum'], S2=eng.s2(), nx=obs.rung_density(eng))
                kappa, kappa_valid, kskip = kappa_calib(prevst, now, kappa_valid, 0.5, a.max_dnx)
            pr = eng.pulse(M, alpha=1e-4, closing=a.closing, etol=max(1e-10, 0.1*eng.log[-1]['disc']), tol=tolc, maxit=maxit,
                           converged=converged, kappa=kappa, measure=True)
            stage['pulse'] = dict(pr, seconds=time.time() - t1)
            if kskip:
                stage['pulse']['kappa_fallback'] = kskip
            print(f"  pulse at M {M}: {pr['E_before']:.12f} -> {pr['E_after']:.12f}, drop {pr['drop']:+.2e}, kappa "
                  f"{pr['kappa']:.0f}, dn(x) sum {pr['dnf']:.3e}, d<S^2> {pr['dS2']:+.2e}: {pr['verdict3']}", flush=True)
        if not stop and not a.no_variance:
            t1 = time.time()
            var = eng.variance()                                       # of the final state of the stage
            stage.update(var1=var[0], var2=var[1], var_seconds=time.time() - t1)
        if not stop:
            t1 = time.time()
            Eh, s2 = eng.energy(), eng.s2()
            nx = obs.rung_density(eng)
            pen_s2 = eng.penalty*s2
            stage.update(E_dav=eng.log[-1]['E'], H=Eh, S2=s2, H_minus_dav=Eh + pen_s2 - eng.log[-1]['E'], nx=nx,
                         disc=eng.log[-1]['disc'], disc_sum=eng.log[-1]['disc_sum'], measure_seconds=time.time() - t1)
            if stages and 'nx' in stages[-1]:
                d = np.abs(np.asarray(nx) - np.asarray(stages[-1]['nx']))
                stage.update(dnx_max=float(d.max()), dnx_sum=float(d.sum()))
            if ph is not None:
                stage.update(E_e_equiv=Eh + ph['const'], N_e_equiv=ph['N_e_equiv'])
            hist.append((eng.log[-1]['E'], eng.log[-1]['disc_sum']))
            prevst = dict(E=hist[-1][0], disc_sum=hist[-1][1], S2=s2, nx=nx, verdict3=stage.get('pulse', {}).get('verdict3'))
            if abs(stage['H_minus_dav']) > 1e-7:
                stop = f'|<H> + penalty <S^2> - E_Davidson| = {abs(stage["H_minus_dav"]):.1e} at the end of M = {M}'
            if not a.no_checkpoint:
                save(eng, os.path.join(a.out, f'mps_M{M}.npz'))
            print(f"stage M {M}: E_Davidson {stage['E_dav']:.12f} <H> {Eh:.12f} <S^2> {s2:.4e} n(x) "
                  f"{' '.join(f'{v:.4f}' for v in nx)}" + (f" Delta_2 {stage['var2']:.3e}" if 'var2' in stage else '') +
                  (f" E_e_equiv {stage['E_e_equiv']:.12f}" if 'E_e_equiv' in stage else ''), flush=True)
        stage.update(seconds=time.time() - tst, peak_vram_gib=mem())
        stages.append(jsonable(stage))
        log.write(json.dumps(stages[-1]) + '\n'); log.flush()
        if stop:
            break
    end = dict(end=True, stop=stop, elapsed=time.time() - t0, peak_vram_gib=mem(), sweeps=nsweep[0])
    log.write(json.dumps(end) + '\n')
    log.close()
    with open(os.path.join(a.out, 'result.json'), 'w') as f:
        json.dump(dict(header=head, stages=stages, end=end), f, indent=1)
    print(f'done: {"stopped: " + stop if stop else "complete"}, {time.time() - t0:.0f} s, pool peak {mem():.1f} GiB', flush=True)
    return 1 if stop else 0


if __name__ == '__main__':
    raise SystemExit(main())
