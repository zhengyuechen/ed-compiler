#!/usr/bin/env python3
"""External opponent of the DMRG GPU benchmark: YASTN (https://github.com/yastn/yastn, SciPost Phys. Codebases 52),
U(1)-symmetric DMRG of a spin-1/2 Heisenberg model given as a bond list, on a snake = the numbering of the file.

    python yastn_kagome.py <bonds file> <maxdim> <backend: np|torch> <device: cpu|cuda> [2*S_z, default 0] [nsweeps, default 12]

bonds file: first line N, then "i j J" (sites from 0);  H = sum_bonds J S_i.S_j.
2*S_z may be a comma list ("0,2"): the sectors are run one after another in one process (imports and the MPO are paid once).
Mirrors bench/dmrg_gpu/itensor_kagome.jl: one line per sweep (energy, seconds, largest bond), then a "summary:" line, and a
header saying what was actually used (symmetry, dtype, backend, device).

Follows the authors' benchmark (yastn_benchmarks/bench_dmrg.py): operators from yastn.operators (here Spin12, sym='U1'),
MPO from mps.Hterm + mps.generate_mpo, ONE dmrg_ generator per state (iterator_step=1) whose opts_svd["D_total"] and
yastn.Method are changed between sweeps, opts_eigs = {'hermitian': True, 'ncv': 3, 'which': 'SR'}, tensordot_policy
'no_fusion', precompute=False, no SVD tolerance.  YASTN's DMRG has no noise term / subspace expansion.

Schedule and options (environment variables; a comma list gives one value per sweep, the last value repeats):
  YN_DIMS        bond dimension D_total per sweep, capped at <maxdim>.  Default = the ramp of the ITensor script:
                 min(maxdim,100) x2, min(maxdim,400) x2, then maxdim.  (The authors' own ramp, four sweeps per level, is
                 YN_DIMS=10,10,10,10,32,32,32,32,64,64,64,64,128,... with nsweeps = 44.)
  YN_METHOD      2site (default) | 1site | comma list per sweep | an integer k: sweeps 1..k 2site, later sweeps 1site
  YN_KRYLOV      ncv of yastn.eigs = size of the Lanczos space per local problem (default 3, the library/benchmark value;
                 eigs has no restart and its `tol` is not implemented, so this is the only eigensolver knob).  The
                 Lanczos vectors are not re-orthogonalised: with ncv of about 8 or more the state can come out of a
                 sweep not normalised, and dmrg_'s energy <psi|H|psi> is then wrong by the factor <psi|psi> (seen on
                 18 sites; not seen with ncv = 3).  The script therefore computes <psi|psi> after every sweep,
                 prints E = <psi|H|psi>/<psi|psi> (equal to dmrg_'s energy when the norm is 1) and adds a WARNING
                 with dmrg_'s own number when the norm is off; the summary E is mps.vdot(psi, H, psi)/<psi|psi>.
  YN_CUTOFF      `tol` of the truncation: singular values below tol * (largest one) are dropped.  Default: not set
                 (authors' benchmark).  Not the same quantity as ITensor's cutoff (a discarded weight).
  YN_TOL         energy_tol of dmrg_: stop when the energy changes by less than this in one sweep (default: not set)
  YN_SCHMIDT_TOL Schmidt_tol of dmrg_ (default: not set)
  YN_POLICY      tensordot_policy: no_fusion (default, as in the benchmark) | fuse_contracted | fuse_to_matrix
  YN_PRECOMPUTE  0 (default) | 1: `precompute` of dmrg_ (other contraction order with stored partial diagrams)
  YN_SVD_ON_CPU  auto (default: 1 on cuda, 0 on cpu; the authors run the SVDs of GPU runs on the host) | 0 | 1
  YN_SVD_DRIVER  torch on cuda with YN_SVD_ON_CPU=0 only: cusolver driver gesvd (library default) | gesvdj | gesvda
  YN_SVD_FALLBACK 1 (default) | 0.  torch backends only.  YASTN's torch SVD calls torch.linalg.svd block by block and has
                 no fallback when LAPACK's gesdd does not converge (seen on macOS in the tests of this script); the numpy
                 backend retries such a block with gesvd (backend_np.safe_svd).  With 1 this script gives the torch
                 backend the same retry (scipy gesvd on the host, for the failed block only) instead of ending the run;
                 the number of retried blocks is printed on every summary line.  0 = the library unchanged.
  YN_CONFIG      further yastn.make_config options, "key=value,key=value" (e.g. lazy_threshold=0,meta_tensordot_policy=cpu)
  YN_INIT        random (default: mps.random_mps in the requested sector, D_total = YN_INIT_D, default 20) | neel
                 (product state up/down/..., with |2*S_z|/2 spins turned; the benchmark's kind of start)
  YN_SEED        seed of the backend's random numbers (default 0)
  YN_STATES      1 (default) | 2 ...: further states of the same sector with dmrg_(project=[(penalty, lower state), ...])
  YN_PENALTY     penalty of `project` (default 100, the library default; must exceed the gap).  For a projected state
                 the per-sweep E is dmrg_'s number, <H> + penalty * |<lower state|psi>|^2; the summary E is <H> alone.
  YN_THREADS     number of CPU threads (sets OMP/MKL/OPENBLAS/VECLIB variables before numpy is imported, and torch's)
backend may also be torch_cutensor (YASTN's cuTENSOR path; needs third_party/TAPP-torch built; not tested by this script's author).

Clock: wall clock; with torch on cuda, torch.cuda.synchronize() is called before every reading.  The time of sweep 1
contains what dmrg_ does before its first sweep (canonisation of the start state, all environments, first energy).
"elapsed" and "total" are the sum of the sweep times of that state: the norm check and the printing between two
sweeps, and the checks behind the summary line, are outside the clock.
"""
import os
import sys
import time

T_PROC = time.time()                                     # start of this script (interpreter start-up is not counted)

if len(sys.argv) < 5 or sys.argv[3] not in ('np', 'torch', 'torch_cutensor') or sys.argv[4] not in ('cpu', 'cuda'):
    sys.exit(__doc__)
FILE, MAXD, BACKEND, DEVICE = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
SECTORS = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else '0').split(',')]
NSW = int(sys.argv[6]) if len(sys.argv) > 6 else 12
if BACKEND == 'np' and DEVICE != 'cpu':
    sys.exit('the numpy backend runs on the cpu only')

THREADS = os.environ.get('YN_THREADS')
if THREADS:                                              # must be set before numpy / torch are imported
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[v] = THREADS

import numpy as np                                       # noqa: E402
import yastn                                             # noqa: E402
import yastn.tn.mps as mps                               # noqa: E402

torch = None
if BACKEND != 'np':
    import torch
    if THREADS:
        torch.set_num_threads(int(THREADS))
    if DEVICE == 'cuda' and not torch.cuda.is_available():
        sys.exit('device cuda requested, but torch.cuda.is_available() is False')
CUDA = DEVICE == 'cuda'
N_FALLBACK = [0]
if torch is not None and os.environ.get('YN_SVD_FALLBACK', '1') == '1':
    import scipy.linalg
    from yastn.backend.linalg import torch_svd_gesdd as _gesdd
    _svd_forward = _gesdd.SVDGESDD.forward

    def _svd_forward_retry(A, *args):
        try:
            return _svd_forward(A, *args)
        except torch.linalg.LinAlgError:
            N_FALLBACK[0] += 1
            U, S, Vh = scipy.linalg.svd(A.detach().cpu().numpy(), full_matrices=False, lapack_driver='gesvd')
            return tuple(torch.as_tensor(x, dtype=d, device=A.device) for x, d in ((U, A.dtype), (S, A.real.dtype), (Vh, A.dtype)))

    _gesdd.SVDGESDD.forward = staticmethod(_svd_forward_retry)
    SVD_FALLBACK = True
else:
    SVD_FALLBACK = False


def now():
    """ Wall clock; on cuda, wait for the device first. """
    if CUDA:
        torch.cuda.synchronize()
    return time.time()


def envlist(name, default, conv):
    return [conv(x) for x in os.environ[name].split(',')] if os.environ.get(name) else default


def pad(v, n):
    return [v[min(i, len(v) - 1)] for i in range(n)]


def envfloat(name):
    return float(os.environ[name]) if os.environ.get(name) else None


def autovalue(x):
    for conv in (int, float):
        try:
            return conv(x)
        except ValueError:
            pass
    return {'True': True, 'False': False, 'None': None}.get(x, x)


try:
    VERSION = yastn.__version__
except AttributeError:
    from importlib.metadata import version as _version
    VERSION = _version('yastn')
T_IMPORT = time.time() - T_PROC

# ---------------------------------------------------------------- schedule
dims = envlist('YN_DIMS', [min(MAXD, 100)] * 2 + [min(MAXD, 400)] * 2 + [MAXD] * max(NSW - 4, 1), int)
dims = [min(d, MAXD) for d in pad(dims, NSW)]
m = os.environ.get('YN_METHOD', '2site')
if m.isdigit():
    methods = ['2site' if sw <= int(m) else '1site' for sw in range(1, NSW + 1)]
else:
    methods = pad(m.split(','), NSW)
if any(x not in ('1site', '2site') for x in methods):
    sys.exit('YN_METHOD: 2site | 1site | comma list of these | switch sweep (integer)')
NCV = int(os.environ.get('YN_KRYLOV', '3'))
CUTOFF, ETOL, STOL = envfloat('YN_CUTOFF'), envfloat('YN_TOL'), envfloat('YN_SCHMIDT_TOL')
POLICY = os.environ.get('YN_POLICY', 'no_fusion')
PRECOMPUTE = os.environ.get('YN_PRECOMPUTE', '0') == '1'
s = os.environ.get('YN_SVD_ON_CPU', 'auto')
SVD_ON_CPU = CUDA if s == 'auto' else s == '1'
DRIVER = os.environ.get('YN_SVD_DRIVER')
INIT, INIT_D = os.environ.get('YN_INIT', 'random'), int(os.environ.get('YN_INIT_D', '20'))
SEED = int(os.environ.get('YN_SEED', '0'))
NSTATES = int(os.environ.get('YN_STATES', '1'))
PENALTY = float(os.environ.get('YN_PENALTY', '100'))
extra = dict(kv.split('=', 1) for kv in os.environ['YN_CONFIG'].split(',')) if os.environ.get('YN_CONFIG') else {}
extra = {k: autovalue(v) for k, v in extra.items()}

# ---------------------------------------------------------------- operators and MPO
t1 = now()
ops = yastn.operators.Spin12(sym='U1', backend=BACKEND, default_device=DEVICE, default_dtype='float64',
                             tensordot_policy=POLICY, **extra)          # U(1) charge of a site = 2 S_z = +1 / -1
ops.random_seed(SEED)
np.random.seed(SEED)                                     # random_mps draws the virtual charge sectors with numpy
sz, sp, sm = ops.sz(), ops.sp(), ops.sm()
with open(FILE) as f:
    rows = [ln.split() for ln in f if ln.strip()]
N = int(rows[0][0])
bonds = [(int(r[0]), int(r[1]), float(r[2])) for r in rows[1:]]
terms = []
for i, j, J in bonds:
    terms += [mps.Hterm(J, [i, j], [sz, sz]), mps.Hterm(J / 2, [i, j], [sp, sm]), mps.Hterm(J / 2, [i, j], [sm, sp])]
I = mps.product_mpo(ops.I(), N)
H = mps.generate_mpo(I, terms)                           # YASTN's generator; compresses with SVDs (tol 1e-13)
T_MPO = now() - t1

print(f"YASTN {VERSION}: N = {N}, bonds = {len(bonds)}, 2 S_z = {SECTORS}, maxdim = {MAXD}, states per sector = {NSTATES}, "
      f"symmetry = {ops.config.sym.SYM_ID} S_z (block sparse), dtype = {H[N // 2].yastn_dtype}, "
      f"backend = {ops.config.backend.BACKEND_ID}, device = {H[N // 2].device}, MPO bond dimension = {max(H.get_bond_dimensions())}")
lib = f"numpy {np.__version__}" + (f", torch {torch.__version__}, torch threads {torch.get_num_threads()}" if torch else "")
if CUDA:
    lib += f", GPU {torch.cuda.get_device_name(0)}"
print(f"libraries: {lib}, python {sys.version.split()[0]}, YN_THREADS = {THREADS or 'not set'}")
print(f"schedule: dims {dims} | method {methods} | eigs ncv {NCV} (hermitian, which SR) | svd tol {CUTOFF} | "
      f"energy_tol {ETOL} | Schmidt_tol {STOL}")
print(f"options: tensordot_policy {ops.config.tensordot_policy} | precompute {PRECOMPUTE} | svd_on_cpu {SVD_ON_CPU} | "
      f"svd driver {DRIVER or 'default'} | svd retry with gesvd {'on' if SVD_FALLBACK else 'off'} | init {INIT}" + (f" (D_total {INIT_D})" if INIT == 'random' else "")
      + f" | seed {SEED} | penalty {PENALTY:g} | extra config {extra or 'none'}")
print(f"startup: imports {T_IMPORT:.2f} s | operators + MPO {T_MPO:.2f} s", flush=True)


def initial_state(tsz):
    """ Start state with total charge 2 S_z = tsz. """
    if (N + tsz) % 2 or abs(tsz) > N:
        sys.exit(f'2 S_z = {tsz} is not possible on {N} spins 1/2')
    if INIT == 'neel':
        up = [n % 2 == 0 for n in range(N)]              # up, down, up, ... then turn spins until 2 S_z = tsz
        more = (N + tsz) // 2 - sum(up)                  # number of up spins still missing (negative: too many)
        for n in [n for n in range(N) if up[n] == (more < 0)][:abs(more)]:
            up[n] = more > 0
        psi = mps.product_mps([ops.vec_z(1 if u else -1) for u in up], N)
    else:
        psi = mps.random_mps(I, n=tsz, D_total=INIT_D)
    return psi


def total_2sz(psi):
    return sum(float(np.real(complex(v))) for v in mps.measure_1site(psi, ops.z(), psi).values())


def norm2(psi):
    return float(np.real(complex(mps.vdot(psi, psi))))


def run(psi, tsz, state, project):
    """ All sweeps for one state; returns (<H>/<psi|psi>, <psi|psi>, seconds of the sweeps). """
    label = f"2Sz={tsz} state {state}"
    opts_svd = {'D_total': dims[0], 'svd_on_cpu': SVD_ON_CPU}
    if CUTOFF is not None:
        opts_svd['tol'] = CUTOFF
    if DRIVER:
        opts_svd['driver'] = DRIVER
    opts_eigs = {'hermitian': True, 'ncv': NCV, 'which': 'SR'}
    method = yastn.Method(methods[0])
    total, used = 0.0, (dims[0], methods[0])
    ts = now()
    gen = mps.dmrg_(psi, H, project=project or None, method=method, energy_tol=ETOL, Schmidt_tol=STOL, max_sweeps=NSW,
                    iterator_step=1, opts_eigs=opts_eigs, opts_svd=opts_svd, precompute=PRECOMPUTE)
    for info in gen:
        dt = now() - ts
        total += dt                                      # the clock stops here: the check below is not YASTN's work
        raw, sw = float(info.energy), info.sweeps        # dmrg_'s energy is <psi|H|psi>, right only if <psi|psi> = 1
        n2 = norm2(psi)
        warn = "" if abs(n2 - 1) < 1e-9 else f" | WARNING <psi|psi> = {n2:.9f}, dmrg_ reported E = {raw:.10f}"
        print(f"  sweep {sw:2d} D={used[0]:5d}: E = {raw / n2:.10f} | {dt:8.2f} s (elapsed {total:9.2f}) | "
              f"largest bond {max(psi.get_bond_dimensions())} | {label} {used[1]}{warn}", flush=True)
        if sw < NSW:                                     # settings of the next sweep, read by the generator
            used = (dims[sw], methods[sw])
            opts_svd['D_total'] = used[0]
            method.update_(used[1])
        ts = now()
    n2 = norm2(psi)
    quotient = float(np.real(complex(mps.vdot(psi, H, psi)))) / n2
    print(f"summary: E = {quotient:.10f} total {total:.1f} s | {label} | sweeps {sw} | largest bond "
          f"{max(psi.get_bond_dimensions())} | dmrg_ reported E = {raw:.10f}, <psi|psi> - 1 = {n2 - 1:.1e}, "
          f"measured 2 S_z = {total_2sz(psi) / n2:.6f}"
          + (f" | SVD blocks retried so far {N_FALLBACK[0]}" if SVD_FALLBACK else ""), flush=True)
    return quotient, n2, total


results, t_sweeps = {}, 0.0
for tsz in SECTORS:
    found = []                                           # (state, <psi|psi>) of this sector
    for state in range(NSTATES):
        t1 = now()
        psi = initial_state(tsz)
        t_init = now() - t1
        first = not results
        print(f"--- 2 S_z = {tsz}, state {state}: initial state {t_init:.2f} s"
              + (f" | before the first sweep in total {now() - T_PROC:.2f} s (imports, MPO, initial state)" if first else "")
              + (f" | project out {len(found)} lower state(s)" if found else ""), flush=True)
        energy, n2, total = run(psi, tsz, state, [(PENALTY, st) for st, _ in found])
        t_sweeps += total
        results[(tsz, state)] = energy
        for k, (st, m2) in enumerate(found):
            ov = float(np.real(complex(mps.vdot(st, psi)))) / (m2 * n2) ** 0.5
            print(f"overlap: 2Sz={tsz} <state {k}|state {state}> = {ov:+.3e} | "
                  f"E({state}) - E({k}) = {energy - results[(tsz, k)]:.10f}", flush=True)
        found.append((psi, n2))
if len(results) > 1:                                     # from the checked quotients <H>/<psi|psi>
    print("energies: " + " | ".join(f"2Sz={a} state {b}: {e:.10f}" for (a, b), e in results.items()))
    for a in SECTORS[1:]:
        print(f"gap: E(2Sz={a}) - E(2Sz={SECTORS[0]}) = {results[(a, 0)] - results[(SECTORS[0], 0)]:.10f}")
print(f"all runs: sweeps {t_sweeps:.1f} s | whole script {now() - T_PROC:.1f} s")
