#!/usr/bin/env python3
"""Finite-temperature Lanczos (FTLM) over every S_z sector and every symmetry block of a spin-1/2 cluster: the input of
the thermodynamics (thermo_post.py).  Sectors N_up >= N/2 only (S_z -> -S_z is added by the post-processing); blocks
from edc.hubbard.sym.sectors (complete, with multiplicities; spin flip at S_z = 0); engine edc.ed.sub.SubEngine on one
device, stored connectivity where it fits, the on-the-fly product otherwise.
  blocks up to --dense states: the whole block is built column by column and diagonalised (exact);
  larger blocks: R random vectors, NL Lanczos steps each, K chains per pass (K = the largest of 8, 4, 2 that fits).
R depends on M = N_up - ceil(N/2) (large sectors need few vectors): --R '0:8,1:4,2:2,9:8' means R = 8 at M = 0, 4 at M = 1,
2 for M = 2..8, 8 from M = 9 on.
One checksummed JSON line per block is appended to --out. Resume only with the same model and sampling settings.
Use a separate --out for each concurrent writer. The scheduling slice and time limits can change on restart.
Odd N: sectors N_up >= (N+1)/2; every one has a mirror image, none has spin flip.
Recurrence per chain: u <- u + H v; alpha = <v|u>; u <- u - alpha v; beta = |u|; (v, u) <- (u/beta, -beta v).

--alpha a: XXZ model, H = sum_shells J_s sum_bonds [S^z S^z + a (S^x S^x + S^y S^y)] (a = 1: Heisenberg; a < 1: Ising side).
--disorder SIGMA: weak bond disorder, nearest-neighbour bond b scaled as a whole, J_1 (1 + delta_b) [S^z S^z + a (...)],
delta_b = sqrt(3) SIGMA u_b with base draws u_b uniform in [-1, 1] from realization --draw of --draw-seed (the same u_b for
every SIGMA; bonds in the order of LatticeCluster.bonds(1)); no lattice symmetry (as --nosym); every record carries
sigma, draw, the bonds and u_b.  The start vectors depend on the draw (and --seed), not on SIGMA.
KIND triangular-bilayer with VECTORS A1,A2 (--nosym): two tori stacked AA, sites l Nc + i; in-plane bonds as the torus,
interlayer pairs from --couplings FILE ([[i, j, Jz, Jxy], ...]).
KIND triangular-cylinder with VECTORS W,L: open triangular cylinder (YC W x L: W sites around, periodic and untwisted
along a2, L columns along a1, open), symmetry T_y and inversion (edc.lattice.clusters.TriangularCylinder).
--nosym: plain S^z basis (identity group): one block per sector, spin-flip parity at S^z = 0.
--bond-scale FILE (with --nosym): JSON list [[i, j, s], ...]; nearest-neighbour bond (i, j) multiplied by s as a whole
(both S^z S^z and the transverse part; s = 0 removes it, all bonds of a site at 0 leave a free spin); others keep s = 1.

Usage: thermo_run.py <kind> <A1x,A1y,A2x,A2y> <J1[,J2,..]> --out file.jsonl [--NL 160] [--R spec] [--nup a:b]
                     [--part i/n] [--device gpu|cpu] [--dense 2000] [--max-seconds S] [--alpha 1]
                     [--nosym] [--disorder SIGMA --draw r [--draw-seed s]]"""
import sys, os, json, time, math, argparse
import fcntl
from thermo_records import encode, identity, read_records, stream_origin
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.sub as edc_sub

ap = argparse.ArgumentParser()
ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J')
ap.add_argument('--out', required=True); ap.add_argument('--NL', type=int, default=160)
ap.add_argument('--R', default='0:8,1:4,2:2,9:8'); ap.add_argument('--nup', default='')
ap.add_argument('--part', default='0/1'); ap.add_argument('--device', default='gpu', choices=['cpu', 'gpu'])
ap.add_argument('--dense', type=int, default=2000); ap.add_argument('--max-seconds', type=float, default=1e18)
ap.add_argument('--list', action='store_true', help='print the work list of this part and stop')
ap.add_argument('--alpha', type=float, default=1.0)
ap.add_argument('--engine', default='sub', choices=['sub', 'layout', 'auto'],
                help='sub: edc_sub.SubEngine (stored where it fits); layout: edc_glayout.LayoutEngine for every Lanczos block; '
                     'auto: LayoutEngine for blocks above --layout-min states when the cluster admits a sublattice layout')
ap.add_argument('--layout-min', type=float, default=2e6)
ap.add_argument('--zz', default='', metavar='FILE',
                help='extra S^z S^z couplings, one line "i j V" per pair (LatticeCluster site numbers), added to the model: '
                     'long-range terms such as dipolar ones; a pair that already has a bond adds V to its J_z')
ap.add_argument('--dry-modes', type=float, default=0.0, metavar='GIB',
                help='print, for every block of this part that would use the layout engine, the device bytes of each mode and the '
                     'mode chosen with GIB free on the card, keeping 4 or 2 vectors; sizes only (no basis, no device), then stop')
ap.add_argument('--real-form', action='store_true',
                help='layout engine: hold a complex block in its real form where the block has one (half the rows and memory; the weight counts its levels)')
ap.add_argument('--seed', type=int, default=0, help='start-vector stream: 0 reproduces earlier runs, any other value gives independent chains')
ap.add_argument('--nosym', action='store_true', help='no lattice symmetry: one block per S^z sector (spin flip at S^z = 0)')
ap.add_argument('--disorder', type=float, default=None, metavar='SIGMA',
                help='random nearest-neighbour bonds J_1 (1 + sqrt(3) SIGMA u_b), u_b uniform in [-1, 1] (implies --nosym)')
ap.add_argument('--draw', type=int, default=0, help='--disorder: realization index (base draws u_b)')
ap.add_argument('--draw-seed', type=int, default=20261208, help='--disorder: seed of the base draws')
ap.add_argument('--bond-scale', default='', metavar='FILE',
                help='JSON list of [i, j, s]: nearest-neighbour bond (i, j) scaled as a whole, s J_1 [S^z S^z + a (...)]; '
                     'bonds not listed keep s = 1 (requires --nosym; the record carries the list)')
ap.add_argument('--couplings', default='', metavar='FILE',
                help='JSON list of [i, j, Jz, Jxy]: extra pairs J_z S^z S^z + J_xy (S^x S^x + S^y S^y) added to the model '
                     '(requires --nosym), e.g. the interlayer couplings of KIND triangular-bilayer')
ap.add_argument('--deadline-seconds', type=float, default=0.0,
                help='skip a block that, at the slowest rate (seconds per state and chain) of the large blocks timed so far, would end later than this many seconds after the start; the first block of a run always starts (0: off)')
args = ap.parse_args()
if args.disorder is not None and args.bond_scale:
    ap.error('--bond-scale cannot be combined with --disorder')
if args.NL < 1 or args.dense < 0 or args.seed < 0 or args.draw < 0:
    ap.error('invalid NL, dense, seed or draw')
T_START = time.perf_counter()
a = [int(v) for v in args.vectors.split(',')]; J = [float(v) for v in args.J.split(',')]
NL, device = args.NL, args.device
part, nparts = (int(v) for v in args.part.split('/'))
if not 0 <= part < nparts:
    ap.error('invalid --part')
NOSYM = args.nosym or args.disorder is not None
if args.kind == 'triangular-bilayer':                                 # two tori A1, A2 stacked AA, identity group
    assert args.nosym, 'triangular-bilayer requires --nosym'
    cl = L.TriangularBilayerNoSymmetry('triangular', (a[0], a[1]), (a[2], a[3]))
elif args.kind == 'triangular-cylinder':                                # open cylinder W x L: VECTORS = W,L
    cl = (L.TriangularCylinderNoSymmetry if NOSYM else L.TriangularCylinder)(a[0], a[1])
else:
    cl = (L.NoSymmetry if NOSYM else L.LatticeCluster)(args.kind, (a[0], a[1]), (a[2], a[3]))
model = cl.heisenberg(*J); N = cl.N
DIS = None
if args.disorder is not None:
    assert all(v == 0 for v in J[1:]), '--disorder: nearest-neighbour bonds only'
    bl, u, w = L.bond_disorder(cl, args.disorder, args.draw, args.draw_seed)
    assert np.all(w > 0), 'a bond changes sign'
    model = edc.SpinHalfModel(N)
    for (b0, b1), wb in zip(bl, w):
        model.zz(b0, b1, J[0]*wb); model.exchange(b0, b1, J[0]*args.alpha*wb)
    DIS = dict(sigma=args.disorder, draw=args.draw, draw_seed=args.draw_seed, bonds=bl, u=u.tolist())
    if not args.seed:
        args.seed = 1 + args.draw                                    # start vectors per draw, the same for every sigma
elif args.bond_scale:
    assert args.nosym, '--bond-scale requires --nosym'
    BS = json.load(open(args.bond_scale)); sc = {}
    nn = {frozenset(b) for b in cl.bonds(1)}
    for i_, j_, s_ in BS:
        key = frozenset((int(i_), int(j_))); assert key in nn, f'--bond-scale: ({i_}, {j_}) is not a nearest-neighbour bond'
        sc[key] = float(s_)
    model = edc.SpinHalfModel(N)
    for sh, Jv in enumerate(J, start=1):
        if Jv:
            for b0, b1 in cl.bonds(sh):
                f_ = sc.get(frozenset((b0, b1)), 1.0) if sh == 1 else 1.0
                if f_:
                    model.zz(b0, b1, Jv*f_); model.exchange(b0, b1, Jv*args.alpha*f_)
    DIS = dict(bond_scale=[[int(i_), int(j_), float(s_)] for i_, j_, s_ in BS])
elif args.alpha != 1.0:
    model = edc.SpinHalfModel(N)
    for sh, Jv in enumerate(J, start=1):
        if Jv:
            for b0, b1 in cl.bonds(sh):
                model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*args.alpha)
if args.couplings:
    assert args.nosym, '--couplings requires --nosym'
    if args.alpha == 1.0 and args.disorder is None and not args.bond_scale:
        model = edc.SpinHalfModel(N)
        for sh, Jv in enumerate(J, start=1):
            if Jv:
                for b0, b1 in cl.bonds(sh):
                    model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv)
    CP = json.load(open(args.couplings)); ncp = 0
    for i_, j_, jz_, jxy_ in CP:
        i_, j_ = int(i_), int(j_); assert 0 <= i_ < N and 0 <= j_ < N and i_ != j_
        if jz_:
            model.zz(i_, j_, float(jz_))
        if jxy_:
            model.exchange(i_, j_, float(jxy_))
        ncp += 1
    DIS = dict(DIS or {}, couplings_file=os.path.basename(args.couplings), couplings_n=ncp)
    print(f'--couplings {args.couplings}: {ncp} pairs added', file=sys.stderr, flush=True)
if args.zz:
    nzz = 0
    for line in open(args.zz):
        f_ = line.split()
        if len(f_) >= 3 and not line.lstrip().startswith('#'):
            i_, j_, v_ = int(f_[0]), int(f_[1]), float(f_[2]); assert 0 <= i_ < N and 0 <= j_ < N and i_ != j_
            model.zz(i_, j_, v_); nzz += 1
    print(f'--zz {args.zz}: {nzz} couplings added', file=sys.stderr, flush=True)
NH = (N+1)//2                                                         # lowest computed N_up; the sectors below are mirror images
lo, hi = (int(v) for v in args.nup.split(':')) if args.nup else (NH, N)
if not NH <= lo <= hi <= N:
    ap.error('invalid --nup range')
RSPEC = sorted((int(m), int(r)) for m, r in (p.split(':') for p in args.R.split(',')))
if RSPEC[0][0] != 0 or len(dict(RSPEC)) != len(RSPEC) or min(dict(RSPEC).values()) < 1:
    ap.error('invalid or ambiguous sampling schedule')
run_id = identity(args, model, a, J, RSPEC, NOSYM, DIS)


def R_of(M):
    return [r for m, r in RSPEC if m <= M][-1]


if device == 'gpu':
    import cupy as cp
    xp = cp
    sync = lambda: cp.cuda.Device().synchronize()
    # column sums of x*y for (n, C) arrays, C a divisor of 32: thread (chunk, lane) adds 1024 entries of column lane % C
    _coldots = cp.RawKernel(r'''
extern "C" __global__ void coldots(const double* __restrict__ x, const double* __restrict__ y, double* __restrict__ part, long long n) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; long long f = (t >> 5) * 32768 + (t & 31); double s = 0.0;
    for (int k = 0; k < 1024 && f < n; k++, f += 32) s += x[f] * y[f];
    part[t] = s;
}''', 'coldots')
    def coldot(X, Y):
        n, C = X.shape; assert 32 % C == 0 and X.flags.c_contiguous and Y.flags.c_contiguous
        nt = ((n*C+32767)//32768)*32
        part_ = cp.empty(((nt+255)//256)*256, np.float64)
        _coldots((part_.size//256,), (256,), (X, Y, part_, np.int64(n*C)))
        return part_.reshape(-1, 32).sum(axis=0).reshape(-1, C).sum(axis=0)
    axpy_c = cp.ElementwiseKernel('T v, float64 a', 'T u', 'u = u - a * v', 'thermo_axpy')
    scal_c = cp.ElementwiseKernel('float64 a', 'T u', 'u = u * a', 'thermo_scal')
else:
    xp = np
    sync = lambda: None
    # column operations on (n, C) float64 arrays in C/OpenMP (numpy runs them on one thread: on 64 cores they took 90 %
    # of a 27-site Lanczos step); fixed thread count and static schedule, so the sums are reproducible
    _vops = edc.compile_source(r'''
#include <stdlib.h>
#include <omp.h>
void coldot(const double *x, const double *y, double *out, long n, int C) {
    int nth = omp_get_max_threads(); double *acc = (double*)calloc((size_t)nth*C, sizeof(double));
    #pragma omp parallel
    {
        double *my = acc + (long)omp_get_thread_num()*C;
        #pragma omp for schedule(static)
        for (long i = 0; i < n; i++) for (int k = 0; k < C; k++) my[k] += x[i*C + k]*y[i*C + k];
    }
    for (int k = 0; k < C; k++) { double s = 0; for (int t = 0; t < nth; t++) s += acc[(long)t*C + k]; out[k] = s; }
    free(acc);
}
void colaxpy(const double *v, const double *a, double *u, long n, int C) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) for (int k = 0; k < C; k++) u[i*C + k] -= a[k]*v[i*C + k];
}
void colscal(const double *a, double *u, long n, int C) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) for (int k = 0; k < C; k++) u[i*C + k] *= a[k];
}
''', 'thermo_vops')[0]
    import ctypes as _ct
    _PD = _ct.POINTER(_ct.c_double)
    for _f in ('coldot', 'colaxpy', 'colscal'):
        getattr(_vops, _f).restype = None
    def _flat(x):
        assert x.flags.c_contiguous
        return x.view(np.float64).reshape(x.shape[0], -1)
    def _coef(a_, C):
        a_ = np.ascontiguousarray(np.asarray(a_, np.float64).ravel())
        return np.repeat(a_, C//len(a_)) if len(a_) != C else a_
    def coldot(x, y):
        X, Y = _flat(x), _flat(y); n, C = X.shape; out = np.zeros(C)
        _vops.coldot(X.ctypes.data_as(_PD), Y.ctypes.data_as(_PD), out.ctypes.data_as(_PD), _ct.c_long(n), _ct.c_int(C))
        return out
    def axpy_c(v, a_, u):
        V, U = _flat(v), _flat(u); n, C = U.shape; A = _coef(a_, C)
        _vops.colaxpy(V.ctypes.data_as(_PD), A.ctypes.data_as(_PD), U.ctypes.data_as(_PD), _ct.c_long(n), _ct.c_int(C))
    def scal_c(a_, u):
        U = _flat(u); n, C = U.shape; A = _coef(a_, C)
        _vops.colscal(A.ctypes.data_as(_PD), U.ctypes.data_as(_PD), _ct.c_long(n), _ct.c_int(C))


def re_dots(X, Y):
    """Re <x_r|y_r> for every column r of interleaved (dim, R) arrays."""
    if X.dtype == np.float64:
        return coldot(X, Y)
    d = coldot(X.view(np.float64), Y.view(np.float64))               # (dim, 2R): re, im of each column
    return d.reshape(-1, 2).sum(axis=1)


TIMES = dict(apply=0.0)


def run_batched(e, V, nl):
    K = V.shape[1]
    apply = e.batched(K)
    scal_c((1.0/xp.sqrt(re_dots(V, V)))[None, :], V)
    U = xp.zeros_like(V)
    A, B = [], []
    for it in range(nl):
        sync(); ta = time.perf_counter()
        apply(V, U, accumulate=True)
        sync(); TIMES['apply'] += time.perf_counter()-ta
        al = re_dots(V, U)
        axpy_c(V, al[None, :], U)
        be = xp.sqrt(re_dots(U, U))
        A.append(al); B.append(be)
        if it == nl-1:
            break
        bs = xp.where(be > 1e-300, be, 1.0)                           # an exhausted chain is cut in the post-processing
        scal_c((1.0/bs)[None, :], U); scal_c((-be)[None, :], V)
        V, U = U, V
    g = (lambda x: x.get()) if xp is not np else (lambda x: x)
    return np.array([g(x) for x in A]).T, np.array([g(x) for x in B]).T


def run_single(e, seed, R, nl):
    axpy, dot = hs._vec_ops(xp, e.real, False)
    dt = np.float64 if e.real else np.complex128
    As, Bs = [], []
    for r in range(R):
        v = hs._random_vector(xp, e.dim, e.real, seed+r, False)
        if getattr(e, 'antiunitary', False):
            e.project(v)                                             # real form: a start vector in the block's real space
        v *= 1.0/math.sqrt(dot(v, v).real)
        u = xp.zeros(e.dim, dt)
        A, B = [], []
        for it in range(nl):
            sync(); ta = time.perf_counter()
            e.matvec(v, u, accumulate=True)
            sync(); TIMES['apply'] += time.perf_counter()-ta
            al = float(np.real(dot(v, u))); axpy(-al, v, u); be = math.sqrt(float(np.real(dot(u, u))))
            A.append(al); B.append(be)
            if it == nl-1:
                break
            u *= 1.0/(be if be > 1e-300 else 1.0); v *= -be
            v, u = u, v
        As.append(A); Bs.append(B)
        del v, u
    return np.array(As), np.array(Bs)


def run_lanczos(e, seed, R, nl):
    """R chains, K at a time (same start vectors whatever K is).  The layout engine runs one chain at a time: on a GPU its
    batched product repeats the single-vector product through column copies, which cost 10-26 % on 36-site blocks."""
    if type(e).__name__ == 'LayoutEngine':
        e.group = 1
        return run_single(e, seed, R, nl)
    vs = 8 if e.real else 16
    if xp is not np:
        cp.get_default_memory_pool().free_all_blocks(); free = cp.cuda.Device().mem_info[0]
    else:
        free = 0.25*edc.host_memory()
    K = next((k for k in (8, 4, 2) if k <= R and R % k == 0 and 2.3*e.dim*k*vs < free), 1)
    e.group = K
    if K == 1:
        return run_single(e, seed, R, nl)
    As, Bs = [], []
    for g in range(R//K):
        V = xp.empty((e.dim, K), np.float64 if e.real else np.complex128)
        for j in range(K):
            V[:, j] = hs._random_vector(xp, e.dim, e.real, seed+g*K+j, False)
        A, B = run_batched(e, V, nl); As.append(A); Bs.append(B); del V
        if xp is not np:
            cp.get_default_memory_pool().free_all_blocks()
    return np.concatenate(As), np.concatenate(Bs)


def dense_spectrum(e):
    """Every eigenvalue of a small block: H e_j column by column, then a dense Hermitian diagonalisation."""
    n = e.dim; dt = np.float64 if e.real else np.complex128
    H = np.empty((n, n), dt)
    x = xp.zeros(n, dt); y = xp.zeros(n, dt)
    for j in range(n):
        x[j] = 1.0; y[:] = 0.0
        e.matvec(x, y, accumulate=True)
        H[:, j] = y.get() if xp is not np else y
        x[j] = 0.0
    herm = float(np.abs(H-H.conj().T).max()) if n else 0.0
    return np.linalg.eigvalsh(0.5*(H+H.conj().T)), herm


# ------------------------------------------------------------------ work list
tasks = []
def blocks_of(nup):
    if NOSYM:                                                         # (k, irrep, flip, point_ops, multiplicity)
        return [((0.0, 0.0), 'A', f, None, 1) for f in ((1, -1) if 2*nup == N else (0,))]
    if hasattr(cl, 'blocks'):
        return cl.blocks(nup)
    return hs.sectors(cl, nup, N-nup)


for nup in range(lo, hi+1):
    blocks = blocks_of(nup)
    per_k = {}
    for b in blocks:
        per_k[b[0]] = per_k.get(b[0], 0)+1
    for bi, b in enumerate(blocks):
        est = math.comb(N, nup)/((1 if NOSYM else cl.Nc)*per_k[b[0]])   # estimate of the block dimension
        tasks.append((est*R_of(nup-NH), nup, bi, b))
tasks.sort(key=lambda t: (-t[0], t[1], t[2]))
mine = [t for i, t in enumerate(tasks) if i % nparts == part]
done = set(); RATE = 0.0; STARTED = 0
if not (args.list or args.dry_modes):
    output = open(args.out, 'a', buffering=1)
    try:
        fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error('another writer owns this --out, use a separate file per part')
if os.path.exists(args.out) and not args.dry_modes:
    for r, _ in read_records([args.out], expected=run_id):
        key = (r['nup'], r['block'])
        if key in done:
            ap.error(f'duplicate checkpoint block {key}')
        done.add(key)
        if r.get('R') and r['dim']*r['R'] >= 1e7:
            RATE = max(RATE, (r.get('setup_seconds', 0.0)+r.get('lanczos_seconds', 0.0))/(r['dim']*r['R']))
if args.dry_modes:
    import edc.ed.glayout as edc_glayout
    free = args.dry_modes*2**30; G = 2**30
    print('nup block dim(est) vectorGiB  Et  | GiB needed (table,table) (table,fly) (table,scatter) (fly,scatter) | mode with 4 / 2 vectors')
    for cost, nup, bi, (k, ir, fl, pops, mult) in mine:
        if not (args.engine == 'layout' or (args.engine == 'auto' and cost / R_of(nup-NH) > args.layout_min)):
            continue
        try:
            e = edc_glayout.LayoutEngine(model, nup, cl, k, ir, fl, device='cpu', point_ops=pops, real_form=args.real_form, dry=True)
        except (ValueError, AssertionError) as ex:
            print(nup, bi, 'no layout:', ex, flush=True); continue
        pick = {}
        for rv in (4, 2):
            need, forced, sz = e.mode_needs(rv)
            pick[rv] = '/'.join(('fly', 'scatter') if forced else next((m for m in need if need[m] <= 0.92*free), ('fly', 'scatter')))
        print(nup, bi, sz['dim'], f"{sz['vector_bytes']/G:.2f}", f"{sz['Et']:.3g}", '|', ' '.join(f'{need[m]/G:7.1f}' for m in need), '|',
              pick[4], '/', pick[2], flush=True)
        del e
    sys.exit(0)
if args.list:
    for cost, nup, bi, b in mine:
        print(nup, bi, b[1], b[2], b[4], f'{cost:.3g}', 'done' if (nup, bi) in done else '')
    sys.exit(0)

LEFT = 0                                                              # blocks of this part not done by this run
for i_task, (cost, nup, bi, (k, ir, fl, pops, mult)) in enumerate(mine):
    if (nup, bi) in done:
        continue
    if time.perf_counter()-T_START > args.max_seconds:
        LEFT += sum(1 for c_, n_, b_, _ in mine[i_task:] if (n_, b_) not in done)
        print('time limit reached before', nup, bi, file=sys.stderr, flush=True)
        break
    el = time.perf_counter()-T_START
    if args.deadline_seconds and STARTED and RATE and el+1.25*RATE*cost > args.deadline_seconds:
        LEFT += 1
        print(f'nup {nup} block {bi}: about {RATE*cost:.0f} s, would end after the deadline ({el:.0f} of {args.deadline_seconds:.0f} s): left for the next run',
              file=sys.stderr, flush=True)
        continue
    STARTED += 1
    M = nup-NH; R = R_of(M)
    sync(); t0 = time.perf_counter()
    e = None; engine = 'sub'
    if not NOSYM and args.engine != 'sub' and (args.engine == 'layout' or cost / R_of(nup-NH) > args.layout_min):
        try:
            import edc.ed.glayout as edc_glayout
            # the layout engine runs one chain at a time (run_single: two vectors), so its mode choice keeps room for two
            e = edc_glayout.LayoutEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops, real_form=args.real_form,
                                         reserve_vectors=2); engine = 'layout'
            if e.levels <= args.dense:                                       # tiny block: dense path with the default engine
                e = None; engine = 'sub'
        except (ValueError, AssertionError) as ex:
            if args.engine == 'layout':
                raise
            print(f'layout engine not available for nup {nup} block {bi}: {ex}', file=sys.stderr, flush=True)
            e = None; engine = 'sub'
    if e is None:
        e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device=device, point_ops=pops)
    sync(); t1 = time.perf_counter()
    D = getattr(e, 'levels', e.dim)                                    # levels of the block (a real form holds fewer rows)
    rec = dict(nup=nup, block=bi, k_over_pi=[v/math.pi for v in k], irrep=ir, flip=fl, mult=mult, dim=D, J=J, N=N, engine=engine)
    if getattr(e, 'antiunitary', False):
        rec.update(real_form=True, rows=e.dim)
    if args.alpha != 1.0:
        rec['alpha'] = args.alpha
    if args.seed:
        rec['seed'] = args.seed
    if NOSYM:
        rec['nosym'] = True
    if DIS:
        rec.update(DIS)
    if D == 0:
        pass
    elif D <= args.dense:
        ev, herm = dense_spectrum(e)
        rec.update(real=e.real, eigs=ev.tolist(), hermiticity=herm, setup_seconds=t1-t0, solve_seconds=time.perf_counter()-t1)
    else:
        TIMES['apply'] = 0.0
        rec['stream_start'] = stream_origin(run_id, nup, bi)
        A, B = run_lanczos(e, rec['stream_start'], R, min(NL, D))
        sync(); t2 = time.perf_counter()
        rec.update(real=e.real, R=R, NL=A.shape[1], group=e.group, apply_seconds=TIMES['apply'], setup_seconds=t1-t0,
                   lanczos_seconds=t2-t1, stored=getattr(e, '_st', None) is not None,
                   stored_gib=getattr(e, 'stored_bytes', 0)/2**30, alphas=A.tolist(), betas=B.tolist())
        if D*R >= 1e7:
            RATE = max(RATE, (t2-t0)/(D*R))
    output.write(encode(rec, run_id))
    output.flush()
    os.fsync(output.fileno())
    print(f'nup {nup} block {bi} {ir} flip {fl} dim {e.dim} R {rec.get("R", "dense")} '
          f'stored {rec.get("stored")} K {rec.get("group")} {engine} {time.perf_counter()-t0:.1f} s', file=sys.stderr, flush=True)
    del e
    if xp is not np:
        cp.get_default_memory_pool().free_all_blocks()
# 'part finished' only when every block of the part is in --out; after --max-seconds or --deadline-seconds left blocks
# for the next run, 'part incomplete' (exit status 0 either way)
output.close()
print('part finished' if not LEFT else f'part incomplete: {LEFT} blocks left for the next run', file=sys.stderr, flush=True)
