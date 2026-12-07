#!/usr/bin/env python3
"""Measure fused LayoutEngine batches against the original column-copy loop.

The same engine, basis, couplings, precision, inputs and scalar C kernel are used.
Setup/JIT and first workspace allocation are reported separately from products.
Use taskset and OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1 for reproducible CPU runs.
"""
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'src'))
sys.path.insert(0, str(_ROOT))
import numpy as np
import edc
import edc.lattice.clusters as L
from edc.ed.glayout import LayoutEngine


# Control experiment: the *unfused* scalar algorithm, including column copies,
# runs entirely inside one C call.  This separates Python/ctypes orchestration
# savings from sharing the layout mappings and pair transitions across vectors.
SERIAL_BATCH_SOURCE = r'''
typedef struct {
    int64_t n, nfold;
    const uint32_t* P;
    const CODE_T* PC;
    const uint32_t* const* F;
    const CODE_T* const* FC;
    const int64_t* MC;
    const int64_t* BASE;
    const uint32_t* MASK;
    const double* JXY;
    const double* JZ;
    int nb;
    double dsum;
} SerialLayout;
void serial_batch(const T* X, T* Y, int64_t dim, int64_t R, int nq, int P2, int w,
                  const SerialLayout* lays, const uint32_t* const* W,
                  const int32_t* const* OFF, const int32_t* IDX, const T* TE,
                  const T* TF, const int64_t* NROW, T* tx, T* ty, T* xb, T* yb) {
    for (int64_t r = 0; r < R; r++) {
        for (int64_t i = 0; i < dim; i++) { tx[i] = X[i*R+r]; ty[i] = 0; }
        for (int q = 0; q < nq; q++) {
            const SerialLayout* b = lays + q;
            expand(tx, xb, b->P, b->PC, TE, b->n, dim);
            for (int n2 = 0; n2 < P2; n2++) {
                int64_t nr = NROW[n2], mc = b->MC[n2], base = b->BASE[n2];
                if (nr && mc) pair(xb+base, yb+base, W[n2], OFF[n2], IDX,
                                   b->MASK, b->JXY, b->JZ, b->nb, mc, nr, w, b->dsum);
            }
            for (int64_t f = 0; f < b->nfold; f++) fold(yb, ty, b->F[f], b->FC[f], TF, dim);
        }
        for (int64_t i = 0; i < dim; i++) Y[i*R+r] = ty[i];
    }
}
'''


class SerialLayout(ctypes.Structure):
    _fields_ = ([('n', ctypes.c_int64), ('nfold', ctypes.c_int64)] +
                [(key, ctypes.c_void_p) for key in ('P', 'PC', 'F', 'FC', 'MC', 'BASE', 'MASK', 'JXY', 'JZ')] +
                [('nb', ctypes.c_int), ('dsum', ctypes.c_double)])


def native_serial_batch(e, R):
    """Benchmark-only single-C-call baseline, frozen to the current couplings."""
    from edc.ed.glayout import CSRC
    source = (CSRC + SERIAL_BATCH_SOURCE).replace('TYPE', 'double' if e.real else 'double _Complex')
    source = source.replace('CODE_T', 'uint8_t' if e._ctype is np.uint8 else 'uint16_t')
    lib, _, _ = edc.compile_source(source, 'glay_serial_batch')
    lays = (SerialLayout * len(e._bs))()
    keepalive = []
    for i, q in enumerate(sorted(e._bs)):
        lay, b = e._layout(q), e._bs[q]
        Fs = np.array([a.ctypes.data for a in lay.F], np.uintp)
        FCs = np.array([a.ctypes.data for a in lay.FC], np.uintp)
        keepalive.extend((Fs, FCs))
        lays[i] = SerialLayout(lay.nexp, len(lay.F), lay.P.ctypes.data, lay.PC.ctypes.data,
                               Fs.ctypes.data, FCs.ctypes.data, lay._Mc.ctypes.data, lay._BASE.ctypes.data,
                               b['MASK'].ctypes.data, b['JXY'].ctypes.data, b['JZ'].ctypes.data, b['nb'], b['dsum'])
    words = np.array([a.ctypes.data for a in e._kW], np.uintp)
    offsets = np.array([a.ctypes.data for a in e._kOFF], np.uintp)
    tx, ty = np.empty(e.dim, e.dtype), np.empty(e.dim, e.dtype)
    p = lambda a: ctypes.c_void_p(a.ctypes.data)
    args = (ctypes.c_int64(e.dim), ctypes.c_int64(R), ctypes.c_int(len(lays)), ctypes.c_int(e.P2), ctypes.c_int(e.w),
            lays, p(words), p(offsets), p(e._kIDX), p(e._TE), p(e._TF), p(e._NROW), p(tx), p(ty), p(e._buf[0]), p(e._buf[1]))
    def apply(X, Y):
        assert X.shape == Y.shape == (e.dim, R) and X.flags.c_contiguous and Y.flags.c_contiguous
        assert X.dtype == Y.dtype == e.dtype
        lib.serial_batch(p(X), p(Y), *args)
        return Y
    apply._keepalive = (keepalive, words, offsets, tx, ty, e)
    apply.workspace_bytes = tx.nbytes + ty.nbytes
    return apply


STRIDED_BATCH_SOURCE = r'''
void expand_batch_strided(const T* restrict x, T* restrict X, const uint32_t* P,
                         const CODE_T* PC, const T* TE, int64_t n, int64_t dim,
                         int64_t R, int64_t stride, int64_t first) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        int64_t j = P[i]; T* dst = X + i*R;
        if (j < dim) {
            const T phase = TE[PC[i]]; const T* src = x + j*stride + first;
            for (int64_t r = 0; r < R; r++) dst[r] = phase*src[r];
        } else for (int64_t r = 0; r < R; r++) dst[r] = 0;
    }
}
void fold_batch_strided(const T* restrict Y, T* restrict y, const uint32_t* F,
                       const CODE_T* FC, const T* TF, int64_t n, int64_t R,
                       int64_t stride, int64_t first) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const T phase = TF[FC[i]]; const T* src = Y+(int64_t)F[i]*R; T* dst = y+i*stride+first;
        for (int64_t r = 0; r < R; r++) dst[r] += phase*src[r];
    }
}
'''


def direct_tiled_batch(e, R, tile):
    """Rejected CPU cache experiment, retained here for reproduction, not in the engine API."""
    from edc.ed.glayout import CSRC
    assert 1 <= tile <= R
    source = (CSRC + STRIDED_BATCH_SOURCE).replace('TYPE', 'double' if e.real else 'double _Complex')
    source = source.replace('CODE_T', 'uint8_t' if e._ctype is np.uint8 else 'uint16_t')
    lib, _, _ = edc.compile_source(source, 'glay_batch_tiled')
    entries = tile * max(lay.nexp for lay in e._lays.values())
    buffers = (np.empty(entries, e.dtype), np.empty(entries, e.dtype))
    ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
    i64 = ctypes.c_int64
    def apply(X, Y):
        assert X.shape == Y.shape == (e.dim, R) and X.flags.c_contiguous and Y.flags.c_contiguous
        assert X.dtype == Y.dtype == e.dtype and not np.may_share_memory(X, Y)
        Y[...] = 0
        for first in range(0, R, tile):
            width = min(tile, R-first)
            for q in sorted(e._bs):
                lay, b = e._layout(q), e._bs[q]
                xb, yb = buffers[0][:lay.nexp*width], buffers[1][:lay.nexp*width]
                lib.expand_batch_strided(ptr(X), ptr(xb), ptr(lay.P), ptr(lay.PC), ptr(e._TE),
                                         i64(lay.nexp), i64(e.dim), i64(width), i64(R), i64(first))
                for n2 in range(e.P2):
                    nrow, Mc = int(e._NROW[n2]), int(lay._Mc[n2])
                    if nrow and Mc:
                        b0 = int(lay._BASE[n2])*width
                        lib.pair(ptr(xb[b0:]), ptr(yb[b0:]), ptr(e._kW[n2]), ptr(e._kOFF[n2]), ptr(e._kIDX),
                                 ptr(b['MASK']), ptr(b['JXY']), ptr(b['JZ']), ctypes.c_int(b['nb']),
                                 i64(Mc*width), i64(nrow), ctypes.c_int(e.w), ctypes.c_double(b['dsum']))
                for F, FC in zip(lay.F, lay.FC):
                    lib.fold_batch_strided(ptr(yb), ptr(Y), ptr(F), ptr(FC), ptr(e._TF),
                                           i64(e.dim), i64(width), i64(R), i64(first))
        return Y
    apply.workspace_bytes = sum(a.nbytes for a in buffers)
    return apply


CASES = [
    dict(name='kagome18_real', kind='kagome', a=[3, 0], b=[0, 2], nup=9, kindex=0, flip=1),
    dict(name='kagome18_complex', kind='kagome', a=[3, 0], b=[0, 2], nup=9, kindex=2, flip=-1),
    dict(name='triangular18_real', kind='triangular', a=[3, 0], b=[0, 6], nup=9, kindex=0, flip=1),
    dict(name='square24_real', kind='square', a=[6, 0], b=[0, 4], nup=12, kindex=0, flip=1),
    dict(name='kagome24_real', kind='kagome', a=[4, 0], b=[0, 2], nup=12, kindex=0, flip=1),
]


def make_model(cl):
    model = edc.SpinHalfModel(cl.N)
    for sh, J in enumerate((1.0, 0.23, 0.11), 1):
        for i, j in cl.bonds(sh):
            model.exchange(i, j, J)
            model.zz(i, j, 0.81 * J)
    return model


def old_batch(e, R):
    tx, ty = np.empty(e.dim, e.dtype), np.empty(e.dim, e.dtype)
    def apply(X, Y, accumulate=False):
        for r in range(R):
            tx[:] = X[:, r]
            e.matvec(tx, ty)
            if accumulate:
                Y[:, r] += ty
            else:
                Y[:, r] = ty
        return Y
    apply.workspace_bytes = tx.nbytes + ty.nbytes
    return apply


def sample(fn, X, Y, inner):
    start = time.perf_counter()
    for _ in range(inner):
        fn(X, Y)
    return (time.perf_counter() - start) / inner


def measure_pair(old, fused, X, Y, repeats, sample_seconds):
    old(X, Y)
    fused(X, Y)
    old0, new0 = sample(old, X, Y, 1), sample(fused, X, Y, 1)
    inner_old = max(1, min(10000, int(sample_seconds / old0)))
    inner_new = max(1, min(10000, int(sample_seconds / new0)))
    times = {'loop': [], 'fused': []}
    for r in range(repeats):
        order = [('loop', old, inner_old), ('fused', fused, inner_new)]
        if r % 2:
            order.reverse()
        for name, fn, inner in order:
            times[name].append(sample(fn, X, Y, inner))
    med_old, med_new = statistics.median(times['loop']), statistics.median(times['fused'])
    return dict(loop_seconds=med_old, fused_seconds=med_new, speedup=med_old / med_new,
                loop_min_seconds=min(times['loop']), fused_min_seconds=min(times['fused']),
                loop_samples_seconds=times['loop'], fused_samples_seconds=times['fused'],
                inner_repetitions={'loop': inner_old, 'fused': inner_new})


def run_case(spec, widths, repeats, sample_seconds, native_control=False):
    cl = L.LatticeCluster(spec['kind'], spec['a'], spec['b'])
    model = make_model(cl)
    k = cl.momenta()[spec['kindex']]
    start = time.perf_counter()
    e = LayoutEngine(model, spec['nup'], cl, k, 'X0', flip=spec['flip'], point_ops=['E'])
    setup = time.perf_counter() - start
    result = dict(spec, sites=cl.N, momentum=list(k), irrep='X0', point_ops=['E'],
                  dtype=str(np.dtype(e.dtype)), dimension=e.dim, group_order=e.group_order,
                  parts=e.parts, layouts={str(q): n for q, n in e.expanded.items()},
                  engine_setup_seconds=setup, conversion_table_bytes=e.stored_bytes,
                  scalar_layout_workspace_bytes=sum(a.nbytes for a in e._buf), batches=[])
    calls = sum(1 + sum(bool(nr and mc) for nr, mc in zip(e._NROW, lay._Mc)) + len(lay.F)
                for lay in e._lays.values())
    result['python_to_c_calls_per_scalar_product'] = calls
    rng = np.random.default_rng(1729)
    for R in widths:
        X = rng.standard_normal((e.dim, R)).astype(e.dtype)
        if not e.real:
            X += 1j * rng.standard_normal(X.shape)
        Y = np.empty_like(X)
        Z = np.empty_like(X)
        old, fused = old_batch(e, R), e._batched_cpu(R, scalar_one=False)
        start = time.perf_counter()
        fused(X, Y)
        first = time.perf_counter() - start
        old(X, Z)
        maxerr = float(np.max(np.abs(Y-Z), initial=0))
        np.testing.assert_allclose(Y, Z, rtol=3e-14, atol=3e-12)
        t = measure_pair(old, fused, X, Y, repeats, sample_seconds)
        row = dict(R=R, **t, max_abs_error=maxerr, first_fused_call_seconds=first,
                   fused_workspace_bytes=fused.allocated_workspace_bytes,
                   original_loop_workspace_bytes=old.workspace_bytes,
                   input_output_bytes=X.nbytes + Y.nbytes,
                   production_backend='cpu_scalar_layout' if R == 1 else 'cpu_fused_layout',
                   forced_fused_for_control=R == 1,
                   python_to_c_calls={'original_loop': R*calls, 'fused': calls, 'native_serial_control': 1},
                   fused_seconds_per_vector=t['fused_seconds']/R,
                   loop_seconds_per_vector=t['loop_seconds']/R)
        if R == 1:
            scalar = e.batched(1)
            row['scalar_dispatch'] = measure_pair(old, scalar, X, Y, repeats, sample_seconds)
            row['scalar_dispatch']['workspace_bytes'] = scalar.workspace_bytes
        if native_control and R in (1, 8, 32):
            native = native_serial_batch(e, R)
            native(X, Y)
            np.testing.assert_allclose(Y, Z, rtol=3e-14, atol=3e-12)
            row['native_serial_control'] = measure_pair(native, fused, X, Y, repeats, sample_seconds)
            row['native_serial_control']['max_abs_error'] = float(np.max(np.abs(Y-Z), initial=0))
            del native
        result['batches'].append(row)
        print(json.dumps(dict(case=spec['name'], dimension=e.dim, **{key: row[key] for key in
                         ('R', 'speedup', 'loop_seconds', 'fused_seconds', 'max_abs_error', 'fused_workspace_bytes')})), flush=True)
        del X, Y, Z, old, fused
        gc.collect()
    result['peak_process_rss_bytes_so_far'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='research/automatic_layout/batch_results.json')
    parser.add_argument('--cases', nargs='*', default=[c['name'] for c in CASES])
    parser.add_argument('--widths', nargs='+', type=int, default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--sample-seconds', type=float, default=0.03)
    parser.add_argument('--native-control', action='store_true', help='also compare a one-C-call unfused scalar loop at R=1,8,32')
    args = parser.parse_args()
    if any(R <= 0 for R in args.widths):
        parser.error('benchmark widths must be positive')
    unknown = set(args.cases) - {c['name'] for c in CASES}
    if unknown:
        parser.error(f'unknown cases: {sorted(unknown)}')
    cpu_name = ''
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu_name = line.split(':', 1)[1].strip()
                break
    except OSError:
        cpu_name = platform.processor()
    result = dict(schema_version=1, benchmark='CPU fused layout multivector versus original column-copy loop',
                  git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  platform=platform.platform(), cpu=cpu_name, numpy=np.__version__,
                  cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                  omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                  openblas_num_threads=os.environ.get('OPENBLAS_NUM_THREADS'), compiler=edc.CC,
                  implementation_sha256=hashlib.sha256(Path('edc/ed/glayout.py').read_bytes()).hexdigest(),
                  timing=dict(statistic='median', repeats=args.repeats, target_sample_seconds=args.sample_seconds,
                              alternating_order=True, excludes_setup_and_first_allocation=True),
                  limitations=['CPU only; no CUDA kernel implemented or measured',
                               'Product timing is not eigensolver or DMRG speedup',
                               'Shared container; timing distributions are retained',
                               'Workspace is proportional to batch width; engine scalar buffers remain allocated'],
                  cases=[])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    for spec in CASES:
        if spec['name'] in args.cases:
            result['cases'].append(run_case(spec, args.widths, args.repeats, args.sample_seconds, args.native_control))
            path.write_text(json.dumps(result, indent=2) + '\n')
            gc.collect()
    print(f'Results: {path.resolve()}', flush=True)


if __name__ == '__main__':
    main()
