"""Opt-in native serial products for a CPU ``LayoutEngine``.

``native_batch(engine, R)`` repeats the existing scalar expand/pair/fold
arithmetic inside one C call.  It shares no transitions across vectors.  This
can beat full fusion after a layout change makes small scalar kernels cheap.
``native_matvec(engine)`` exposes the same implementation for one vector.
Neither factory mutates the engine's methods or changes its default dispatch.

Wrapper compilation/loading happens in the factory and is reported separately
as ``preparation_seconds``.  Compact-vector buffers and pointer metadata are
prepared lazily.  ``workspace_bytes`` and ``allocated_workspace_bytes`` cover
the two private compact vectors; ``metadata_bytes`` and
``engine_workspace_bytes`` report pointer metadata and reused scalar layout
buffers separately.  Strided/dtype-converted/overlapping arguments can require
additional transient copies of the caller's arrays.

Sequential retunes are supported: coefficients and layout metadata are refreshed
when ``engine._bs`` changes, and engine buffer pointers are fetched on every
call.  Like the engine's scalar matvec, these products share engine-owned work
buffers and must not run concurrently on the same engine.
"""
from __future__ import annotations

import ctypes
from operator import index
import time

import numpy as np

import edc
import edc.ed.glayout as gl


WRAPPER_SOURCE = r'''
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
} NativeLayout;
void layout_native_batch(const T* X, T* Y, int64_t dim, int64_t R, int accumulate,
                         int nq, int P2, int w, const NativeLayout* lays,
                         const uint32_t* const* W, const int32_t* const* OFF,
                         const int32_t* IDX, const T* TE, const T* TF,
                         const int64_t* NROW, T* tx, T* ty, T* xb, T* yb) {
    for (int64_t r = 0; r < R; r++) {
        for (int64_t i = 0; i < dim; i++) {
            tx[i] = X[i*R+r];
            // Preserve scalar matvec's accumulation order: folds add to the
            // existing output, rather than adding a completed Hx afterward.
            ty[i] = accumulate ? Y[i*R+r] : 0;
        }
        for (int q = 0; q < nq; q++) {
            const NativeLayout* b = lays + q;
            expand(tx, xb, b->P, b->PC, TE, b->n, dim, 0);
            for (int n2 = 0; n2 < P2; n2++) {
                int64_t nr = NROW[n2], mc = b->MC[n2], base = b->BASE[n2];
                if (nr && mc) pair(xb+base, yb+base, W[n2], OFF[n2], IDX,
                                   b->MASK, b->JXY, b->JZ, b->nb, mc, nr, w, b->dsum);
            }
            for (int64_t f = 0; f < b->nfold; f++) fold(yb, ty, b->F[f], b->FC[f], TF, dim, 0);
        }
        for (int64_t i = 0; i < dim; i++) Y[i*R+r] = ty[i];
    }
}
'''


class _LayoutRecord(ctypes.Structure):
    _fields_ = ([('n', ctypes.c_int64), ('nfold', ctypes.c_int64)] +
                [(key, ctypes.c_void_p) for key in ('P', 'PC', 'F', 'FC', 'MC', 'BASE', 'MASK', 'JXY', 'JZ')] +
                [('nb', ctypes.c_int), ('dsum', ctypes.c_double)])


def _pointer(array):
    return ctypes.c_void_p(array.ctypes.data)


def _library(real, code_dtype):
    source = (gl.CSRC + WRAPPER_SOURCE).replace('TYPE', 'double' if real else 'double _Complex').replace('ACC_T', 'double' if real else 'double _Complex')
    source = source.replace('REALBLOCK', '1' if real else '0').replace('SAMEPREC', '1').replace('ANTIU', '0')
    source = source.replace('CODE_T', 'uint8_t' if np.dtype(code_dtype) == np.dtype(np.uint8) else 'uint16_t')
    lib, _, _ = edc.compile_source(source, 'glay_native')
    lib.layout_native_batch.argtypes = ([ctypes.c_void_p]*2 + [ctypes.c_int64]*2 +
                                       [ctypes.c_int]*4 + [ctypes.c_void_p]*11)
    lib.layout_native_batch.restype = None
    return lib


class _NativeBatch:
    backend = 'cpu_native_serial_layout'

    def __init__(self, engine, R):
        if not isinstance(engine, gl.LayoutEngine):
            raise TypeError('native_batch requires a LayoutEngine')
        if engine.device != 'cpu' or engine.fold != 'table' or engine.expand != 'table':
            raise ValueError('native_batch supports CPU table/table layouts only')
        if engine.dim is None:
            raise ValueError('native_batch requires a constructed compact basis')
        self.R = index(R)
        if self.R < 0:
            raise ValueError('native_batch width must be nonnegative')
        self.engine = engine
        self._dtype = np.dtype(engine.dtype)
        self._tx = self._ty = None
        self._cached_bs = None
        self._records = None
        self._metadata_arrays = []
        self._static_args = None
        self.metadata_refresh_count = 0
        self.metadata_preparation_seconds = 0.0
        self.buffer_allocation_seconds = 0.0
        self.preparation_seconds = 0.0
        self._lib = None
        if self.R and engine.dim:
            start = time.perf_counter()
            self._lib = _library(engine.real, engine._ctype)
            self.preparation_seconds = time.perf_counter()-start

    @property
    def workspace_bytes(self):
        return 2*self.engine.dim*self._dtype.itemsize if self.R and self.engine._bs else 0

    @property
    def allocated_workspace_bytes(self):
        return 0 if self._tx is None else self._tx.nbytes+self._ty.nbytes

    @property
    def metadata_bytes(self):
        records = ctypes.sizeof(self._records) if self._records is not None else 0
        return records+sum(a.nbytes for a in self._metadata_arrays)

    @property
    def engine_workspace_bytes(self):
        return sum(a.nbytes for a in self.engine._buf) if self.engine._buf is not None else 0

    def _refresh_metadata(self):
        e = self.engine
        if self._cached_bs is e._bs:
            return
        start = time.perf_counter()
        records = (_LayoutRecord * len(e._bs))()
        arrays = []
        for i, q in enumerate(sorted(e._bs)):
            lay, b = e._layout(q), e._bs[q]
            Fs = np.array([a.ctypes.data for a in lay.F], np.uintp)
            FCs = np.array([a.ctypes.data for a in lay.FC], np.uintp)
            arrays.extend((Fs, FCs))
            records[i] = _LayoutRecord(lay.nexp, len(lay.F), lay.P.ctypes.data, lay.PC.ctypes.data,
                                       Fs.ctypes.data, FCs.ctypes.data, lay._Mc.ctypes.data, lay._BASE.ctypes.data,
                                       b['MASK'].ctypes.data, b['JXY'].ctypes.data, b['JZ'].ctypes.data,
                                       b['nb'], b['dsum'])
        words = np.array([a.ctypes.data for a in e._kW], np.uintp)
        offsets = np.array([a.ctypes.data for a in e._kOFF], np.uintp)
        arrays.extend((words, offsets))
        self._records = records
        self._metadata_arrays = arrays
        self._static_args = (len(records), e.P2, e.w, ctypes.cast(records, ctypes.c_void_p),
                             _pointer(words), _pointer(offsets), _pointer(e._kIDX), _pointer(e._TE),
                             _pointer(e._TF), _pointer(e._NROW))
        # Keep coupling arrays alive as well as detecting the next retune.
        self._cached_bs = e._bs
        self.metadata_refresh_count += 1
        self.metadata_preparation_seconds += time.perf_counter()-start

    def __call__(self, X, Y, accumulate=False):
        e = self.engine
        if X.shape != (e.dim, self.R) or Y.shape != (e.dim, self.R):
            raise ValueError(f'native_batch arrays must have shape {(e.dim, self.R)}')
        if not Y.flags.writeable:
            raise ValueError('native_batch output is read-only')
        if not self.R or not e.dim:
            return Y
        if not e._bs:
            if not accumulate:
                Y[...] = 0
            return Y
        x = np.ascontiguousarray(X, dtype=self._dtype)
        y = Y if Y.flags.c_contiguous and Y.dtype == self._dtype else np.array(Y, dtype=self._dtype, order='C', copy=True)
        if np.may_share_memory(x, y):
            x = x.copy()
        self._refresh_metadata()
        if self._tx is None:
            start = time.perf_counter()
            self._tx = np.empty(e.dim, self._dtype)
            self._ty = np.empty(e.dim, self._dtype)
            self.buffer_allocation_seconds += time.perf_counter()-start
        # Do not cache these pointers: operator() can enlarge the engine's
        # scalar layout buffers even without retuning its Hamiltonian.
        xb, yb = e._buf
        self._lib.layout_native_batch(_pointer(x), _pointer(y), e.dim, self.R, int(bool(accumulate)),
                                       *self._static_args, _pointer(self._tx), _pointer(self._ty),
                                       _pointer(xb), _pointer(yb))
        if y is not Y:
            Y[...] = y
        return Y


def native_batch(engine, R):
    """Return a live-retune-safe ``apply(X, Y, accumulate=False)`` native product."""
    return _NativeBatch(engine, R)


class _NativeMatvec:
    backend = 'cpu_native_serial_matvec'

    def __init__(self, engine):
        self.engine = engine
        self.batch = native_batch(engine, 1)

    @property
    def workspace_bytes(self):
        return self.batch.workspace_bytes

    @property
    def allocated_workspace_bytes(self):
        return self.batch.allocated_workspace_bytes

    @property
    def preparation_seconds(self):
        return self.batch.preparation_seconds

    @property
    def metadata_bytes(self):
        return self.batch.metadata_bytes

    @property
    def engine_workspace_bytes(self):
        return self.batch.engine_workspace_bytes

    def __call__(self, x, y, accumulate=False):
        if x.shape != (self.engine.dim,) or y.shape != (self.engine.dim,):
            raise ValueError(f'native_matvec arrays must have shape {(self.engine.dim,)}')
        self.batch(x[:, None], y[:, None], accumulate)
        return y


def native_matvec(engine):
    """Return a scalar adapter that never calls ``engine.matvec`` recursively."""
    return _NativeMatvec(engine)
