"""Observe table identity after the unchanged LUT build and upload."""
import hashlib
import struct
import time

import numpy as np
import cupy as cp
from edc_dmrg_gpu3g1slab_lut import BLOCK, ProductG1slabLUT, DMRGGPU3g1slabLUT


def _blob(h, data):
    h.update(struct.pack('<Q', len(data))); h.update(data)


def _array(h, value):
    a = np.asarray(value)
    _blob(h, a.dtype.str.encode('ascii'))
    h.update(struct.pack('<Q', a.ndim))
    for size in a.shape:
        h.update(struct.pack('<Q', size))
    _blob(h, a.tobytes(order='C'))


def plan_key(p, left):
    h = hashlib.blake2b(digest_size=16)
    names = ('WL', 'C', 'DL', 'srcL', 'wstL', 'Moff', 'cw') if left else ('R', 'WR', 'DR', 'srcR', 'wstR', 'Uoff', 'rh')
    for name in names:
        value = getattr(p, name)
        if isinstance(value, (list, tuple)):
            h.update(b'L'); h.update(struct.pack('<Q', len(value)))
            for a in value:
                _array(h, a)
        else:
            h.update(b'A'); _array(h, value)
    _array(h, np.asarray(BLOCK, dtype=np.int64))
    return h.hexdigest()


def table_hash(arrays):
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        _array(h, a)
    return h.hexdigest()


class ProbeProduct(ProductG1slabLUT):
    def __init__(self, eng, r, prof):
        before = eng.prof.get('lut_build', 0.0)
        super().__init__(eng, r, prof)
        build = eng.prof.get('lut_build', 0.0) - before
        start = time.perf_counter()
        mv = getattr(eng, '_mv', None) or {}
        if not hasattr(eng, 'lut_probe'):
            eng.lut_probe = []
        row = dict(index=len(eng.lut_probe), sweep=mv.get('sweep'), dir=mv.get('dir'), r=mv.get('r'),
                   product_r=int(r), D=mv.get('D'), hasL=bool(self.hasL), hasR=bool(self.hasR),
                   SL_size=int(self.SL.size), SR_size=int(self.SR.size), build_seconds=build)
        # solve precedes move: _mv still labels the preceding move/sweep.
        row['solve_sweep'] = getattr(eng, 'sweep_no', None)
        row['solve_D'] = int(eng._sw[0]) if hasattr(eng, '_sw') else None
        for side, present, tables in (('L', self.hasL, self.lutL), ('R', self.hasR, self.lutR)):
            row['key_' + side] = plan_key(self.p, side == 'L') if present else None
            host = tuple(cp.asnumpy(a) for a in tables) if present else ()
            row['hash_' + side] = table_hash(host) if present else None
            row['bytes_' + side] = sum(a.nbytes for a in host)
        # Include downloads: all observer overhead must be subtractable.
        row['probe_seconds'] = time.perf_counter() - start
        eng.lut_probe.append(row)


class ProbeEngine(DMRGGPU3g1slabLUT):
    version = 'gpu-v3gr2-1slab-lut-probe'
    product_cls = ProbeProduct
