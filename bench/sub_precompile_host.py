#!/usr/bin/env python3
"""Host-only source, compilation and binding regression; no CUDA or C compiler."""
import ctypes
import subprocess
import sys
import types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

requests, compiles, copies, modules = [], [], [], {}

class Array(np.ndarray):
    @property
    def data(self):
        return types.SimpleNamespace(ptr=self.ctypes.data)
    def set(self, other):
        self[...] = other

def arr(x, dtype=None):
    return np.asarray(x, dtype=dtype).view(Array)

class Global:
    def __init__(self):
        self.ptr = id(self)
        self.value = None
    def copy_from_host(self, address, size):
        self.value = int.from_bytes(ctypes.string_at(address, size), sys.byteorder)
        copies.append(self.ptr)

class Module:
    def __init__(self, code, options):
        assert options == ('-std=c++17',)
        requests.append(code)
        self.code = code
        self.globals = modules.setdefault(code, {})
    def compile(self):
        compiles.append(self.code)
    def get_global(self, name):
        return self.globals.setdefault(name, Global())
    def get_function(self, name):
        def kernel(grid, block, args):
            if name == 'rep_bits':
                args[0][...] = 1
            elif name == 'scnt':
                args[0][...] = 1
        return kernel

class Device:
    def __init__(self, *args): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def synchronize(self): pass

cp = types.ModuleType('cupy')
cp.RawModule = Module
cp.asarray = arr
cp.empty = lambda shape, dtype: np.empty(shape, dtype).view(Array)
cp.zeros = lambda shape, dtype: np.zeros(shape, dtype).view(Array)
cp.arange = lambda *a, **kw: np.arange(*a, **kw).view(Array)
cp.cumsum = lambda a, **kw: np.cumsum(a, **kw).view(Array)
cp.searchsorted = np.searchsorted
for dtype in ('uint8', 'uint16', 'uint32', 'uint64', 'float64'):
    setattr(cp, dtype, getattr(np, dtype))
cp.ElementwiseKernel = lambda *a: lambda x: arr(np.bitwise_count(x), np.uint32)
cp.cuda = types.SimpleNamespace(Device=Device, runtime=types.SimpleNamespace(getDevice=lambda: 0, memGetInfo=lambda: (10**12, 10**12)),
                                Stream=types.SimpleNamespace(null=Device()))
cp.get_default_memory_pool = lambda: types.SimpleNamespace(free_all_blocks=lambda: None)
sys.modules['cupy'] = cp

import edc_sub as sub
import edc_lattices as lattices
import edc_hubbard_sym as hs

# Load the unchanged baseline generator and helpers from the checked-out base revision.
old = types.ModuleType('edc_sub_baseline')
exec(compile(subprocess.check_output(['git', 'show', 'HEAD:edc_sub.py'], text=True), 'baseline', 'exec'), old.__dict__)
assert sub.SINGLE_MODULE
blocks = distinct_total = 0
for periods in [((2, 0), (-2, 4)), ((-1, 2), (-2, 0))]:
    cl = lattices.LatticeCluster('kagome', *periods)
    model = cl.heisenberg(1.0)
    for nup in (cl.N//2, cl.N//2+1):
        sectors = hs.sectors(cl, nup, cl.N-nup)
        requests.clear(); compiles.clear()
        stats = sub.precompile(model, nup, cl, sectors, stored='partial', reserve_vectors=4, mode='thread')
        compiled = set(compiles)
        assert len(compiles) == stats['distinct'] == stats['compiled'] == len(compiled)
        requests.clear()
        engines = []
        for k, ir, flip, pops, _ in sectors:
            before = len(requests)
            e = sub.SubEngine(model, nup, cl, k, ir, flip, device='gpu', point_ops=pops, stored='partial', reserve_vectors=4)
            assert len(requests) == before+1
            L, w, nu, cosets, nk, nb, real, fl, target, rank64 = e._src_args
            args = (L, w, e._m2, nu, cosets, nk, nb, real, fl, target, rank64)
            assert e.src == old.source(*args, incremental=e.incremental)
            src, M, divs, bcls, compact, code8 = e._stored_source()
            # Independently reproduce the baseline fmt='auto' decision.
            baseline_m = next(2 if m == 1 and e.real else m for m in range(1, 4096)
                              if np.max(np.abs(e._chars_all**m-1)) < 1e-8)
            baseline_divs = [d for d in range(1, e.group_order+1) if e.group_order % d == 0]
            baseline_bcls, classes = e._coupling_classes()
            count = len(classes)*len(baseline_divs)*baseline_m
            baseline_compact, baseline_code8 = count < 65536, count < 256
            assert (M, divs, bcls, compact, code8) == (baseline_m, baseline_divs, baseline_bcls, baseline_compact, baseline_code8)
            spec = dict(M=baseline_m, divs=baseline_divs, bcls=baseline_bcls, code8=baseline_code8) if baseline_compact else baseline_m
            assert src == old.source(*args, incremental=e.incremental, stored=spec)
            assert e.mod.code == src
            engines.append(e)
        assert set(requests) == compiled
        blocks += len(sectors); distinct_total += stats['distinct']
        # Two engines with identical generated code share global pointers, but have distinct tables.
        e = engines[0]
        k, ir, flip, pops, _ = sectors[0]
        f = sub.SubEngine(model, nup, cl, k, ir, flip, device='gpu', point_ops=pops, stored='partial')
        assert e.mod.globals is f.mod.globals
        # Force a partial build, then alternate products and check both the pointer and copy counts.
        for engine in (e, f):
            assert engine.dim >= 2
            assert engine.build_stored(budget_bytes=23*(engine.dim//2), partial=True)
            assert 0 < engine.stored_rows < engine.dim
        x = arr(np.zeros(e.dim)); y = arr(np.zeros(e.dim))
        for engine in (e, e, f, f, e, e):
            copies.clear(); engine.matvec(x, y)
            if engine is not getattr(sub, '_test_previous', None):
                assert copies and engine.mod.get_global('CPL').value == engine.dev['CPL'].data.ptr
            else:
                assert not copies
            sub._test_previous = engine
        del sub._test_previous
# Alternate policy, format, failure and named-sector paths.
cl = lattices.LatticeCluster('kagome', (-1, 2), (-2, 0)); model = cl.heisenberg(1.0); nup = cl.N//2
named = hs.sectors_named(cl, nup, cl.N-nup)
requests.clear(); compiles.clear()
info = sub.precompile(model, nup, cl, named, stored=False, mode='serial')
assert info['distinct'] == len(set(compiles))
first = named[0]
k, ir, flip, pops = first['k'], first['irrep'], first['flip'], first['allowed']
e = sub.SubEngine(model, nup, cl, k, ir, flip, device='gpu', point_ops=pops, stored=False)
assert e.mod.code == e.src and e.src in compiles
# Failed stored build leaves the original on-the-fly product usable.
assert not e.build_stored(budget_bytes=0, partial=True)
x = arr(np.zeros(e.dim)); y = arr(np.zeros(e.dim)); e.matvec(x, y)
# Explicit non-auto format gets a separate source; auto-selected engines reuse theirs.
f = sub.SubEngine(model, nup, cl, k, ir, flip, device='gpu', point_ops=pops, stored='partial')
before = len(requests)
assert f.build_stored(fmt=8)
assert len(requests) == before+1 and f._st['mod'].code != f.mod.code
sub.SINGLE_MODULE = False
requests.clear(); compiles.clear()
sec = hs.sectors(cl, nup, cl.N-nup)[0]
info = sub.precompile(model, nup, cl, [sec], stored='partial', mode='serial')
requests.clear()
k, ir, flip, pops, _ = sec
e = sub.SubEngine(model, nup, cl, k, ir, flip, device='gpu', point_ops=pops, stored='partial')
assert set(requests) == set(compiles) and len(requests) == 2
sub.SINGLE_MODULE = True
print(f'PASS: {blocks} blocks, {distinct_total} distinct scan sources; baseline source identity, reuse and shared binding')
