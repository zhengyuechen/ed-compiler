#!/usr/bin/env python3
"""Where the host memory and time of the YC12 two-layer construction go (region_test on YC12 D ~ 100 with 18-spin sparse
merged layers used 251 GB and 2 h 55 min without reaching the merged state).  Steps of region_test, each followed by elapsed time,
current and peak resident memory; inside the merged model every SiteKind, BondKind and transform call is timed.

    yc12_merge_profile.py ENGINE_DIR state.pkl [stop=model|cell|merge|geometry|environments]"""
import sys, os, time, pickle, resource
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import edc_dmrg as ed
import edc_ublock as ub
import umps
import big_layers
import edc_sparse_layers as esl

kw = dict(a.split('=', 1) for a in sys.argv[3:]); stop = kw.get('stop', 'environments'); T0 = time.perf_counter()


def cur():
    for line in open('/proc/self/status'):
        if line.startswith('VmRSS'):
            return int(line.split()[1])/2**20
    return 0.0


def mark(s):
    print(f'{time.perf_counter()-T0:8.1f} s   current {cur():7.2f} GB   peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:7.2f} GB   {s}', flush=True)


st = pickle.load(open(sys.argv[2], 'rb')); c = st['c']; mark('state loaded')
big_layers.enable(ed, 12); esl.enable(ed, 13, 20); mark('dense layers up to 12 spins, sparse 13-20')
m5 = ed.Model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']; mark('one-layer model and state')
sk_init, bk_init, tr = ed.SiteKind.__init__, ed.BondKind.__init__, ed.SiteKind.transform; stats = dict(transform_calls=0, transform_seconds=0.0)


def sk_wrap(self, ys, *a, **k):
    t = time.perf_counter(); sk_init(self, ys, *a, **k); mark(f'   SiteKind of {len(ys)} spins: {time.perf_counter()-t:.1f} s')


def bk_wrap(self, KL, KR, *a, **k):
    t = time.perf_counter(); n0, s0 = stats['transform_calls'], stats['transform_seconds']; bk_init(self, KL, KR, *a, **k)
    mark(f'   BondKind {KL.n} -> {KR.n} spins: {self.NT} terms, {time.perf_counter()-t:.1f} s, {stats["transform_calls"]-n0} transforms ({stats["transform_seconds"]-s0:.1f} s)')


def tr_wrap(self, O, dm, dq):
    t = time.perf_counter(); r = tr(self, O, dm, dq); stats['transform_calls'] += 1; stats['transform_seconds'] += time.perf_counter()-t; return r


ed.SiteKind.__init__, ed.BondKind.__init__, ed.SiteKind.transform = sk_wrap, bk_wrap, tr_wrap
lat = ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True)); mark(f'merged lattice: layers of {[len(y) for y in lat.layers]} spins')
mB = ed.Model(lat); mark(f'merged model: {len(mB.kinds)} kinds, {len(mB.bkinds)} bond kinds, {len(mB.fkinds)} far kinds')
nz = lambda t: sum(len(x[2]) for x in t)
for i, bk in enumerate(mB.bkinds):
    print(f'      bond kind {i}: {bk.NT} terms, non-zeros X {nz(bk.X)}, Y {nz(bk.Y)}', flush=True)
if stop == 'model':
    sys.exit(0)
cellB = umps.Cell(ed, mB, [2, 3]); mark('merged cell (umps.Cell: blocks of H and of the coupling terms)')
if stop == 'cell':
    sys.exit(0)
uB = ub.block_uniform(u, cellB); mark('merged state (block_uniform)')
if stop == 'merge':
    sys.exit(0)
import edc_umps_gpu as ug
geoB = ug.Geometry(mB, 2, r0=2); mark('merged geometry (plans and tables)')
if stop == 'geometry':
    sys.exit(0)
gB = ug.UniformGPU(geoB, uB.dims, batched=False).from_host(uB); mark('merged state on the device')
gB.environments(tol=1e-12); mark(f'merged environments: energy per spin {gB.e/(6*c):.12f}')
print('yc12_merge_profile: done', flush=True)
