#!/usr/bin/env python3
"""Time per product and per vector of the engines that an FTLM block can use, on one symmetry block (GPU).

Variants (comma list, default all):
  sub64:K   edc.ed.sub.SubEngine, double-precision vectors, batched product of K vectors (thermo_run.py's default path)
  sub32:K   edc.ed.sub.SubEngine, single-precision vectors (sums in double), batched product of K vectors
  sub16:K   edc.ed.sub.SubEngine, half-precision vector storage, batched product of K vectors
  lay64     edc.ed.glayout.LayoutEngine (fastest form that fits), double precision, one vector per product
  lay32     edc.ed.glayout.LayoutEngine, single precision, one vector per product
For each: set-up time, then `reps` timed products after one warm-up; reports seconds per product and per vector, and
the Rayleigh quotient <x|Hx>/<x|x> of a fixed random vector of that engine's basis (a sanity number: equal in
distribution, not bit-equal, across engines whose bases differ).

Usage: ftlm_engine_ab.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK [--variants ...] [--reps 3] [--out file.json]"""
import sys, os, json, time, math, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.sub as edc_sub, edc.ed.glayout as edc_glayout

ap = argparse.ArgumentParser()
ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
ap.add_argument('nup', type=int); ap.add_argument('block', type=int)
ap.add_argument('--variants', default='sub64:2,sub32:4,sub16:8,lay64,lay32'); ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--out', default='')
args = ap.parse_args()
a = [int(v) for v in args.vectors.split(',')]; J = [float(v) for v in args.J.split(',')]
cl = L.LatticeCluster(args.kind, (a[0], a[1]), (a[2], a[3])); N = cl.N
model = edc.SpinHalfModel(N)
for sh, Jv in enumerate(J, start=1):
    if Jv:
        for b0, b1 in cl.bonds(sh):
            model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*args.alpha)
blocks = hs.sectors(cl, args.nup, N-args.nup)
k, ir, fl, pops, mult = blocks[args.block]
sync = lambda: cp.cuda.Device().synchronize()
res = dict(kind=args.kind, vectors=a, J=J, alpha=args.alpha, nup=args.nup, block=args.block, irrep=ir, flip=fl,
           k_over_pi=[v/math.pi for v in k], gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), runs=[])


def free_all():
    cp.get_default_memory_pool().free_all_blocks(); cp.get_default_pinned_memory_pool().free_all_blocks()


for var in args.variants.split(','):
    name, _, kk = var.partition(':'); K = int(kk) if kk else 1
    free_all(); sync(); t0 = time.perf_counter()
    try:
        if name.startswith('sub'):
            prec = {'sub64': 'fp64', 'sub32': 'fp32', 'sub16': 'fp16'}[name]
            e = edc_sub.SubEngine(model, args.nup, cl, k, ir, fl, device='gpu', point_ops=pops, precision=prec)
            st = getattr(e, '_st', None) is not None
            dt = (np.float64 if e.real else np.complex128) if prec == 'fp64' else ((np.float32 if e.real else np.complex64) if prec == 'fp32' else None)
            if prec == 'fp16':
                dt = np.float16 if e.real else None
            assert dt is not None, 'complex half-precision layout not handled in this script'
            e.group = K; apply = e.batched(K)
            X = cp.asarray(np.random.default_rng(1).standard_normal((e.dim, K)).astype(dt)); Y = cp.zeros_like(X)
        else:
            prec = 'fp64' if name == 'lay64' else 'fp32'
            e = edc_glayout.LayoutEngine(model, args.nup, cl, k, ir, fl, device='gpu', point_ops=pops, precision=prec)
            st = None; dt = e.dtype
            x = cp.asarray(np.random.default_rng(1).standard_normal(e.dim).astype(dt)); y = cp.zeros_like(x)
            apply = lambda X_, Y_, accumulate=False: e.matvec(X_, Y_, accumulate=accumulate)
            X, Y = x, y
        sync(); t1 = time.perf_counter()
        apply(X, Y, accumulate=False); sync(); t2 = time.perf_counter()      # warm-up (includes any first compilation)
        ts = []
        for _ in range(args.reps):
            sync(); ta = time.perf_counter(); apply(X, Y, accumulate=False); sync(); ts.append(time.perf_counter()-ta)
        Xd = X.astype(np.float64 if (X.dtype.kind == 'f') else np.complex128); Yd = Y.astype(Xd.dtype)
        rq = float(cp.real(cp.vdot(Xd, Yd)) / cp.real(cp.vdot(Xd, Xd)))
        tp = float(np.median(ts)); nvec = K if name.startswith('sub') else 1
        rec = dict(variant=var, dim=int(e.dim), real=bool(e.real), stored=st, setup_s=t1-t0, warmup_s=t2-t1, product_s=tp,
                   per_vector_s=tp/nvec, ns_per_state_vector=tp/nvec/e.dim*1e9, rayleigh=rq,
                   pool_gib=cp.get_default_memory_pool().total_bytes()/2**30, info={k_: str(v) for k_, v in
                   dict(expand=getattr(e, 'expand', None), fold=getattr(e, 'fold', None)).items() if v is not None})
    except Exception as ex:                                               # out of memory or unsupported form: record and go on
        rec = dict(variant=var, error=f'{type(ex).__name__}: {ex}'[:300])
    print(json.dumps(rec), flush=True); res['runs'].append(rec)
    for v in ('e', 'X', 'Y', 'x', 'y', 'Xd', 'Yd', 'apply'):
        globals().pop(v, None)
    free_all()
if args.out:
    json.dump(res, open(args.out, 'w'), indent=1)
