#!/usr/bin/env python3
"""One product of single symmetry blocks on one GPU: edc_glayout.LayoutEngine against edc_sub.SubEngine (matrix elements
on the fly; stored connectivity, whole or the rows that fit).
Usage: bench_engine.py kind A1x,A1y,A2x,A2y J1[,J2..] nup:block[:check] ... [tol=1e-10] [nosub] [nostored] [fold=..] [prec=fp64,fp32] [host] [real] [nev=4]
  real: complex blocks in their real form (real_form=True); nev: that many lowest levels in the check.
  check: also the lowest level by the layout engine and by the on-the-fly engine (shared Lanczos, the given tolerance);
         with prec=fp32 also the energy of the Ritz vector summed in double (host: the vector summed in host memory)."""
import sys, os, json, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc_lattices as L, edc_hubbard_sym as hs, edc_sub, edc_glayout

kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; J = [float(v) for v in sys.argv[3].split(',')]
cl = L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3])); model = cl.heisenberg(*J); N = cl.N
items = [x for x in sys.argv[4:] if x[0].isdigit()]
tol = next((float(x.split('=')[1]) for x in sys.argv if x.startswith('tol=')), 1e-10)
nosub = "nosub" in sys.argv; nostored = "nostored" in sys.argv; folds = next((x.split("=")[1].split(",") for x in sys.argv if x.startswith("fold=")), [None])
precs = next((x.split("=")[1].split(",") for x in sys.argv if x.startswith("prec=")), ['fp64']); host = 'host' in sys.argv
realf = 'real' in sys.argv; nev = next((int(x.split('=')[1]) for x in sys.argv if x.startswith('nev=')), 1)
sync = lambda: cp.cuda.Device().synchronize(); pool = cp.get_default_memory_pool()
for item in items:
    f = item.split(':'); nup, bi = int(f[0]), int(f[1]); check = len(f) > 2
    k, ir, fl, pops, mult = hs.sectors(cl, nup, N-nup)[bi]
    out = dict(kind=kind, N=N, J=J, nup=nup, block=bi, k_over_pi=[float(x/np.pi) for x in k], irrep=ir, flip=fl, mult=mult, tol=tol)
    for fold, prec in [(f_, p_) for f_ in folds for p_ in precs]:
        tag = ('' if fold is None else '_'+fold) + ('' if prec == 'fp64' else '_'+prec)
        try:
            kw = dict(expand='fly') if fold == 'none' else dict(fold=fold)
            kw['precision'] = prec; kw['real_form'] = realf
            g = edc_glayout.LayoutEngine(model, nup, cl, k, ir, fl, device='gpu', point_ops=pops, log=lambda *s: print('   ', *s, file=sys.stderr, flush=True), **kw)
            sync(); out.update(dim=g.dim, real=g.real, parts=g.p, group_order=g.group_order, real_form=bool(g.antiunitary), levels=g.levels, selfconjugate=g.selfconjugate,
                               layouts=[dict(pair=list(q), orbit=len(g._orbit[q]), K=l.nK, entries=l.nexp, bonds=g._bs[q]['nb']) for q, l in sorted(g._lays.items())])
            out['setup_layout'+tag] = g.setup_seconds; out['table_gib'+tag] = g.stored_bytes/2**30; out['fold_used'+tag] = g.expand+'/'+g.fold
            out['layout_product'+tag] = g.time_matvec(4); out['layout_pool_gib'+tag] = pool.total_bytes()/2**30
            if check:
                E, it, t = g.ground_energy(tol=tol, nev=nev); sync(); out['layout_E'+tag] = E; out['layout_steps'+tag] = it; out['layout_lanczos_seconds'+tag] = t
                out['pool_gib_after_lanczos'+tag] = pool.total_bytes()/2**30
                if prec == 'fp32' and nev == 1:
                    t0 = time.perf_counter(); psi, Er, res = hs.ground_state_vector(g, host=host); sync(); del psi
                    out['layout_E_double_sum'+tag] = Er; out['residual'+tag] = res; out['replay_seconds'+tag] = time.perf_counter()-t0
                    out['pool_gib_after_replay'+tag] = pool.total_bytes()/2**30
            del g
        except Exception as ex:
            out['layout_error'+tag] = repr(ex)[:300]
        pool.free_all_blocks()
    if not nosub:
        try:
            t0 = time.perf_counter(); e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='gpu', point_ops=pops, stored=0)
            sync(); out.update(sub_dim=e.dim, setup_fly=time.perf_counter()-t0, fly_product=e.time_matvec(2))
            if check:
                E, it, t = e.ground_energy(tol=tol); sync(); out.update(sub_E=E, sub_steps=it, sub_lanczos_seconds=t)
            del e
        except Exception as ex:
            out['fly_error'] = repr(ex)[:300]
        pool.free_all_blocks()
        if not nostored:
            try:
                t0 = time.perf_counter(); e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='gpu', point_ops=pops, stored='partial')
                sync(); st = getattr(e, '_st', None)
                if st is not None:
                    out.update(stored_rows=int(st.get('rows', e.dim)), stored_gib=getattr(e, 'stored_bytes', 0)/2**30, setup_stored=time.perf_counter()-t0,
                               stored_product=e.time_matvec(2))
                del e
            except Exception as ex:
                out['stored_error'] = repr(ex)[:300]
            pool.free_all_blocks()
    print(json.dumps(out), flush=True)
