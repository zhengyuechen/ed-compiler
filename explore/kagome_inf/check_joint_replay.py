#!/usr/bin/env python3
"""One-H100 joint replay checks: check_joint_replay.py ENGINE_DIR OUT.json [state=PATH] [slab=GB (default 0.02)].
The solve runs once per case; every variant starts from a fresh copy of that run's record.  No imports of region_test
(it runs at import).  The default state is YC8 D=120; production-size vectors are not needed to test stream ordering."""
import sys, os, time, json, pickle, gc, copy, threading
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_inf')); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
from scipy.linalg import eigh_tridiagonal
import edc.dmrg.layer as ed
import edc.umps.vumps as ug
import edc.umps.excitations as xg
import edc.hubbard.sym as hs
import edc.umps.block as ub
import edc.umps.slab as us
import umps
import big_layers


class PeakHook(cp.cuda.MemoryHook):
    name = 'joint_replay_peak'

    def __init__(self):
        self.pool = cp.get_default_memory_pool(); self.peak = self.pool.used_bytes()

    def malloc_postprocess(self, **kw):
        self.peak = max(self.peak, self.pool.used_bytes())


class HostBackground:
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, X):
        return X

    def _cblocks(self, l, X):
        return X


kw = dict(a.split('=', 1) for a in sys.argv[3:]); out = sys.argv[2]
state = kw.get('state', '${EDC_ROOT}/kagome_inf/out/states_yc8_4707867/yc8_D120.pkl'); slab = float(kw.get('slab', 0.02))
report = dict(state=state, slab_gb=slab, cases=[], checks=[])


def check(name, ok, **numbers):
    ok = bool(ok); report['checks'].append(dict(name=name, passed=ok, **numbers))
    print(f'{"PASS" if ok else "FAIL"} {name}: {numbers}', flush=True)


def save():
    with open(out, 'w') as f:
        json.dump(report, f, indent=1)


def relative(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def bitwise(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def slab_offsets(plans):
    return [ed._off(p.WL.astype(np.int64)*p.C) for p in plans] + [ed._off(p.R.astype(np.int64)*p.WR) for p in plans]


def make_excitation(hb, cap):
    if cap is None:
        return xg.ExcitationGPU(hb, (1, 0))
    try:
        return xg.ExcitationGPU(hb, (1, 0), slab_gb=cap)
    except (AssertionError, ValueError) as e:
        if 'label' not in str(e).lower() or ('slab' not in str(e).lower() and 'buffer' not in str(e).lower()):
            raise
        mod = hb.geo.mod; sub = lambda a: (a[0]-1, a[1] % mod); add = lambda a: (a[0]+1, a[1] % mod)
        dn = [{k: v for k, v in d.items() if v} for d in hb.dims]; labs = [set(d) | {add(k) for k in d} for d in dn]
        bn = hb.geo.bonds([{k: d.get(k, 0) for k in lb} for d, lb in zip(dn, labs)])
        bs = hb.geo.bonds([{k: d.get(sub(k), 0) for k in lb} for d, lb in zip(dn, labs)])
        plans = hb.geo.plans(bn) + hb.geo.plans(bs) + [ed.Plan(hb.geo.model, hb.geo.r0+l, bn[l], bs[l+1]) for l in range(hb.L)]
        need = max(us.largest(o) for o in slab_offsets(plans)); cap = need*8/2**30
        print(f'slab {e}; retry at largest label {need} numbers ({cap:.9g} GB)', flush=True)
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()   # the failed constructor's traceback must release its device arrays before retrying
    return xg.ExcitationGPU(hb, (1, 0), slab_gb=cap)


def api_checks(ex, eng, record, floor, row):
    A, B = np.array(record['A']), np.array(record['B']); m = len(A); _, U = eigh_tridiagonal(A, B[:m-1]); c = U[:, :1]
    def reset():
        eng._lanczos = copy.deepcopy(record)
    def replay(coef):
        reset(); return hs.lanczos(eng, maxit=m, seed=record['seed'], small=0, _coef=coef, v0=record.get('v0'))
    one = replay(c[:, 0]); many = replay(c)[0]; h0 = cp.asnumpy(many)
    check('A API 1-D vs one-column device replay', bitwise(cp.asnumpy(one), h0), relative=relative(cp.asnumpy(one), h0))
    del one, many; cp.get_default_memory_pool().free_all_blocks()
    reset(); before = eng.products; supplied, E1, r1 = hs.ground_state_vector(eng, refine=2, psi=h0.copy()); h1 = cp.asnumpy(supplied); del supplied
    products1 = eng.products-before
    reset(); before = eng.products; original, E2, r2 = hs.ground_state_vector(eng, refine=2); h2 = cp.asnumpy(original); del original
    products2 = eng.products-before; diff = relative(h1, h2); bound = max(10*floor, 1e-12)
    check('A API supplied lowest Ritz vector', abs(E1-E2) <= 1e-12*max(1, abs(E2)) and abs(r1-r2) <= 1e-3*abs(r2)+1e-14 and diff <= bound,
          energy_supplied=float(E1), energy_original=float(E2), residual_supplied=float(r1), residual_original=float(r2), relative=diff, bound=bound, products_supplied=products1, products_original=products2)
    reset(); r = hs._random_vector(cp, eng.dim, eng.real, 42); eng.project(r); r /= cp.linalg.norm(r)
    perturbed = cp.asarray(h0) + 1e-4*r; del r; before = eng.products
    refined, E, residual = hs.ground_state_vector(eng, refine=2, psi=perturbed); products = eng.products-before; est = float(B[-1]*abs(U[-1, 0]))
    limit = max(10*est, 1e-12*max(1, abs(E)))
    check('A API forced refinement', products > 1 and residual <= limit, products=products, energy=float(E), residual=float(residual), estimate=est, limit=limit)
    del refined, perturbed; cp.get_default_memory_pool().free_all_blocks()
    old = hs._HostRitzSums.accumulate; result = {}; device = cp.cuda.Device().id
    def fail(self, *args):
        raise RuntimeError('joint replay injected accumulation failure')
    def attempt():
        try:
            with cp.cuda.Device(device):
                reset(); hs.lanczos(eng, maxit=1, seed=record['seed'], small=0, _coef=c[:1], v0=record.get('v0'), _host=True)
        except Exception as e:
            result['error'] = str(e); result['type'] = type(e).__name__
    hs._HostRitzSums.accumulate = fail; t0 = time.perf_counter(); caller = threading.Thread(target=attempt, name='joint-exception-check', daemon=True)
    try:
        caller.start(); caller.join(timeout=5)
        workers = [t.name for t in threading.enumerate() if t.name.startswith('edc-ritz-host')]
        elapsed = time.perf_counter()-t0
        check('A API worker exception and shutdown', not caller.is_alive() and not workers and result.get('type') == 'RuntimeError' and 'injected' in result.get('error', ''), seconds=elapsed, live_workers=workers, **result)
        save()
        if caller.is_alive():                               # a broken join must fail promptly even with an executor thread alive
            os._exit(1)
    finally:
        hs._HostRitzSums.accumulate = old
    row['api_floor'] = floor


def run_case(name, hb, p, k, cap=None):
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); ex = make_excitation(hb, cap); ex.residuals = []   # lowest() sets this list (GMRES residuals); the solve here calls lanczos directly
    row = dict(case=name, p=float(p), k=k, n=ex.n, variants={}); report['cases'].append(row)
    if cap is not None:
        ranges = [len(us.ranges(o, ex._slab.size)) for o in slab_offsets(list(ex.PX)+list(ex.PN)+list(ex.PS))]
        row.update(slab_actual_gb=ex._slab.nbytes/2**30, slab_ranges=ranges)
        print(f'{name} slab requested {cap:g} GB, actual {row["slab_actual_gb"]:.9g} GB, label ranges {ranges}', flush=True)
        check(f'{name} uses several slab label ranges', ex.chunked and max(ranges) > 1)
    eng = xg._LanczosEngine(ex, p, 1e-12, abs(np.sin(p)) < 1e-14); cp.cuda.get_current_stream().synchronize(); t0 = time.perf_counter()
    w, m, _ = hs.lanczos(eng, tol=1e-12, maxit=900*k, seed=42, nev=k, stable=3, small=64)
    record = copy.deepcopy(eng._lanczos); row.update(levels=[float(e) for e in w], steps=m, seconds_solve=time.perf_counter()-t0, products_solve=eng.products)
    vectors = {}
    for variant, replay, host in [('sep1', 'separate', False), ('sep2', 'separate', False), ('joint_device', 'joint', False), ('joint_host_overlap', 'joint', True), ('joint_host_sync', 'joint', 'sync')]:
        eng._lanczos = copy.deepcopy(record); run = eng._lanczos; ex.ritz_vectors = {}; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        hook = PeakHook(); before = eng.products; cp.cuda.get_current_stream().synchronize(); t0 = time.perf_counter()
        with hook:
            est, residuals, extra = ex._residuals(eng, w, 'true', replay=replay, replay_host=host, keep_vectors=True)
            cp.cuda.get_current_stream().synchronize()
        seconds = time.perf_counter()-t0; count = eng.products-before; base = k*m if replay == 'separate' else m-1+k; refinement = count-base
        data = dict(seconds=seconds, products=count, products_returned=extra, products_without_refinement=base, refinement_products=refinement, run_changed=eng._lanczos is not run,
                    peak_in_use_bytes=hook.peak, estimates=est, residuals=residuals, energies=[ex.ritz_energies[q] for q in range(k)],
                    overlaps={f'{a}-{b}': v for (a, b), v in ex.overlaps.items()}, layer_weights=copy.deepcopy(ex.layer_weights), replay_info=copy.deepcopy(ex.replay_info))
        row['variants'][variant] = data; vectors[variant] = ex.ritz_vectors
        check(f'{name} {variant} counted products', refinement >= 0 and ((count == base) if not data['run_changed'] else count > base), counted=count, expected_without_refinement=base, refinement_products=refinement, refinement_ran=data['run_changed'])
        check(f'{name} {variant} replay count', data['replay_info']['products_replay_counted'] == ((m-1)*k if replay == 'separate' else m-1))
        print(f'{name} {variant}: {seconds:.3f} s, products {count}, peak {hook.peak/2**30:.6f} GB, stats {data["replay_info"]["stats"]}', flush=True)
        save()
    floor = max(relative(vectors['sep1'][q], vectors['sep2'][q]) for q in range(k)); row['reproducibility_floor'] = floor
    for variant in ('joint_device', 'joint_host_overlap', 'joint_host_sync'):
        data = row['variants'][variant]; baseline = row['variants']['sep1']; bound = max(10*floor, 1e-14 if variant == 'joint_device' else 1e-12)
        for q in range(k):
            a, b = vectors[variant][q], vectors['sep1'][q]; diff = relative(a, b)
            check(f'{name} {variant} vector {q}', diff <= bound, relative=diff, bound=bound, bitwise=bitwise(a, b))
            r, r0 = data['residuals'][q], baseline['residuals'][q]; E, E0 = data['energies'][q], baseline['energies'][q]
            check(f'{name} {variant} residual {q}', abs(r-r0) <= 1e-3*r0+1e-14, residual=r, baseline=r0)
            check(f'{name} {variant} Rayleigh energy {q}', abs(E-E0) <= 1e-12*max(1, abs(E0)), energy=E, baseline=E0)
            delta = float(np.max(np.abs(np.array(data['layer_weights'][q])-baseline['layer_weights'][q])))
            check(f'{name} {variant} layer weights {q}', delta <= 1e-12, max_difference=delta)
        delta = max((abs(v-baseline['overlaps'][key]) for key, v in data['overlaps'].items()), default=0.0)
        check(f'{name} {variant} overlaps', delta <= 1e-12, max_difference=delta)
    for q in range(k):
        check(f'{name} host overlap vs sync bitwise {q}', bitwise(vectors['joint_host_overlap'][q], vectors['joint_host_sync'][q]))
    a, b = row['variants']['joint_host_overlap']['peak_in_use_bytes'], row['variants']['sep1']['peak_in_use_bytes']
    check(f'{name} host device peak', a <= b, joint_host_bytes=a, separate_bytes=b)
    if name == 'A':
        api_checks(ex, eng, record, floor, row)
    save(); del vectors, eng, ex; gc.collect(); cp.get_default_memory_pool().free_all_blocks()


def main():
    st = pickle.load(open(state, 'rb')); c = st['c']; theta = float(st.get('theta_over_pi', 0.0))
    if theta:
        import edc.dmrg.twist as tw
        Mdl = lambda lat: tw.TwistModel(lat, theta*np.pi)
    else:
        Mdl = ed.Model
    m5 = Mdl(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims'])
    u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']; geo = ug.Geometry(m5, 4, r0=4)
    g = ug.UniformGPU(geo, st['dims'], batched=False).from_host(u); g.environments(tol=1e-12); report['energy_per_spin'] = g.e/(6*c); g.release(); del g
    big_layers.enable(ed, 12); mB = Mdl(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB)
    geoB = ug.Geometry(mB, 2, r0=2); gB = ug.UniformGPU(geoB, uB.dims, batched=False).from_host(uB); gB.slab_cap = int(slab*2**30/8)
    gB.environments(tol=1e-12); report['energy_per_spin_merged'] = gB.e/(6*c); gB.release(); del gB
    hb = HostBackground(geo, u); hbB = HostBackground(geoB, uB)
    for name, bg, p, k, cap in [('A', hb, 0.0, 2, None), ('B', hbB, 0.0, 2, slab), ('C', hb, np.pi/2, 2, None), ('D', hb, 0.0, 3, None)]:
        run_case(name, bg, p, k, cap)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        check('check script completed', False, error=repr(e)); save(); raise
    save(); sys.exit(0 if all(c['passed'] for c in report['checks']) else 1)
