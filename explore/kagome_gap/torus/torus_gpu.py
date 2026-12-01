#!/usr/bin/env python3
"""Kagome tori with the layer DMRG of ed-compiler (labels S_z and momentum along a1), GPU with the far terms of gpu_far.py.

    torus_gpu.py ENGINE_DIR check out.json                      12-site torus, four sectors, GPU against the exact values;
                                                                48-site torus at D = 300: GPU against the host engine, sweep by sweep
    torus_gpu.py ENGINE_DIR run c L t D out.json sz=0 K=0 [sweeps=9] [cls=far|host] [seed=0] [save=file.npz] [extra=n] [sync=1] [direct=1]
    torus_gpu.py ENGINE_DIR ladder c L t out.json sz=1 K=0 Ds=500:1000:2000 [cls=far3|far|host] [close=8] [tol=1e-5] [seed=0] [save=f.npz]
                    one engine, the bond dimension raised step by step: four expansion sweeps (1e-2 ... 1e-5), then closing sweeps until
                    the energy moves by less than tol; energy, last change, seconds and pool peak per step
    Tori: 12 = 2 2 0, 36d = 6 2 2, 48 = 4 4 0, 108 = 6 6 0 (c L t: periods (c,0), (t,L)).
    torus_gpu.py ENGINE_DIR bench c L t D out.json sz=0 K=0 [sweeps=9]      the same run three times on one card: ProductFar with
                                                                          (sync, direct) = (1, 0) original, (0, 0), (0, 1); energies
                                                                          per sweep, seconds per sweep, pool peak; then the device
                                                                          product of every layer against the host product

run: the schedule of edc_dmrg_gpu.run (two warm-up sweeps with noise at D/4, D/2, the expansion ladder edc_dmrg.ALPHAS,
`sweeps` sweeps at D), then `extra` closing sweeps without expansion (tolerance 1e-6).  Recorded per sweep: energy,
seconds, products, the device profile; at the end <S_z> per layer.  sz = total S_z (nup = N/2 + sz), K = momentum along
a1 in units of 2 pi / c."""
import sys, os, json, time
V = sys.argv[1]; sys.path.insert(0, V); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, edc_dmrg as ed
from torus_layers import kagome_torus
import big_layers
big_layers.enable(ed, 12)                                              # rings of 12 spins (36d, 108); smaller layers unchanged

EXACT12 = {(6, 0): -5.444875216972, (6, 1): -5.165293465443, (7, 0): -5.062206850847, (7, 1): -5.062206850847}


def engine(name):
    if name == 'host':
        return ed.DMRG
    import gpu_far
    return gpu_far.DMRGFar3 if name == 'far3' else gpu_far.DMRGFar


def go(model, D, nup, K, cls, sweeps, seed, extra, log):
    if cls is ed.DMRG:
        E, eng, rows = _host_run(model, D, nup, K, sweeps, seed, log)
    else:
        import edc_dmrg_gpu as eg
        E, eng, rows = eg.run(model, D, nup, K, cls=cls, sweeps=sweeps, seed=seed, log=log)
    for k in range(extra):
        ts = time.perf_counter(); E = eng.sweep(D, 0.0, 1e-6, noise=0.0); rows.append(dict(sweep=len(rows) + 1, D=D, expansion=0.0, E=E, seconds=time.perf_counter() - ts, closing=True))
        log(f'  closing sweep {k+1}: E = {E:.10f} | {rows[-1]["seconds"]:.2f} s')
    return E, eng, rows


def _host_run(model, D, nup, K, sweeps, seed, log):
    import edc_dmrg_gpu_stub as st
    return st.run(model, D, nup, K, cls=ed.DMRG, sweeps=sweeps, seed=seed, log=log)


if __name__ == '__main__':
    mode = sys.argv[2]; log = lambda s: print(s, flush=True); res = dict(engine=open(os.path.join(V, 'FROZEN_AT')).read().strip() if os.path.exists(os.path.join(V, 'FROZEN_AT')) else V)
    if mode == 'verify':                                                # the energy an engine reports against <H> of its state rebuilt on the host engine
        import edc_dmrg_state as st_, gpu_far; out = sys.argv[3]; kw = dict(a_.split('=') for a_ in sys.argv[4:]); D = int(kw.get('D', 400))
        model = ed.Model(kagome_torus(4, 4, ed=ed)); res['verify'] = []
        for name in kw.get('engines', 'far3:far').split(':'):
            eng = engine(name)(model, 25, int(kw.get('K', 0)), seed=0)
            for Dw in (D//4, D//2):
                eng.sweep(Dw, 1e-2, 3e-5, noise=1e-2)
            for al in (1e-2, 1e-3, 1e-4, 0.0, 0.0, 0.0):
                E = eng.sweep(D, al, 3e-5 if al else 1e-6)
            Ed = st_.energy(eng, 0); path = os.path.join(os.getcwd(), f'verify_{name}.npz'); head = st_.save_state(eng, path)
            h = st_.load_state(path, model, cls=ed.DMRG); Eh = st_.energy(h, h.loaded['centre'])
            row = dict(engine=name, E_reported=E, E_own_environments=list(map(float, Ed)), E_host_rebuilt=list(map(float, Eh)), centre=head['centre'])
            res['verify'].append(row); log(f'{name}: reported {E:.10f} | <H> on its own environments {Ed[0]:.10f} (norm {Ed[1]:.6f}, residual {Ed[2]:.1e}) | <H> rebuilt on the host {Eh[0]:.10f} (centre {head["centre"]})')
            del eng, h
        json.dump(res, open(out, 'w'), indent=1); sys.exit()
    if mode == 'ladder':                                                # torus_gpu.py ENGINE ladder c L t out.json sz=1 K=0 Ds=500:1000:2000 [cls=far3] [close=8] [tol=1e-5] [seed=0]
        c, L, t, out = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; kw = dict(a_.split('=') for a_ in sys.argv[7:])
        lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); N = lat.N; nup = N//2 + int(kw.get('sz', 0)); K = int(kw.get('K', 0)); Ds = [int(x) for x in kw['Ds'].split(':')]
        close, tolE = int(kw.get('close', 8)), float(kw.get('tol', 1e-5)); cls = engine(kw.get('cls', 'far3'))
        if kw.get('cls', 'far3') in ('far', 'far3'):
            import gpu_far
            gpu_far.ProductFar.sync = False
        res.update(lattice=lat.name, N=N, nup=nup, sz=nup - N//2, K=K, engine_class=cls.__name__, steps=[]); t0 = time.perf_counter()
        log(f'{lat.name}: S_z {nup - N//2}, K {K}, bond dimensions {Ds}, engine {cls.__name__}')
        if 'start' in kw:                                              # continue a saved state (centre on layer 0, as saved after a sweep)
            import edc_dmrg_state as st_
            eng = st_.load_state(kw['start'], model, cls=cls, seed=int(kw.get('seed', 0))); res['start'] = kw['start']; assert eng.loaded['centre'] == 0
            log(f'start: {kw["start"]}, saved energy {eng.loaded["energy"]:.8f}, bonds up to {max(eng.loaded["bond_sizes"])}')
        else:
            eng = cls(model, nup, K, seed=int(kw.get('seed', 0)))
            for Dw in (max(min(Ds[0], 64), Ds[0]//4), max(min(Ds[0], 64), Ds[0]//2)):
                eng.sweep(Dw, 1e-2, 3e-5, noise=1e-2)
        if 'krylov' in kw:
            eng.krylov = int(kw['krylov'])
        if hasattr(eng, 'far_expand'):
            eng.far_expand = kw.get('farexp', '0') == '1'; res['far_expand'] = eng.far_expand
        for D in Ds:
            rows = []
            for al in (1e-2, 1e-3, 1e-4, 1e-5):                        # expansion to the new bond dimension
                ts = time.perf_counter(); E = eng.sweep(D, al, 3e-5); rows.append(dict(alpha=al, E=E, discarded=eng.stats['truncation'], seconds=time.perf_counter() - ts, largest_bond=max(eng.bond_sizes()), pool=getattr(eng, 'peak', 0)))
            for k in range(close):                                     # closing sweeps until the energy stops moving
                ts = time.perf_counter(); E = eng.sweep(D, 0.0, 1e-6); rows.append(dict(alpha=0.0, E=E, discarded=eng.stats['truncation'], seconds=time.perf_counter() - ts, largest_bond=max(eng.bond_sizes()), pool=getattr(eng, 'peak', 0)))
                if abs(rows[-1]['E'] - rows[-2]['E']) < tolE:
                    break
            peak = max(r_.get('pool', 0) for r_ in rows)/2**30 if rows and 'pool' in rows[0] else getattr(eng, 'peak', 0)/2**30
            step = dict(D=D, E=min(r_['E'] for r_ in rows if r_['alpha'] == 0.0), last_change=rows[-1]['E'] - rows[-2]['E'], discarded_last=rows[3]['discarded'],   # single-site sweeps discard only while expanding: the last expansion sweep (alpha 1e-5)
                        closing=sum(1 for r_ in rows if r_['alpha'] == 0.0),
                        seconds_per_closing_sweep=float(np.mean([r_['seconds'] for r_ in rows if r_['alpha'] == 0.0])), peak_pool_GiB=peak, elapsed=time.perf_counter() - t0, sweeps=rows)
            res['steps'].append(step); json.dump(res, open(out, 'w'), indent=1)
            log(f'D {D}: E = {step["E"]:.8f} | last change {step["last_change"]:+.1e} | discarded in the last expansion sweep {step["discarded_last"]:.1e} | {step["closing"]} closing sweeps, {step["seconds_per_closing_sweep"]:.1f} s each | pool peak {peak:.1f} GiB | elapsed {step["elapsed"]:.0f} s')
            if 'save' in kw:
                import edc_dmrg_state as st_
                try:
                    st_.save_state(eng, kw['save'].replace('.npz', f'_D{D}.npz'))
                except Exception as e:
                    log(f'state not saved: {type(e).__name__}: {e}')
        sys.exit()
    if mode == 'envcheck':                                              # device growth of the environments against the C library; then version 3g-far
        import gpu_far; out = sys.argv[3]; m48 = ed.Model(kagome_torus(4, 4, ed=ed))
        E, eng, rows = go(m48, 200, 25, 1, engine('far'), 3, 0, 0, lambda s: None); res['env'] = gpu_far.env_check(eng, 200)
        for x in res['env']:
            log(' '.join(f'{k} {v:.1e}' if isinstance(v, float) else f'{k} {v}' for k, v in x.items()))
        res['worst'] = max(v for x in res['env'] for k, v in x.items() if isinstance(v, float)); log(f'largest relative difference {res["worst"]:.1e}')
        m12 = ed.Model(kagome_torus(2, 2, ed=ed)); res['t12_far3'] = []
        for (nup, K), ex in EXACT12.items():
            E, eng, rows = go(m12, 64, nup, K, engine('far3'), 9, 0, 0, lambda s: None); res['t12_far3'].append(dict(nup=nup, K=K, E=E, diff=E - ex)); log(f'v3g-far, 12 sites nup {nup} K {K}: {E:.12f}, exact {ex:.12f}, difference {E-ex:+.1e}')
        for name in ('far3', 'far'):
            log(f'48 sites, D = 600, S_z = 1, K = 0, engine {name}'); t0 = time.perf_counter(); E, eng, rows = go(m48, 600, 25, 0, engine(name), 4, 0, 0, log)
            res[f'48_{name}'] = dict(E=E, seconds=time.perf_counter() - t0, rows=[{k: v for k, v in r_.items() if k != 'gpu'} for r_ in rows])
        json.dump(res, open(out, 'w'), indent=1); sys.exit()
    if mode == 'check':
        out = sys.argv[3]; m12 = ed.Model(kagome_torus(2, 2, ed=ed)); res['t12'] = []
        for (nup, K), ex in EXACT12.items():
            t0 = time.perf_counter(); E, eng, rows = go(m12, 64, nup, K, engine('far'), 9, 0, 0, lambda s: None)
            res['t12'].append(dict(nup=nup, K=K, E=E, exact=ex, diff=E - ex, seconds=time.perf_counter() - t0)); log(f'12 sites nup {nup} K {K}: {E:.12f}, exact {ex:.12f}, difference {E-ex:+.1e}')
        import gpu_far
        m48 = ed.Model(kagome_torus(4, 4, ed=ed)); E, eng, rows = go(m48, 300, 25, 1, engine('far'), 3, 0, 0, lambda s: None)
        res['hv_48_D300_sz1_K1'] = gpu_far.hv_check(eng); log('48 sites, S_z = 1, K = 1, after 5 sweeps at D <= 300: device product against the host product per layer: ' +
                                                              ', '.join(f'{x["layer"]}: {x["relative_difference"]:.1e} ({x["far_terms"]} far)' for x in res['hv_48_D300_sz1_K1']))
        res['t48'] = {}
        for name in ('far', 'host'):
            log(f'48 sites, D = 300, engine {name}'); t0 = time.perf_counter(); E, eng, rows = go(m48, 300, 24, 0, engine(name), 4, 0, 0, log)
            res['t48'][name] = dict(E=E, rows=[{k: v for k, v in r.items() if k != 'gpu'} for r in rows], seconds=time.perf_counter() - t0)
        a, b = res['t48']['far']['rows'], res['t48']['host']['rows']
        res['t48']['largest_difference_per_sweep'] = max(abs(x['E'] - y['E']) for x, y in zip(a, b)); log(f'48 sites: largest energy difference GPU - host over the sweeps {res["t48"]["largest_difference_per_sweep"]:.2e}')
        json.dump(res, open(out, 'w'), indent=1); sys.exit()
    c, L, t, D, out = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    kw = dict(a.split('=') for a in sys.argv[8:]); lat = kagome_torus(c, L, t, ed=ed); model = ed.Model(lat); N = lat.N
    nup = N//2 + int(kw.get('sz', 0)); K = int(kw.get('K', 0)); t0 = time.perf_counter()
    if kw.get('cls', 'far') == 'far':
        import gpu_far
        gpu_far.ProductFar.sync = kw.get('sync', '1') == '1'; gpu_far.ProductFar.direct = kw.get('direct', '1') == '1'
    if mode == 'bench':
        import gpu_far, cupy as cp
        res.update(lattice=lat.name, D=D, nup=nup, K=K, variants={})
        for name, sy, di in (('original (sync at every timing point, separate buffer)', True, False), ('no per-step sync', False, False), ('no per-step sync + direct accumulation', False, True)):
            gpu_far.ProductFar.sync, gpu_far.ProductFar.direct = sy, di; cp.get_default_memory_pool().free_all_blocks(); log(f'== {name}'); ts = time.perf_counter()
            E, eng, rows = go(model, D, nup, K, engine('far'), int(kw.get('sweeps', 9)), int(kw.get('seed', 0)), 0, log)
            res['variants'][name] = dict(E=E, seconds=time.perf_counter() - ts, energies=[r_['E'] for r_ in rows], seconds_per_sweep=[r_['seconds'] for r_ in rows],
                                         peak_pool_GiB=[r_.get('peak_pool_GiB') for r_ in rows], solve=[r_['solve'] for r_ in rows], svd=[r_['svd'] for r_ in rows], env=[r_['env'] for r_ in rows])
            if di:
                res['hv'] = gpu_far.hv_check(eng); log('device product against host product per layer: ' + ', '.join(f'{x["relative_difference"]:.1e}' for x in res['hv']))
            del eng
            json.dump(res, open(out, 'w'), indent=1)
        v = list(res['variants'].values()); res['largest_energy_difference_between_variants'] = max(abs(a - b) for x in v[1:] for a, b in zip(x['energies'], v[0]['energies']))
        log(f'largest energy difference between the variants over all sweeps: {res["largest_energy_difference_between_variants"]:.1e}')
        json.dump(res, open(out, 'w'), indent=1); sys.exit()
    log(f'{lat.name}: nup {nup}, K {K}, D {D}, engine {kw.get("cls", "far")}')
    E, eng, rows = go(model, D, nup, K, engine(kw.get('cls', 'far')), int(kw.get('sweeps', 9)), int(kw.get('seed', 0)), int(kw.get('extra', 0)), log)
    res.update(lattice=lat.name, N=N, c=c, L=L, t=t, D=D, nup=nup, sz=nup - N//2, K=K, E=E, seconds=time.perf_counter() - t0, rows=[{k: v for k, v in r.items()} for r in rows],
               bonds=[int(x) for x in eng.bond_sizes()])
    if 'save' in kw:
        import edc_dmrg_state as st
        st.save_state(eng, kw['save']); res['state'] = kw['save']
    json.dump(res, open(out, 'w'), indent=1); log(f'E = {E:.10f}, {res["seconds"]:.0f} s, wrote {out}')
