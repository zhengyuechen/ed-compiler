#!/usr/bin/env python3
"""One-H100 acceptance (never run on a login Mac).

    check_split_a.py ENGINE_DIR OUT.json [state=/path/to/yc8_D800.pkl] [slab=GB, default 4; 0.02 at D=120 uses label ranges]

Default: YC8 D120. Baseline source is read from main 8f91b8b, not from the
modified default path. Both schedules run three products and a joint true-residual
solve. Levels: 1e-11 relative (the distributed Lanczos sums two partial dots, so the run is not bit-identical);
true residuals at most twice the single-card ones; overlaps 1e-8 absolute; layer weights 1e-6 relative (set before the run).
"""
import sys, os, json, hashlib, subprocess, types, traceback, gc
import region_dist as driver


def legacy(engine):
    modules = []
    for name in ('edc_umps_gpu', 'edc_uexc_gpu'):
        copy = os.path.join(engine, 'explore', 'kagome_inf', '_baseline_8f91b8b', name+'.py')   # cluster trees have no .git: a copy of the file at 8f91b8b
        source = open(copy).read() if os.path.exists(copy) else subprocess.check_output(['git', '-C', engine, 'show', '8f91b8b:'+name+'.py'], text=True)
        mod = types.ModuleType('_split_original_'+name); exec(compile(source, '8f91b8b:'+name+'.py', 'exec'), mod.__dict__); modules.append(mod)
    modules[1].ug = modules[0]
    return modules[1]


def arrays(ex):
    import numpy as np
    import cupy as cp
    out = {}
    def visit(name, x):
        if isinstance(x, cp.ndarray):
            h = hashlib.sha256()
            for i in range(0, x.size, 1 << 20):
                h.update(cp.asnumpy(x.ravel()[i:i+(1 << 20)]).tobytes())
            out[name] = (list(x.shape), str(x.dtype), h.hexdigest())
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                visit(name+'.'+str(i), v)
        elif x is not None and np.isscalar(x):
            out[name] = x.item() if hasattr(x, 'item') else x
    for name in ('UAL', 'ARs', 'AL', '_SLs', '_SRa', 'RHs', 'GRs', 'E_ref'):
        visit(name, getattr(ex, name, None))
    for name in ('AC', 'AL', 'AR', 'C', 'LH', 'GL', 'RH', 'GR'):
        visit('g.'+name, getattr(ex.g, name, None))
    for name in ('_lx0', '_rx0', '_dLH', 'e'):
        visit('g.'+name, getattr(ex.g, name, None))
    for name in ('LBb', 'LXb', 'R1b', 'RBb', 'RYb', 'outL', 'outX', 'out1', 'outh', 'outy'):
        visit('steps.'+name, getattr(ex.steps, name))
    for name in ('BL', 'BR'):
        for l, T in enumerate(getattr(ex, name) or []):
            if T is not None:
                for key in ('E', 'F', 'out'):
                    visit(name+'.'+str(l)+'.'+key, getattr(T, key, None))
    for name in ('TN', 'TS', 'TX'):
        for l, T in enumerate(getattr(ex, name)):
            if T is not None:
                for key, x in vars(T).items():
                    if isinstance(x, cp.ndarray):
                        visit(name+'.'+str(l)+'.'+key, x)
    return out


def main():
    driver.paths(sys.argv[1])
    import numpy as np
    import cupy as cp
    import edc_uexc_gpu as xg
    import edc_uexc_dist as dist
    import edc_hubbard_sym as hs
    import edc_dmrg_gpu2 as e2
    kw = dict(a.split('=', 1) for a in sys.argv[3:])
    state = kw.get('state', '${EDC_ROOT}/kagome_inf/out/states_yc8_4707867/yc8_D120.pkl')
    slab = float(kw.get('slab', 4))                                  # small slab=GB: slab stacks in several label ranges (the production path at D = 1560)
    hb, _, meta = driver.background(state); e2._scaled(hb.geo.model); cp.cuda.Device().synchronize()
    report = dict(meta, shared_device_bytes=cp.get_default_memory_pool().used_bytes(), checks=[], schedules={}); failed = False

    def check(name, ok, **data):
        nonlocal failed
        failed |= not bool(ok); report['checks'].append(dict(name=name, passed=bool(ok), **data))
        print(('PASS ' if ok else 'FAIL ')+name+(' '+json.dumps(data) if data else ''), flush=True)
        json.dump(report, open(sys.argv[2], 'w'), indent=1)

    def compare(name, a, b, tol=0, absolute=False):
        bitwise = a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        rel = float(np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny)) if a.shape == b.shape else float('inf')
        error = float(np.max(np.abs(a-b), initial=0)) if absolute and a.shape == b.shape else rel
        check(name, bitwise or (tol > 0 and error <= tol), bitwise=bitwise, relative_error=rel, error=error,
              tolerance=tol, criterion='absolute' if absolute else 'relative')

    old = legacy(sys.argv[1]); baseline = {}
    def single(link, klass, explicit=False):
        def work(pool, hook):
            args = dict(own={0, 1}, link=link) if explicit else {}
            ex = klass(hb, (1, 0), slab_gb=slab, **args); cp.cuda.get_current_stream().synchronize()
            result = dict(arrays=arrays(ex), resident=pool.used_bytes(), parameters=ex.n, xoff=ex.xoff.tolist(), inputs=[], outputs=[], chunked=bool(ex.chunked))
            ex.residuals = []
            for i in range(3):
                x = hs._random_vector(cp, ex.n, True, i); result['inputs'].append(cp.asnumpy(x))
                result['outputs'].append(cp.asnumpy(ex.apply(x, 0.0))); del x
            w, _, info = ex.lowest(0.0, k=2, maxit=900, level_tol=1e-12, residuals='true', replay='joint', replay_host=True)
            result.update(levels=w, residuals=np.array([r['residual_true'] for r in info['levels']]),
                          overlaps=info['overlaps'], weights=ex.layer_weights, info=info)
            del ex; gc.collect(); return result
        return driver.rank_context(link, work)
    baseline = single(dist.SoloLink(), old.ExcitationGPU)
    solo = single(dist.SoloLink(), xg.ExcitationGPU, True)
    report['slab_gb'] = slab; report['chunked'] = solo['chunked']; print(f'slab {slab} GB, label-range slabs (chunked): {solo["chunked"]}', flush=True)
    check('SoloLink construction and background bitwise vs 8f91b8b', solo['arrays'] == baseline['arrays'])
    for i in range(3):
        compare('SoloLink apply '+str(i), solo['outputs'][i], baseline['outputs'][i])
    compare('SoloLink levels', solo['levels'], baseline['levels'])
    compare('SoloLink true residuals', solo['residuals'], baseline['residuals'])
    single_resident = solo['resident']; del solo
    for schedule in ('sequential', 'interleaved'):
        endpoints = dist.PairLink.make()
        def worker(link):
            def work(pool, hook):
                ex = xg.ExcitationGPU(hb, (1, 0), slab_gb=slab, own={link.rank}, link=link, schedule=schedule)
                cp.cuda.get_current_stream().synchronize(); resident = pool.used_bytes(); snap = arrays(ex)
                envmax = max(max(int(o[-1]), 1) for offsets in (ex.oLB, ex.oLX, ex.oR1, ex.oRY) for o in offsets)*8
                products = []; outputs = []; ex.residuals = []
                for i in range(3):
                    begin = len(link.records); x = cp.asarray(baseline['inputs'][i][ex.vstart:ex.vstop])
                    outputs.append(cp.asnumpy(ex.apply(x, 0.0))); del x
                    products.append(dict(driver.message_report(link, begin), list=link.records[begin:].copy()))
                random = cp.asnumpy(dist.random_slice(cp, ex.global_n, ex.vstart, ex.vstop, True, 0))
                begin = len(link.records)
                w, _, info = ex.lowest(0.0, k=2, maxit=900, level_tol=1e-12, residuals='true', replay='joint', replay_host=True)
                result = dict(rank=link.rank, arrays=snap, resident=resident, outputs=outputs, levels=w,
                              residuals=np.array([r['residual_true'] for r in info['levels']]), overlaps=info['overlaps'], weights=ex.layer_weights,
                              info=info, products=products, envmax=envmax, peak_in_use=hook.peak, peak_pool=hook.reserved,
                              random=random, solve_messages=driver.message_report(link, begin, sum(info['products_counted'].values())))
                del ex; gc.collect(); return result
            return driver.rank_context(link, work)
        ranks = driver.threads(endpoints, worker)
        report['schedules'][schedule] = []
        for r in ranks:
            rank = r['rank']; prefix = schedule+' rank '+str(rank)
            # Only locally retained arrays appear; compare them to the same baseline paths.
            check(prefix+' owned construction/background bitwise', all(baseline['arrays'].get(k) == v for k, v in r['arrays'].items()))
            a, b = baseline['xoff'][rank:rank+2]
            compare(prefix+' sliced RNG bitwise', r['random'], baseline['inputs'][0][a:b])
            for i in range(3):
                a, b = baseline['xoff'][rank:rank+2]
                compare(prefix+' apply '+str(i), r['outputs'][i], baseline['outputs'][i][a:b], 1e-14)
                product = r['products'][i]; check(prefix+' environment-only messages '+str(i), product['largest_message'] <= r['envmax'],
                                                  count=product['messages'], bytes=product['bytes'], largest=product['largest_message'], environment_max=r['envmax'])
            compare(prefix+' levels (distributed dots sum two partial dots: bitwise not expected; 1e-11 relative)', r['levels'], baseline['levels'], 1e-11)
            check(prefix+' true residuals at most twice the single-card ones', all(x <= 2*y + 1e-12 for x, y in zip(r['residuals'], baseline['residuals'])), residuals=list(map(float, r['residuals'])), single=list(map(float, baseline['residuals'])))
            keys = sorted(baseline['overlaps'])
            compare(prefix+' overlaps', np.array([r['overlaps'][k] for k in keys]), np.array([baseline['overlaps'][k] for k in keys]), 1e-8, absolute=True)
            compare(prefix+' layer weights', np.array(list(r['weights'].values())), np.array(list(baseline['weights'].values())), 1e-6)
            check(prefix+' resident below solo', r['resident'] < single_resident, resident=r['resident'], solo=single_resident)
            report['schedules'][schedule].append({k: v for k, v in r.items() if k not in ('arrays', 'outputs', 'levels', 'residuals', 'weights', 'random')})
        for i in range(3):
            records = [v for r in ranks for v in r['products'][i]['list']]
            calls = sum(v['name'] in ('left.transfer:in0', 'right.transfer:in0') for v in records)
            check(schedule+' message plan '+str(i), len(records) == 21+2*calls, count=len(records), expected=21+2*calls, transfer_calls=calls)
        compare(schedule+' rank levels', ranks[0]['levels'], ranks[1]['levels'])
        compare(schedule+' rank residuals', ranks[0]['residuals'], ranks[1]['residuals'])
    report['passed'] = not failed; json.dump(report, open(sys.argv[2], 'w'), indent=1)
    return int(failed)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        print('FAIL split-A check raised an exception', flush=True); traceback.print_exc(); sys.exit(1)
