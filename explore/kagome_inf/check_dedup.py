#!/usr/bin/env python3
"""Within-product B-term reuse against the original passes, on one H100 (no local numerical run).

    check_dedup.py ENGINE_DIR OUT.json [state=/path/to/state.pkl]

Three projected vectors per case, per-product step counts, then k=2 levels and true joint-replay residuals with both
settings.  Unchunked cases also check the label loops, unbatched transfers and complex vectors/split steps.  The state
and one-layer/merged construction are those of region_test.py hostbg=1; no VUMPS or change to the saved background.
"""
import sys, os, json, pickle, gc, time, traceback
from collections import Counter
V = os.path.abspath(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here); sys.path.insert(0, os.path.join(V, 'explore', 'kagome_gap', 'torus'))
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import edc_ublock as ub
from edc_uprobe import HostBackground
import umps
import big_layers

kw = dict(a.split('=', 1) for a in sys.argv[3:]); out = sys.argv[2]
state = kw.get('state', '${EDC_ROOT}/kagome_inf/out/states_yc8_4707867/yc8_D120.pkl')
result = dict(state=state, engine=V, cases=[], failed=[])


def check(ok, label, **data):
    print(('PASS ' if ok else 'FAIL ') + label + ' ' + str(data), flush=True)
    if not ok:
        result['failed'].append(dict(check=label, **data))
    return bool(ok)


def save():
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)


class Counts:
    """Separate B calls from transfers; also expose the fallback dispatches and every real split call."""
    def __init__(self, ex):
        self.count = Counter(); self.restore = []
        for obj, prefix, names in ((ex.steps, 'steps', ('left', 'right', 'open_left', 'right_h')),
                                   (ex, 'dispatch', ('_left_step', '_right_step', '_open_left', '_right_h'))):
            for name in names:
                old = getattr(obj, name); key = prefix + '.' + name.lstrip('_'); self.restore.append((obj, name, old))

                def wrap(*args, _old=old, _key=key, _name=name, **kw):
                    l = args[0]; self.count[f'{_key}[{l}]'] += 1
                    if _name in ('left', '_left_step', 'right', '_right_step'):
                        pos = 3 if 'left' in _name else 4; b = args[pos] if len(args) > pos else kw.get('B')
                        self.count[f'{_key}.{"B" if b is not None else "transfer"}[{l}]'] += 1
                    return _old(*args, **kw)
                setattr(obj, name, wrap)

    def close(self):
        for obj, name, old in self.restore:
            setattr(obj, name, old)
        self.restore.clear()


def products(ex, p, path, complex_x=False, split=False):
    rng = cp.random.default_rng(7); rows = []; counter = Counts(ex)
    try:
        for q in range(3):
            v = rng.standard_normal(ex.n)
            if complex_x:
                v = v + 1j*rng.standard_normal(ex.n)
            v = ex.project(v); v /= cp.linalg.norm(v); ys = []; counts = []; seconds = []
            for dedup in (False, True):
                ex.dedup = dedup; counter.count.clear(); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
                y = ex._apply_split(v, p) if split else ex.apply(v, p)
                cp.cuda.Device().synchronize(); seconds.append(time.perf_counter()-t0); ys.append(y); counts.append(dict(sorted(counter.count.items())))
            rel = float(cp.linalg.norm(ys[1]-ys[0]))/max(1e-300, float(cp.linalg.norm(ys[0])))
            check(np.isfinite(rel) and rel <= 1e-12, f'{path} vector {q}', relative_difference=rel)
            print(f'   {path} vector {q} calls before {counts[0]} after {counts[1]}', flush=True)
            if not ex.loops and (split or ex.chunked or not complex_x):
                mult = 2 if split or (ex.chunked and abs(np.sin(p)) >= 1e-14) else 1; L = ex.L
                expected = [dict(left=[2*mult]*(L-1)+[mult], right=[3*mult]+[4*mult]*(L-1), open_left=[2*mult]*L),
                            dict(left=[mult]*L, right=[2*mult]*L, open_left=[mult]*L)]
                for i, cnt in enumerate(counts):
                    actual = {name: [cnt.get(f'steps.{name}{".B" if name != "open_left" else ""}[{l}]', 0) for l in range(L)]
                              for name in ('left', 'right', 'open_left')}
                    check(actual == expected[i], f'{path} vector {q} counts dedup={bool(i)}', actual=actual, expected=expected[i])
            rows.append(dict(vector=q, relative_difference=rel, counts_before=counts[0], counts_after=counts[1], seconds_before=seconds[0], seconds_after=seconds[1]))
    finally:
        counter.close()
    return dict(path=path, products=rows, max_relative_difference=max(r['relative_difference'] for r in rows))


def levels(ex, p, label):
    runs = []
    for dedup in (False, True):
        ex.dedup = dedup
        w, _, info = ex.lowest(p, k=2, residuals='true', replay='joint', level_tol=1e-12)
        lv = sorted(info['levels'], key=lambda d: d['level']); res = [a['residual_true'] for a in lv]
        runs.append(dict(dedup=dedup, levels=w.tolist(), true_residuals=res, info=info))
        check(len(w) == 2 and len(res) == 2 and all(r is not None and np.isfinite(r) and r >= 0 for r in res),
              f'{label} lowest dedup={dedup}', levels=w.tolist(), true_residuals=res)
    a, b = (np.asarray(r['levels']) for r in runs); rel = np.abs(a-b)/np.maximum(1e-300, np.abs(a))
    check(len(a) == len(b) == 2 and np.all(np.isfinite(rel)) and np.all(rel <= 1e-12), f'{label} levels', relative_differences=rel.tolist())
    ratios = []
    for a, b in zip(runs[0]['true_residuals'], runs[1]['true_residuals']):
        ratios.append(1.0 if a == b == 0 else (max(a, b)/min(a, b) if a is not None and b is not None and min(a, b) > 0 else float('inf')))
    check(len(ratios) == 2 and all(np.isfinite(r) and r <= 1.5 for r in ratios), f'{label} true residuals', factors=ratios)
    return dict(runs=runs, level_relative_differences=rel.tolist(), true_residual_factors=ratios)


try:
    st = pickle.load(open(state, 'rb')); c = st['c']; big_layers.enable(ed, 12)
    theta = st.get('theta_over_pi', 0.0)
    if theta:
        import edc_twist as tw
        Mdl = lambda lat: tw.TwistModel(lat, theta*np.pi)
    else:
        Mdl = ed.Model
    m5 = Mdl(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims'])
    u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    mB = Mdl(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True))); cellB = umps.Cell(ed, mB, [2, 3]); uB = ub.block_uniform(u, cellB)
    backgrounds = dict(one_layer=HostBackground(ug.Geometry(m5, 4, r0=4), u), merged_pair=HostBackground(ug.Geometry(mB, 2, r0=2), uB))
    cases = [('merged_full', 'merged_pair', (1, 0), 0.0, 4.0, False),
             ('merged_chunked', 'merged_pair', (1, 0), 0.0, 0.02, True),
             ('one_layer', 'one_layer', (1, 0), 0.0, None, False),
             ('merged_complex_chunked', 'merged_pair', (1, 0), 0.5*np.pi, 0.02, True),
             ('trivial', 'merged_pair', (0, 0), 0.0, 4.0, False)]
    for label, space, sigma, p, slab, chunked in cases:
        row = dict(case=label, space=space, sigma=sigma, p=p, slab_gb=slab, paths=[]); result['cases'].append(row)
        ex = None
        try:
            ex = xg.ExcitationGPU(backgrounds[space], sigma, slab_gb=slab, dedup=False)
            row.update(L=ex.L, parameters=ex.n, chunked=ex.chunked, lean=ex.lean, regularize=ex.regularize)
            check(ex.chunked == chunked, label + ' slab mode', chunked=ex.chunked, expected=chunked)
            if chunked:
                parts = [len(g['R4']) for g in ex.steps.gr]; row['R4_label_ranges'] = parts
                ranges = [{name: len(g[name]) for name in ('L2', 'L4', 'L6', 'R4', 'R6', 'R8', 'C3', 'C5', 'C7')} for g in ex.steps.gr]
                row['slab_label_ranges'] = ranges
                check(max(n for g in ranges for n in g.values()) > 1, label + ' several label ranges', ranges=ranges)
            if sigma == (0, 0):
                check(ex.trivial and ex.regularize, label + ' regularised solves')
            row['paths'].append(products(ex, p, label, complex_x=bool(p)))
            if not ex.chunked:
                ex.loops = True; row['paths'].append(products(ex, p, label + '/loops'))
                ex.batched = False; row['paths'].append(products(ex, p, label + '/loops_unbatched'))
                ex.loops = False; row['paths'].append(products(ex, p, label + '/grouped_unbatched'))
                row['paths'].append(products(ex, p, label + '/split_unbatched', complex_x=True, split=True))
                ex.batched = True; row['paths'].append(products(ex, p, label + '/complex_loops', complex_x=True))
            row['max_relative_difference'] = max(r['max_relative_difference'] for r in row['paths'])
            save(); row['lowest'] = levels(ex, p, label)
        except Exception as e:
            check(False, label + ' exception', error=repr(e)); traceback.print_exc()
        finally:
            del ex; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); save()
    result['max_relative_difference'] = max((r.get('max_relative_difference', 0.0) for r in result['cases']), default=0.0)
except Exception as e:
    check(False, 'setup exception', error=repr(e)); traceback.print_exc()
save()
print(('FAIL' if result['failed'] else 'PASS') + f' check_dedup; max relative difference {result.get("max_relative_difference")}; {len(result["failed"])} failures', flush=True)
sys.exit(1 if result['failed'] else 0)
