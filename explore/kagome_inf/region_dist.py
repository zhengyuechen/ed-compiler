#!/usr/bin/env python3
"""Merged-pair split A, phase 1 (one H100; no cluster transport yet).

    region_dist.py ENGINE_DIR state.pkl OUT.json [cases=1:0:0 nev=2 maxit=900]
        [residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=4 replay=joint replay_host=1]
        [link=solo|pairthreads|edclink schedule=sequential|interleaved] [backend=auto|ipc|tcp (edclink)]
    edclink: two processes (srun --ntasks=2 --gpu-bind=none), one per card; rank 0 writes OUT.json, rank 1 OUT.json.rank1

Pair threads use separate streams and pools: the peaks belong to each endpoint,
with immutable model tables in a separately reported shared pool. Both endpoints
share the one physical card. These are correctness runs,
not a two-card timing measurement. Phase 2 supplies an edc_link endpoint below.
"""
import sys, os, time, json, pickle, gc
from concurrent.futures import ThreadPoolExecutor


def paths(engine):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, engine); sys.path.insert(0, here); sys.path.insert(0, os.path.join(engine, 'explore', 'kagome_gap', 'torus'))


class HostBackground:
    def __init__(self, geo, uh):
        self.geo = geo; self.L = geo.L; self.dims = uh.dims; self.bond = geo.bonds(uh.dims); self.P = geo.plans(self.bond)
        self.AC, self.AL, self.AR, self.C = uh.AC, uh.AL, uh.AR, uh.C

    def _blocks(self, l, x):
        return x

    def _cblocks(self, l, x):
        return x


def background(state, theta=None):
    import numpy as np
    import edc_dmrg as ed
    import edc_umps_gpu as ug
    import edc_ublock as ub
    import umps, big_layers
    st = pickle.load(open(state, 'rb')); c = st['c']; theta = st.get('theta_over_pi', 0.0) if theta is None else theta
    if theta:
        import edc_twist as tw
        model = lambda lat: tw.TwistModel(lat, theta*np.pi)
    else:
        model = ed.Model
    m = model(ed.kagome_cylinder(5, c)); cell = umps.Cell(ed, m, [4, 5, 6, 7])
    u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
    t = time.perf_counter(); big_layers.enable(ed, 12); mb = model(ub.block_lattice(ed, ed.kagome_cylinder(6, c, tail=True)))
    cb = umps.Cell(ed, mb, [2, 3]); tm = time.perf_counter()-t
    t = time.perf_counter(); uh = ub.block_uniform(u, cb); iso, ac = ub.gauge_errors(uh)
    hb = HostBackground(ug.Geometry(mb, 2, r0=2), uh)
    meta = dict(state=state, c=c, theta_over_pi=theta, D=max(sum(d.values()) for d in st['dims']),
                bond_dimensions=[sum(d.values()) for d in st['dims']], seconds_model=tm, seconds_merge=time.perf_counter()-t,
                merged_isometry_error=iso, merged_gauge_error=ac)
    return hb, uh, meta


_EDC = None


def open_edclink(backend='auto'):
    """Open this process's edc_link endpoint before any CUDA work: it selects the device (SLURM_LOCALID), and the model tables
    uploaded by background() must live on that device."""
    global _EDC
    if _EDC is None:
        import edc_link, edc_uexc_dist as dist
        _EDC = dist.EdcLinkAdapter(edc_link.Link.open(backend=backend))
    return _EDC


def links(kind):
    import edc_uexc_dist as dist
    if kind == 'solo':
        return (dist.SoloLink(),)
    if kind == 'pairthreads':
        return dist.PairLink.make()
    if kind == 'edclink':
        return (open_edclink(),)
    raise ValueError('link must be solo, pairthreads or edclink')


def threads(endpoints, fn):
    import cupy as cp
    import edc_dmrg_gpu3g as e3g
    e3g._cublas()                                                    # its lazy library discovery is process-global
    cp.cuda.get_current_stream().synchronize()                       # read-only model tables were uploaded by the caller
    def work(link):
        try:
            return fn(link)
        except BaseException:
            if hasattr(link, 'abort'):
                link.abort()
            raise
    with ThreadPoolExecutor(max_workers=len(endpoints), thread_name_prefix='edc-split') as pool:
        jobs = [pool.submit(work, link) for link in endpoints]
        return [job.result() for job in jobs]


def rank_context(link, fn, memhook=True):
    import cupy as cp
    class PeakHook(cp.cuda.MemoryHook):
        name = 'split-peak'

        def __init__(self, pool):
            self.pool = pool; self.peak = 0; self.reserved = 0

        def malloc_postprocess(self, **kw):
            self.peak = max(self.peak, self.pool.used_bytes()); self.reserved = max(self.reserved, self.pool.total_bytes())

    pool = cp.cuda.MemoryPool(); hook = PeakHook(pool)
    # pair threads share one card and need their own streams; a process per card runs on the legacy stream like the
    # single-card code (on a non-blocking stream one product of the two-process run was not reproducible)
    stream = cp.cuda.Stream(non_blocking=True) if isinstance(link, __import__('edc_uexc_dist').PairLink) else cp.cuda.Stream.null
    with cp.cuda.Device(getattr(link, 'device', 0)), stream, cp.cuda.using_allocator(pool.malloc):
        if memhook:
            hook.__enter__()
        try:
            return fn(pool, hook)
        finally:
            cp.cuda.get_current_stream().synchronize()
            if memhook:
                hook.__exit__(None, None, None)
            gc.collect(); pool.free_all_blocks()


def message_report(link, begin=0, products=1):
    records = getattr(link, 'records', [])[begin:]; count = len(records); nbytes = sum(r['bytes'] for r in records)
    groups = {}
    for r in records:
        row = groups.setdefault(r['name'], dict(messages=0, bytes=0)); row['messages'] += 1; row['bytes'] += r['bytes']
    for row in groups.values():
        row.update(messages_per_product=row['messages']/max(1, products), bytes_per_product=row['bytes']/max(1, products))
    return dict(messages=count, bytes=nbytes, messages_per_product=count/max(1, products), bytes_per_product=nbytes/max(1, products),
                largest_message=max((r['bytes'] for r in records), default=0), by_block=groups)


def main():
    paths(sys.argv[1])
    kw0 = dict(a.split('=', 1) for a in sys.argv[4:])
    if kw0.get('link') == 'edclink':
        open_edclink(kw0.get('backend', 'auto'))                      # device chosen before any upload
    import numpy as np
    import cupy as cp
    import edc_uexc_gpu as xg
    import edc_umps_gpu as ug
    import edc_dmrg_gpu2 as e2
    kw = dict(a.split('=', 1) for a in sys.argv[4:]); hb, uh, res = background(sys.argv[2], float(kw['theta']) if 'theta' in kw else None)
    e2._scaled(hb.geo.model)                                         # shared immutable tables, ready before either thread
    kind = kw.get('link', 'solo'); schedule = kw.get('schedule', 'sequential'); slab = float(kw.get('slab', 4))
    assert int(kw.get('fold', 1)) == 1, 'split A uses the two-layer merged cell'
    res.update(link=kind, schedule=schedule, shared_device_bytes=cp.get_default_memory_pool().used_bytes(), cases=[])
    cases = [tuple(float(x) for x in s.split(':')) for s in kw.get('cases', '1:0:0').split(',')]
    for sz, K, pn in cases:
        endpoints = links(kind)
        def worker(link):
            def solve(pool, hook):
                own = {link.rank} if link.size == 2 else set(range(2)); g = None; bg = hb
                t = time.perf_counter()
                if kw.get('hostbg', '1') != '1':
                    g = ug.UniformGPU(hb.geo, uh.dims, batched=False, own=own, link=link).from_host(uh)
                    if slab:
                        g.slab_cap = int(slab*2**30/8)
                    g.environments(tol=1e-12); bg = g
                ex = xg.ExcitationGPU(bg, (int(sz), int(K)), own=own, link=link, schedule=schedule, slab_gb=slab or None)
                if g is not None:
                    g.release(); del g
                cp.cuda.get_current_stream().synchronize(); resident = pool.used_bytes(); setup = time.perf_counter()-t
                link.barrier(); begin = len(getattr(link, 'records', [])); rbegin = getattr(link, 'reductions', 0)
                w, _, info = ex.lowest(pn*np.pi, k=int(kw.get('nev', 2)), tol=float(kw.get('tol', 1e-7)), maxit=int(kw.get('maxit', 900)),
                                      budget_gb=float(kw.get('budget', 8)), residuals=kw.get('residuals', 'true'), level_tol=float(kw.get('level_tol', 1e-12)),
                                      replay=kw.get('replay', 'joint'), replay_host=kw.get('replay_host', '1') == '1')
                cp.cuda.get_current_stream().synchronize(); count = sum(info['products_counted'].values())
                row = dict(rank=link.rank, levels=w.tolist(), info=info, parameters_local=ex.n, parameters_global=ex.global_n,
                           seconds_setup=setup, seconds_solve=info['seconds_solve'], seconds_residuals=info['seconds_residuals'],
                           resident_bytes=resident, peak_in_use_bytes=hook.peak if kw.get('memhook', '1') == '1' else None,
                           peak_pool_bytes=hook.reserved if kw.get('memhook', '1') == '1' else None,
                           memory_hook=kw.get('memhook', '1') == '1', transport=message_report(link, begin, count),
                           scalar_reductions=getattr(link, 'reductions', 0)-rbegin, layer_weights=ex.layer_weights if hasattr(ex, 'layer_weights') else {},
                           link_seconds=dict(getattr(link, 'seconds', {})), link_info=getattr(getattr(link, 'ep', None), 'info', None), device=getattr(link, 'device', 0))
                del ex; gc.collect(); return row
            return rank_context(link, solve, kw.get('memhook', '1') == '1')
        ranks = threads(endpoints, worker)
        assert all(r['levels'] == ranks[0]['levels'] for r in ranks), 'ranks disagree on levels'
        res['cases'].append(dict(Sz=int(sz), K=int(K), p_over_pi=pn, levels=ranks[0]['levels'], ranks=ranks))
        rk = ranks[0]['rank'] if kind == 'edclink' else 0
        json.dump(res, open(sys.argv[3] + ('' if rk == 0 else f'.rank{rk}'), 'w'), indent=1, default=str)   # edclink: one file per process
        for r in ranks:
            inf = r['info']; tr = r['transport']
            print(f'Sz={sz:g} K={K:g} p/pi={pn:g} rank {r["rank"]} (device {r.get("device")}): levels {r["levels"]}; true residuals '
                  + ', '.join(f'{x["residual_true"]:.3e}' for x in inf['levels']) + f'; solve {inf["seconds"]:.1f} s (Lanczos {inf["seconds_solve"]:.1f} s, residuals {inf["seconds_residuals"]:.1f} s), '
                  f'products {inf["products_counted"]}, setup {r["seconds_setup"]:.1f} s; in use peak {(r["peak_in_use_bytes"] or 0)/2**30:.2f} GiB, pool {(r["peak_pool_bytes"] or 0)/2**30:.2f} GiB, '
                  f'resident {r["resident_bytes"]/2**30:.2f} GiB; messages per product {tr["messages_per_product"]:.1f} ({tr["bytes_per_product"]/2**20:.1f} MiB), '
                  f'link seconds {json.dumps({k: round(v, 2) for k, v in r.get("link_seconds", {}).items()})}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
