"""Same-node A/B of several su2ed_distsym.py versions on one product.

usage: ab_distsym_versions.py OUT.json A1x A1y A2x A2y S K irrep cards chunks name=codedir [name=codedir ...]

The first version's code directory provides every other module (only su2ed_distsym.py differs between the versions).
Each version: build, one warm-up product, three timed products (best and median), then the product of the same
random input compared with the first version's product: the first 5e7 entries of every card's output entry by
entry, and three dot products of all of it (the home layout must agree)."""
import sys, os, time, json, importlib.util
import numpy as np

out_path = sys.argv[1]
A1 = (int(sys.argv[2]), int(sys.argv[3])); A2 = (int(sys.argv[4]), int(sys.argv[5]))
St, Kname, irr = int(sys.argv[6]), sys.argv[7], sys.argv[8]
P = int(sys.argv[9]); nK, nO, nI = ([int(x) for x in sys.argv[10].split('x')] + [1, 1])[:3]
vers = [a.split('=', 1) for a in sys.argv[11:]]
base = vers[0][1]
sys.path[:0] = [os.path.join(base, 'src'), os.path.join(base, 'explore', 'su2ed')]
import cupy as cp
import su2ed_proto as S
import su2ed_adapt as AD

t0 = time.time()
E0 = S.KagomeSU2(A1, A2, Stot=St); Pp = E0.part
K = Pp.zero if Kname == 'G' else next(i for i in range(Pp.nk) if i != Pp.zero and Pp.add[i, i] == Pp.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
res = dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, cards=P, chunks=[nK, nO, nI], basis_s=round(time.time() - t0, 1),
           host=os.uname().nodename, versions=[])
ref = ref_orbs = ref_fp = None
SLICE = 50_000_000
CH = 1 << 27
for name, d in vers:
    spec = importlib.util.spec_from_file_location('distsym_' + name, os.path.join(d, 'explore', 'su2ed', 'su2ed_distsym.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    t = time.time()
    M = mod.SU2DistSym(A1, A2, K, St, irr, devices=list(range(P)), chunks=nK, osplit=nO, isplit=nI, part=Pp, AB=AB,
                       log=lambda *x: None)
    rec = dict(name=name, construct_s=round(time.time() - t, 1), overlap=M.overlap, setup=M.setup)
    orbs = [np.asarray(M.home_orbs[g]).tobytes() for g in range(P)]
    xs = M.empty()
    for g, cd in M._loc():                      # input generated on the card (seeded), no host round trip
        with cp.cuda.Device(cd['dev']):
            rg = cp.random.default_rng(100 + g)
            for a0 in range(0, M.home_n[g], CH):     # in pieces: no full-size temporary on the card
                a1 = min(a0 + CH, M.home_n[g])
                xs[g][a0:a1] = rg.standard_normal(a1 - a0, dtype=cp.float64)
    ys = M.empty()
    M.matvec(xs, ys)
    times, phases = [], []
    for _ in range(3):
        tm = {}; s = time.time(); M.matvec(xs, ys, timing=tm); times.append(time.time() - s); phases.append(tm)
    ib = int(np.argmin(times))
    rec.update(product_s=[round(x, 4) for x in times], best_s=round(min(times), 4), median_s=round(float(np.median(times)), 4),
               phases={f'{k[0]}{k[1]}': round(v, 4) for k, v in phases[ib].items()})
    pool = cp.get_default_memory_pool()
    rec['pool_used_GB'] = []
    for g, cd in M._loc():
        with cp.cuda.Device(cd['dev']):
            rec['pool_used_GB'].append(round(pool.used_bytes() / 1e9, 2))
    y, fp = [], []                              # a slice of every card's output, plus dot fingerprints of all of it
    for g, cd in M._loc():
        with cp.cuda.Device(cd['dev']):
            n_ = M.home_n[g]; yv = ys[g][:n_]
            y.append(cp.asnumpy(yv[:min(n_, SLICE)]))
            rg = cp.random.default_rng(900 + g); dw = 0.0
            for a0 in range(0, n_, CH):
                a1 = min(a0 + CH, n_)
                dw += float(cp.dot(yv[a0:a1], rg.standard_normal(a1 - a0, dtype=cp.float64)))
            fp.append([float(cp.dot(yv, yv)), dw, float(cp.dot(yv, xs[g][:n_]))])
    fp = np.array(fp)
    rec['fingerprint'] = fp.tolist()
    if ref is None:
        ref, ref_orbs, ref_fp = y, orbs, fp
    else:
        assert orbs == ref_orbs, 'home layout differs between versions'
        den = max(float(np.abs(r).max()) for r in ref)
        rec['slice_max_rel_diff_vs_first'] = max(float(np.abs(a - b).max()) for a, b in zip(y, ref)) / den
        rec['fingerprint_max_rel_diff_vs_first'] = float(np.max(np.abs(fp - ref_fp) / np.abs(ref_fp)))
    res['versions'].append(rec)
    print(json.dumps(rec), flush=True)
    devs = [cd['dev'] for _, cd in M._loc()]
    del M, xs, ys, y
    for dv in devs:
        with cp.cuda.Device(dv):
            cp.get_default_memory_pool().free_all_blocks()
    json.dump(res, open(out_path, 'w'), indent=1)
