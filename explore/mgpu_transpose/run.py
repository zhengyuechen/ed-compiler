#!/usr/bin/env python3
"""GPU checks and timings of edc_mgpu (multi-GPU product with two bulk transposes per product).
Usage:
  run.py topo
  run.py small DEVS                         every small cluster against a sparse matrix, on the cards DEVS (e.g. 0,1)
  run.py big DEVS NUP                       kagome 36d, FP64, against the single-card stream3g kernel (entrywise)
  run.py time CASE NUP fp32|fp64 DEVS [nd=6] [exchange=peer|nccl] [reps=3]   one JSON line per mode
  run.py stream3g NUP fp32|fp64             the single-card S_z-only streaming product (baseline), same node
  run.py lanczos CASE NUP fp32|fp64 DEVS    ground energy of the S_z sector (two-vector Lanczos)
CASE: kagome36d | square6x6 | kagome27b"""
import sys, os, time, json, math, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, os.path.join(HERE, '..', 'stream3'))
import edc, edc_lattice as el, edc_lattices as L, edc_mgpu as mg


def case(name):
    if name == 'kagome36d':
        return mg.bonds_of(L.LatticeCluster('kagome', (2, 2), (-2, 4)).heisenberg(1.0)), 36
    if name == 'square6x6':
        return mg.bonds_of(edc.square(6, 6)), 36
    if name == 'kagome27b':
        return mg.bonds_of(L.LatticeCluster('kagome', (3, 0), (0, 3)).heisenberg(1.0)), 27
    raise KeyError(name)


def devs(s):
    return [int(t) for t in s.split(',')]


def opt(name, default):
    for a in sys.argv:
        if a.startswith(name+'='):
            return type(default)(a.split('=', 1)[1])
    return default


S3HASH = r'''
__device__ __forceinline__ unsigned long long smix(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
extern "C" __global__ void s3hash(double* X, long long n, long long base, int na, int nb, int nc, const unsigned int* LOWCAT,
    const int* LOFF, const long long* CNT, int Nc, unsigned long long seed) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  long long cb = CNT[nb], cc = CNT[nc], ia = i / (cb * cc), r = i - ia * cb * cc, ib = r / cc, ic = r - ib * cc;
  unsigned long long a = LOWCAT[LOFF[na] + ia], b = LOWCAT[LOFF[nb] + ib], c = LOWCAT[LOFF[nc] + ic];
  unsigned long long s = a | (b << Nc) | (c << (2 * Nc));
  X[base + i] = (double)(smix(s ^ seed) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}
'''


def cmd_small(dv):
    import cupy as cp
    sys.path.insert(0, HERE); import emulate
    cases = [('kagome 18', mg.bonds_of(L.LatticeCluster('kagome', (3, 0), (0, 2)).heisenberg(1.0)), 18, 9, 3),
             ('square tilted 20 J1-J2', mg.bonds_of(el.tilted(4, 2).j1j2(1.0, 0.5)), 20, 10, 3),
             ('square 4x5 XXZ', [(i, j, a, 1.7*b) for i, j, a, b in mg.bonds_of(edc.square(4, 5))], 20, 9, 4),
             ('honeycomb 24', mg.bonds_of(L.LatticeCluster('honeycomb', (2, 2), (-2, 4)).heisenberg(1.0)), 24, 12, 5),
             ('kagome 27b', mg.bonds_of(L.LatticeCluster('kagome', (3, 0), (0, 3)).heisenberg(1.0)), 27, 12, 4)]
    for name, b, N, nup, nd in cases:
        codes, H = emulate.reference(b, N, nup)
        x = np.random.default_rng(1).standard_normal(len(codes)); y = H @ x
        for d in ([dv[0]], dv) if len(dv) > 1 else ([dv[0]],):
            for exch in (('peer', 'nccl') if len(d) > 1 else ('peer',)):
                for fp32 in (False, True):
                    try:
                        e = mg.MultiGPU(b, N, nup, devices=d, fp32=fp32, nd=nd, exchange=exch)
                    except Exception as ex:
                        print(f'{name}: cards {d} {exch}: engine not built: {ex!r}', flush=True); continue
                    pos = []
                    _, cs = e.hashed(0, codes=True)
                    for g in range(e.P):
                        with cp.cuda.Device(d[g]):
                            c = cp.asnumpy(cs[g][:e.n_loc[g]]).astype(np.int64)
                        p = np.searchsorted(codes, c); assert np.all(codes[p] == c); pos.append(p)
                    xs = []
                    for g in range(e.P):
                        with cp.cuda.Device(d[g]):
                            xs.append(cp.asarray(x[pos[g]].astype(e.dt)))
                    ys = e.empty(); worst = 0.0
                    for mode in ('serial', 'overlap', 'split'):
                        e.matvec(xs, ys, mode=mode)
                        for g in range(e.P):
                            with cp.cuda.Device(d[g]):
                                worst = max(worst, float(np.abs(cp.asnumpy(ys[g][:e.n_loc[g]]).astype(np.float64)-y[pos[g]]).max()))
                    rel = worst/float(np.abs(y).max())
                    print(f'{name:24s} N={N} nup={nup} dim={len(codes)} cards {d} {exch} {"fp32" if fp32 else "fp64"}: max|dy|/max|y| {rel:.1e}', flush=True)
                    assert rel < (1e-6 if fp32 else 1e-13)
                    del e, xs, ys; cp.get_default_memory_pool().free_all_blocks()


def cmd_big(dv, nup):
    """kagome 36d, FP64: the product of the multi-card engine against stream3g on one card, entry by entry."""
    import cupy as cp
    from stream3g import Stream3G
    seed = 12345
    t0 = time.perf_counter()
    with cp.cuda.Device(dv[0]):
        s3 = Stream3G((2, 2), (-2, 4), nup, (1.0,)).gpu(False)
        k = cp.RawModule(code=S3HASH).get_function('s3hash'); X = cp.empty(s3.dim, cp.float64)
        LOW, LOFF, CNT = cp.asarray(s3.LOWCAT), cp.asarray(s3.LOFF), cp.asarray(s3.CNT)
        for na, nb, nc, base, size in s3.classes:
            k(((size+255)//256,), (256,), (X, np.int64(size), np.int64(base), np.int32(na), np.int32(nb), np.int32(nc), LOW, LOFF, CNT, np.int32(s3.Nc), np.uint64(seed)))
        Y = cp.zeros_like(X); s3.mul(X, Y); cp.cuda.Device().synchronize()
        yref = cp.asnumpy(Y); nref = float(np.linalg.norm(yref)); mref = float(np.abs(yref).max())
        tbl = dict(IDX=s3.IDX, CNT=s3.CNT, CBASE=s3.CBASE.reshape(-1), Nc=s3.Nc)
        del X, Y, s3, LOW, LOFF, CNT; cp.get_default_memory_pool().free_all_blocks()
    print(f'stream3g reference kagome 36d nup={nup} dim {len(yref)}: |y| {nref:.6e} ({time.perf_counter()-t0:.1f} s)', flush=True)
    for d in ([dv[0]], dv) if len(dv) > 1 else ([dv[0]],):
        e = mg.MultiGPU(case('kagome36d')[0], 36, nup, devices=d, fp32=False, nd=6)
        xs, cs = e.hashed(seed, codes=True); ys = e.empty()
        res = {}
        for mode in ('serial', 'overlap', 'split'):
            e.matvec(xs, ys, mode=mode)
            mx, ss, nent = 0.0, 0.0, 0
            for g in range(e.P):
                with cp.cuda.Device(d[g]):
                    Yr = cp.asarray(yref); I = cp.asarray(tbl['IDX']); C = cp.asarray(tbl['CNT']); B = cp.asarray(tbl['CBASE']); Nc = tbl['Nc']
                    n = e.n_loc[g]; ch = 1 << 27
                    for s in range(0, n, ch):
                        c = cs[g][s:min(n, s+ch)]; m = np.uint64((1 << Nc)-1)
                        a = (c & m).astype(cp.int64); b = ((c >> np.uint64(Nc)) & m).astype(cp.int64); cc = (c >> np.uint64(2*Nc)).astype(cp.int64)
                        pa = cp.zeros_like(a); pb = cp.zeros_like(a); pc_ = cp.zeros_like(a)
                        for t in range(Nc):
                            pa += (a >> t) & 1; pb += (b >> t) & 1; pc_ += (cc >> t) & 1
                        j = B[pa*(Nc+1)+pb]+(I[a].astype(cp.int64)*C[pb]+I[b])*C[pc_]+I[cc]
                        dlt = ys[g][s:min(n, s+ch)]-Yr[j]
                        mx = max(mx, float(cp.abs(dlt).max())); ss += float(cp.dot(dlt, dlt)); nent += len(c)
                        del a, b, cc, pa, pb, pc_, j, dlt
                    del Yr, I, C, B; cp.get_default_memory_pool().free_all_blocks()
            assert nent == len(yref)
            res[mode] = (mx/mref, math.sqrt(ss)/nref)
        print(f'kagome 36d nup={nup} FP64 cards {d}: ' + '; '.join(f'{m}: max|dy|/max|y| {r[0]:.1e}, |dy|/|y| {r[1]:.1e}' for m, r in res.items()), flush=True)
        del e, xs, ys, cs; cp.get_default_memory_pool().free_all_blocks()


def cmd_time(name, nup, fp32, dv):
    import cupy as cp
    b, N = case(name)
    nd, exch, reps = opt('nd', 6), opt('exchange', 'peer'), opt('reps', 3)
    t0 = time.perf_counter()
    e = mg.MultiGPU(b, N, nup, devices=dv, fp32=fp32, nd=nd, exchange=exch)
    setup = time.perf_counter()-t0
    inf = e.plan.info()
    for mode in (('serial', 'overlap', 'split') if len(dv) > 1 else ('serial',)):
        best, br = e.time_matvec(reps=reps, mode=mode)
        pools = []
        for a in dv:
            with cp.cuda.Device(a):
                pools.append(cp.get_default_memory_pool().total_bytes()/2**30)
        rec = dict(case=name, N=N, nup=nup, dim=e.dim, fp32=fp32, cards=len(dv), exchange=exch, mode=mode, nd=nd, product_seconds=best,
                   phases=br, seconds_per_state=best/e.dim, setup_seconds=setup, pool_GiB=pools, bonds_L1=inf['bonds_L1'], bonds_L2=inf['bonds_L2'],
                   entries_L1=inf['entries_L1'], entries_L2=inf['entries_L2'], moved_fraction=inf['moved_fraction'], launches=inf['launches'],
                   D1=inf['D1'], D2=inf['D2'])
        print(json.dumps(rec), flush=True)


def cmd_stream3g(nup, fp32):
    import cupy as cp
    from stream3g import Stream3G
    e = Stream3G((2, 2), (-2, 4), nup, (1.0,)).gpu(fp32); n = e.dim
    X = cp.random.standard_normal(n, dtype=e.dt); Y = cp.zeros_like(X)
    e.mul(X, Y); cp.cuda.Device().synchronize(); ts = []
    for _ in range(3):
        t0 = time.perf_counter(); e.mul(X, Y); cp.cuda.Device().synchronize(); ts.append(time.perf_counter()-t0)
    print(json.dumps(dict(kernel='stream3g', case='kagome36d', nup=nup, dim=n, fp32=fp32, product_seconds=min(ts), seconds_per_state=min(ts)/n)), flush=True)


def cmd_lanczos(name, nup, fp32, dv):
    b, N = case(name)
    e = mg.MultiGPU(b, N, nup, devices=dv, fp32=fp32, nd=opt('nd', 6), exchange=opt('exchange', 'peer'))
    E, it, t, tmv = e.ground_energy(tol=opt('tol', 1e-12 if not fp32 else 1e-9), maxit=opt('maxit', 600), mode=opt('mode', 'split'))
    print(json.dumps(dict(case=name, N=N, nup=nup, dim=e.dim, fp32=fp32, cards=len(dv), energy=E, steps=it, seconds=t, product_seconds_total=tmv)), flush=True)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'topo':
        print(subprocess.run(['nvidia-smi', 'topo', '-m'], capture_output=True, text=True).stdout, flush=True)
    elif c == 'small':
        cmd_small(devs(sys.argv[2]))
    elif c == 'big':
        cmd_big(devs(sys.argv[2]), int(sys.argv[3]))
    elif c == 'time':
        cmd_time(sys.argv[2], int(sys.argv[3]), sys.argv[4] == 'fp32', devs(sys.argv[5]))
    elif c == 'stream3g':
        cmd_stream3g(int(sys.argv[2]), sys.argv[3] == 'fp32')
    elif c == 'lanczos':
        cmd_lanczos(sys.argv[2], int(sys.argv[3]), sys.argv[4] == 'fp32', devs(sys.argv[5]))
