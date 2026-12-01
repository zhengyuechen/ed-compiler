#!/usr/bin/env python3
"""Host preparation of every block of the kq0.py block scan (36b: periods (3,0),(-2,4), S_z = 0), without a device.

    python bench_host.py CODE_DIR out.json [cluster=3,0,-2,4] [nup=-1] [reps=3] [fresh=1]

For every block of edc_hubbard_sym.sectors() a SubEngine is built exactly as kq0.block_scan builds it (device='gpu',
point_ops, stored='partial', reserve_vectors=4), with the device set-up replaced by a stub: the time measured is
SubEngine.tables_seconds (group, choice of the top sites, relabelling, tables, generated source).  Recorded per block:
the time, sha256 of the generated source and of every host table (dtype, shape, bytes).  reps: the whole scan is
repeated in one process (rep 0 = first scan of a fresh cluster object; with fresh=1 every rep gets a new cluster and
model, as kq0.py does for each torus)."""
import sys, os, json, time, hashlib
CODE = os.path.abspath(sys.argv[1]); OUT = sys.argv[2]
KW = dict(a.split('=', 1) for a in sys.argv[3:])
sys.path[:0] = [CODE]
import numpy as np
import edc_lattices as L, edc_sub, edc_hubbard_sym as hs

A = [int(v) for v in KW.get('cluster', '3,0,-2,4').split(',')]
REPS = int(KW.get('reps', 3)); FRESH = int(KW.get('fresh', 1))


def stub(self, full, nw, block=None):        # no device: dimension 0, nothing compiled
    self.xp = np; self.dim = 0; self.store = False; self.device_gib = 0.0


edc_sub.SubEngine._setup_gpu = stub
edc_sub.SubEngine._setup_cpu = stub


def digest(a):
    a = np.ascontiguousarray(a)
    return f'{a.dtype.str}:{a.shape}:' + hashlib.sha256(a.tobytes()).hexdigest()


runs = []
cl = H = None
for rep in range(REPS):
    if cl is None or FRESH:
        t0 = time.perf_counter()
        cl = L.LatticeCluster('kagome', (A[0], A[1]), (A[2], A[3])); N = cl.N; H = cl.heisenberg(1.0)
        t_cluster = time.perf_counter()-t0
    nup = N//2 + int(KW.get('dnup', 0))
    t0 = time.perf_counter()
    secs = hs.sectors(cl, nup, N-nup)
    t_sectors = time.perf_counter()-t0
    blocks = []
    t_all = time.perf_counter()
    for bi, (k, ir, fl, pops, mult) in enumerate(secs):
        t1 = time.perf_counter()
        e = edc_sub.SubEngine(H, nup, cl, k, ir, fl, device='gpu', point_ops=pops, stored='partial', reserve_vectors=4)
        wall = time.perf_counter()-t1
        blocks.append(dict(block=bi, k=[float(v) for v in k], irrep=ir, flip=fl, mult=mult, tables_seconds=e.tables_seconds,
                           wall=wall, src=hashlib.sha256(e.src.encode()).hexdigest(), src_len=len(e.src),
                           host={nm: digest(a) for nm, a in sorted(e.host.items())}, top=list(map(int, e.top)), w=e.w,
                           nK=e.nK, ncos=e.ncos, group_order=e.group_order, nq=e.nq, index_bits=e.index_bits, real=e.real))
        del e
    t_all = time.perf_counter()-t_all
    runs.append(dict(rep=rep, cluster_seconds=t_cluster, sectors_seconds=t_sectors, scan_seconds=t_all,
                     tables_seconds_sum=sum(b['tables_seconds'] for b in blocks), n_blocks=len(blocks), blocks=blocks))
    print(f"rep {rep}: {len(blocks)} blocks, sum tables_seconds {runs[-1]['tables_seconds_sum']:.4f} s, "
          f"scan wall {t_all:.4f} s, sectors() {t_sectors:.4f} s, cluster {t_cluster:.4f} s", flush=True)
json.dump(dict(code=CODE, cluster=A, nup=nup, N=N, runs=runs), open(OUT, 'w'))
