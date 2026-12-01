#!/usr/bin/env python3
"""What code specialisation buys: B = edc_sub's generated per-lattice C kernel, A = the same algorithm as one
lattice-independent C kernel reading the lattice at run time (generic_sub.py).  One CPU thread.

    OMP_NUM_THREADS=1 EDC_CACHE=<empty dir> ab.py out.json [a1x a1y a2x a2y nup flip]     (default kagome (2,0)x(0,4), 12 up, flip 0)

1. correctness: every momentum and irrep of the 12-site kagome torus (2,0)x(0,2): A against B on random vectors, and the
   ground energy of both;
2. the main sector (k = 0, irrep X0): set-up of each (source generation, first compilation into an empty cache, tables,
   representative bits), H v of both on three random vectors (also accumulating), then interleaved timing of H v
   (median and quartiles), a whole Lanczos run of each from the same start (same vector operations; only H v differs)
   with the number of H v, and the residual of the ground state of each (replay).
3. break-even: the extra preparation of B (its generation + compilation) over A's per-lattice preparation, divided by
   the time B saves per H v."""
import os, sys, json, time, ctypes, math, platform, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get('OMP_NUM_THREADS') == '1', 'run with OMP_NUM_THREADS=1'
import numpy as np
import edc, edc_lattices as L, edc_sub as es, edc_hubbard_sym as hs
import generic_sub as gs

out = sys.argv[1]
a1x, a1y, a2x, a2y, NUP, FLIP = (int(v) for v in sys.argv[2:8]) if len(sys.argv) > 7 else (2, 0, 0, 4, 12, 0)
P = lambda a: ctypes.c_void_p(a.ctypes.data)
res = dict(machine=dict(cpu=subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip() or platform.processor(),
                        threads=os.environ.get('OMP_NUM_THREADS'), compiler=' '.join(edc.CC), cache=edc.CACHE))
print(res['machine'], flush=True)


class Wrap:
    """An engine for edc_hubbard_sym.lanczos whose H v is one of the two kernels; vector operations from B's library."""
    def __init__(self, eng, mv):
        self.xp, self.dim, self.real, self.lib, self._mv, self.calls = np, eng.dim, eng.real, eng.lib, mv, 0

    def matvec(self, x, y, accumulate=False):
        self._mv(P(x), P(y), ctypes.c_int64(self.dim), ctypes.c_int(1 if accumulate else 0)); self.calls += 1
        return y


def rand(n, real, seed):
    r = np.random.default_rng(seed)
    return r.standard_normal(n) if real else (r.standard_normal(n) + 1j*r.standard_normal(n))


# ---- 1. correctness on the 12-site torus, every sector
cl = L.LatticeCluster('kagome', (2, 0), (0, 2)); m = cl.heisenberg(1.0); worst = 0.0; worstE = 0.0; nsec = 0; a_first = {}
for k in cl.momenta():
    for ir in cl.irrep_table(k):
        B = es.SubEngine(m, cl.N//2, cl, k, ir, stored=False)
        if not B.dim:
            continue
        t = time.perf_counter(); A, _ = gs.build(B.real, B.rank64); a_first.setdefault((B.real, B.rank64), time.perf_counter() - t); d = gs.describe(B); gs.bind(A, B, d)
        for sd in range(2):
            x = rand(B.dim, B.real, sd); yb = np.zeros_like(x); ya = np.zeros_like(x)
            B.matvec(x, yb); A.mv(P(x), P(ya), ctypes.c_int64(B.dim), ctypes.c_int(0))
            worst = max(worst, float(np.abs(ya - yb).max() / np.abs(yb).max()))
        Eb = hs.lanczos(Wrap(B, B.lib.mv), tol=1e-13)[0]; Ea = hs.lanczos(Wrap(B, A.mv), tol=1e-13)[0]
        worstE = max(worstE, abs(Ea - Eb)); nsec += 1
print(f'12-site kagome (2,0)x(0,2): {nsec} sectors, largest relative difference of H v {worst:.1e}, of the ground energy {worstE:.1e}', flush=True)
res['small'] = dict(cluster='kagome (2,0)x(0,2)', sectors=nsec, Hv_rel_diff=worst, E_diff=worstE)

# ---- 2. main sector
cl = L.LatticeCluster('kagome', (a1x, a1y), (a2x, a2y)); m = cl.heisenberg(1.0); k0 = cl.momenta()[0]
t0 = time.perf_counter(); B = es.SubEngine(m, NUP, cl, k0, 'X0', FLIP, stored=False); tB = time.perf_counter() - t0
t = time.perf_counter(); src = B._source(B._m2); t_src = time.perf_counter() - t                   # generation alone (again, timed)
t = time.perf_counter(); A, a_cached = gs.build(B.real, B.rank64); t_abuild = time.perf_counter() - t
a_compile = a_first.get((B.real, B.rank64), a_cached)          # first (cold) compilation of A, in part 1
d = gs.describe(B)
bits = np.zeros(B.nwd, np.uint64)                                                                  # A's own representative bits and list
arrsA = dict(B.arrs); arrsA.update(BITS=np.zeros(1, np.uint64), RANK=np.zeros(1, B.rtype), ST=np.zeros(1, np.uint64))
saved = B.arrs; B.arrs = arrsA; gs.bind(A, B, d)
t = time.perf_counter(); A.rep_bits(P(bits), ctypes.c_int64(B.nwd), ctypes.c_int64(B.index_bits)); t_abits = time.perf_counter() - t
B.arrs = saved
bits_equal = bool(np.array_equal(bits, B.arrs['BITS'])); gs.bind(A, B, d)
t = time.perf_counter(); stA = np.zeros(max(B.dim, 1), np.uint64); A.make_reps(P(stA), ctypes.c_int64(B.nwd)); t_areps = time.perf_counter() - t
reps_equal = bool(np.array_equal(stA, B.arrs['ST']))
tb = np.zeros(B.nwd, np.uint64); B._bind_cpu()
t = time.perf_counter(); B.lib.rep_bits(P(tb), ctypes.c_int64(B.nwd), ctypes.c_int64(B.index_bits)); t_bbits = time.perf_counter() - t
t = time.perf_counter(); stB = np.zeros(max(B.dim, 1), np.uint64); B.lib.make_reps(P(stB), ctypes.c_int64(B.nwd)); t_breps = time.perf_counter() - t
gs.bind(A, B, d)
print(f'{cl.N} sites kagome ({a1x},{a1y})x({a2x},{a2y}), {NUP} up, flip {FLIP}, k = 0, X0: dimension {B.dim:,} of {B.full_dim:,}; '
      f'group order {B.group_order}, |K| {B.nK}, cosets {B.ncos}, w {B.w}, real {B.real}', flush=True)
print(f'  B set-up {tB:.3f} s (tables + generation {B.tables_seconds:.3f} s, of which generation {t_src*1e3:.2f} ms; compilation {B.compile_seconds:.3f} s); '
      f'A compilation {a_compile:.3f} s (once for all lattices), description {d["seconds"]*1e3:.2f} ms; representative bits A {t_abits:.3f} s / B {t_bbits:.3f} s '
      f'(equal {bits_equal}), list A {t_areps:.3f} / B {t_breps:.3f} s (equal {reps_equal})', flush=True)
specialised = dict(source_lines=src.count('\n'), source_bytes=len(src), cosets=d['cosets'], shift_groups_per_coset=d['groups_per_coset'],
                   families=d['families'], shift_groups_per_family=d['groups_per_family'], flip_masks=len(d['q'][7]))
print('  written into B as code:', specialised, flush=True)
diffs = []
for sd in range(3):
    x = rand(B.dim, B.real, 10 + sd); yb = rand(B.dim, B.real, 20 + sd); ya = yb.copy()
    B.lib.mv(P(x), P(yb), ctypes.c_int64(B.dim), ctypes.c_int(sd == 2)); A.mv(P(x), P(ya), ctypes.c_int64(B.dim), ctypes.c_int(sd == 2))
    diffs.append(float(np.abs(ya - yb).max() / np.abs(yb).max()))
print(f'  H v, A against B, three random vectors (the last accumulating): largest relative difference {max(diffs):.1e}; '
      f'bit-identical {all(x == 0 for x in diffs)}', flush=True)
x = rand(B.dim, B.real, 1); y = np.zeros_like(x)
one = lambda f: (lambda: f(P(x), P(y), ctypes.c_int64(B.dim), ctypes.c_int(0)))
fa, fb = one(A.mv), one(B.lib.mv)
fa(); fb()
t = time.perf_counter(); fb(); per = time.perf_counter() - t; reps = max(1, int(0.25/per)); NR = 7 if per > 0.2 else 15
ta, tbl = [], []
for rnd in range(NR):
    for f, lst in ((fb, tbl), (fa, ta)) if rnd % 2 == 0 else ((fa, ta), (fb, tbl)):
        t = time.perf_counter()
        for _ in range(reps):
            f()
        lst.append((time.perf_counter() - t)/reps)
q = lambda v: [float(np.percentile(v, p)) for p in (25, 50, 75)]
QA, QB = q(ta), q(tbl)
print(f'  H v, warm cache, {NR} interleaved rounds of {reps}: A {QA[1]*1e3:.3f} ms (quartiles {QA[0]*1e3:.3f}-{QA[2]*1e3:.3f}), '
      f'B {QB[1]*1e3:.3f} ms ({QB[0]*1e3:.3f}-{QB[2]*1e3:.3f}); A / B = {QA[1]/QB[1]:.3f}', flush=True)
runs = {}
QUICK = os.environ.get('AB_QUICK') == '1'                                # large sectors: one run each, no replay
for name, f in ((('B', B.lib.mv), ('A', A.mv)) if QUICK else (('B', B.lib.mv), ('A', A.mv), ('B again', B.lib.mv), ('A again', A.mv))):
    W = Wrap(B, f); t = time.perf_counter(); E, it, _ = hs.lanczos(W, tol=1e-12, seed=42); tl = time.perf_counter() - t; calls = W.calls
    t = time.perf_counter(); psi, Ep, r = (None, None, float('nan')) if QUICK else hs.ground_state_vector(W); tr = time.perf_counter() - t
    runs[name] = dict(E=E, iterations=it, Hv_calls=calls, seconds=tl, replay_seconds=tr, replay_Hv_calls=W.calls - calls, residual=float(r))
    print(f'  Lanczos {name}: E = {E:.12f}, {calls} H v in {tl:.3f} s ({tl/calls*1e3:.3f} ms each); ground state by replay {tr:.3f} s, residual {r:.1e}', flush=True)
saved_per = QA[1] - QB[1]
extra = (t_src + B.compile_seconds) - d['seconds']
breakeven = extra/saved_per if saved_per > 0 else None
print(f'  B prepares {extra:.3f} s more than A per lattice (generation + first compilation - description); it saves {saved_per*1e3:.3f} ms per H v: '
      + (f'{breakeven:.0f} products to break even; one Lanczos run here = {runs["B"]["Hv_calls"]} products' if breakeven else 'no saving'), flush=True)
res['main'] = dict(cluster=f'kagome ({a1x},{a1y})x({a2x},{a2y})', N=cl.N, nup=NUP, flip=FLIP, k=str(k0), irrep='X0', dim=B.dim, full_dim=B.full_dim,
                   group_order=B.group_order, K=B.nK, cosets=B.ncos, w=B.w, real=B.real,
                   setup=dict(B_total=tB, B_tables_and_generation=B.tables_seconds, B_generation=t_src, B_compile=B.compile_seconds,
                              A_compile_once=a_compile, A_build_call=t_abuild, A_description=d['seconds'], rep_bits_A=t_abits, rep_bits_B=t_bbits,
                              reps_A=t_areps, reps_B=t_breps, bits_equal=bits_equal, reps_equal=reps_equal),
                   specialised=specialised, Hv_rel_diff=diffs, Hv_A=dict(zip(('q25', 'median', 'q75'), QA)), Hv_B=dict(zip(('q25', 'median', 'q75'), QB)),
                   reps=reps, rounds=NR, lanczos=runs, break_even_products=breakeven, extra_prep_seconds=extra, saved_per_Hv=saved_per)
json.dump(res, open(out, 'w'), indent=1)
