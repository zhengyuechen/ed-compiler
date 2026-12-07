#!/usr/bin/env python3
"""ED on one bond list, one CPU thread: the summer way (SciPy sparse matrix of the S_z sector + eigsh) against the ED
compiler (edc.Engine: generated C, S_z sector, on the fly and stored; edc.ed.k.KEngine: S_z and the momentum around the
cylinder).

    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ed_compare.py bonds.txt out.json [translation perm file]
    ROUTE=scipy|edc_free|edc_stored|momentum   run one route only (default: all), so that the process peak memory
                                               belongs to one code

For each route: build (basis + Hamiltonian / compiled kernel and tables), one H v (median of repeats), ground state
(whole solve), number of H v, energy."""
import os, sys, json, time, itertools, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
assert os.environ.get('OMP_NUM_THREADS') == '1'
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy
import edc, edc.ed.k as edc_k, edc.dmrg.layer as ed

lines = open(sys.argv[1]).read().split('\n'); N = int(lines[0]); bonds = [(int(a), int(b), float(c)) for a, b, c in (l.split() for l in lines[1:] if l.strip())]
nup = N//2; out = dict(N=N, nup=nup, bonds=len(bonds), numpy=np.__version__, scipy=scipy.__version__, compiler=' '.join(edc.CC))


def med(f, reps=None):
    f(); t = time.perf_counter(); f(); one = time.perf_counter() - t; n = reps or max(5, min(50, int(2.0/max(one, 1e-6))))
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), n


ROUTE = os.environ.get('ROUTE', 'all')   # one route per process (peak RSS of one code): scipy | edc_free | edc_stored | momentum
if ROUTE in ('all', 'scipy'):
    # ---- summer: SciPy sparse in the S_z sector (basis by combinations, column -> row by searchsorted), eigsh
    t0 = time.perf_counter()
    st = np.array([sum(1 << b for b in cb) for cb in itertools.combinations(range(N), nup)], dtype=np.int64); st.sort(); n = len(st)
    t_basis = time.perf_counter() - t0
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for i, j, J in bonds:
        bi, bj = (st >> i) & 1, (st >> j) & 1; diag += J*np.where(bi == bj, 0.25, -0.25)
        sel = np.nonzero(bi != bj)[0]; rows.append(np.searchsorted(st, st[sel] ^ ((1 << i) | (1 << j)))); cols.append(sel); vals.append(np.full(len(sel), 0.5*J))
    H = (sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)).tocsr()
    t_build = time.perf_counter() - t0; del rows, cols, vals
    x = np.random.default_rng(1).standard_normal(n)
    t_hv, reps = med(lambda: H @ x)
    calls = [0]


    def mv(v):
        calls[0] += 1
        return H @ v


    op = sla.LinearOperator((n, n), matvec=mv, dtype=np.float64)
    t = time.perf_counter(); Es = float(sla.eigsh(op, k=1, which='SA', v0=np.ones(n), return_eigenvectors=False)[0]); t_solve = time.perf_counter() - t
    out['scipy'] = dict(symmetry='S_z (U(1)) only', dim=n, basis_seconds=t_basis, build_seconds=t_build, nnz=int(H.nnz), matrix_MiB=(H.data.nbytes + H.indices.nbytes + H.indptr.nbytes)/2**20,
                        Hv_seconds=t_hv, Hv_reps=reps, solve_seconds=t_solve, Hv_calls=calls[0], E=Es, total_seconds=t_build + t_solve)
    print(f"SciPy  : dim {n:,}, build {t_build:.2f} s (basis {t_basis:.2f}), CSR {out['scipy']['matrix_MiB']:.0f} MiB, H v {t_hv*1e3:.1f} ms, eigsh {t_solve:.2f} s "
          f"({calls[0]} H v), E = {Es:.12f}", flush=True)
    del H, op

# ---- ED compiler, S_z sector (same symmetry): generated kernel on the fly and with stored connections
m = edc.SpinHalfModel(N)
for i, j, J in bonds:
    m.heisenberg(i, j, J)
for kern in [k for k in ('free', 'stored') if ROUTE in ('all', 'edc_' + k)]:
    t0 = time.perf_counter(); e = edc.Engine(m, nup, threads=1); tb = time.perf_counter() - t0; ts = 0.0
    if kern == 'stored':
        ts = e.build_stored()
    y = np.empty(e.dim); x = np.random.default_rng(1).standard_normal(e.dim)
    t_hv, reps = med(lambda: e.matvec(x, y, kernel=kern))
    t = time.perf_counter(); E, it, _ = e.ground_energy(tol=1e-12, stored=(kern == 'stored')); t_solve = time.perf_counter() - t
    rec = dict(symmetry='S_z (U(1)) only', kernel=kern, dim=e.dim, build_seconds=tb + ts, compile_seconds=e.compile_seconds, stored_build_seconds=ts,
               stored_MiB=(getattr(e, 'stored_gib', 0.0)*1024), Hv_seconds=t_hv, Hv_reps=reps, solve_seconds=t_solve, Hv_calls=it, E=float(E), total_seconds=tb + ts + t_solve)
    out[f'edc_{kern}'] = rec
    print(f"edc {kern:6s}: dim {e.dim:,}, build {rec['build_seconds']:.2f} s (compile {e.compile_seconds:.2f}, stored {ts:.2f}, {rec['stored_MiB']:.0f} MiB), "
          f"H v {t_hv*1e3:.2f} ms, Lanczos {t_solve:.2f} s ({it} H v), E = {E:.12f}", flush=True)
    del e

# ---- ED compiler with the translation around the cylinder (momentum sectors, complex vectors)
lat = ed.kagome_cylinder(3, 3) if N == 24 else None
if lat is not None and ROUTE in ('all', 'momentum'):
    tp = lat.translation(); c = lat.c; grp = [list(range(N))]
    for _ in range(c - 1):
        grp.append([tp[a] for a in grp[-1]])
    recs = []
    for q in range(c):
        t0 = time.perf_counter(); e = edc_k.KEngine(m, nup, grp, edc_k.ring_characters(c, q), threads=1); tb = time.perf_counter() - t0
        x = np.random.default_rng(1).standard_normal(e.dim) + 0j; y = np.empty_like(x)
        t_hv, reps = med(lambda: e.matvec(x, y))
        t = time.perf_counter(); E, it, _ = e.ground_energy(tol=1e-12); t_solve = time.perf_counter() - t
        recs.append(dict(K=q, dim=e.dim, build_seconds=tb, compile_seconds=e.compile_seconds, Hv_seconds=t_hv, solve_seconds=t_solve, Hv_calls=it, E=float(E)))
        print(f"edc momentum K={q}: dim {e.dim:,}, build {tb:.2f} s, H v {t_hv*1e3:.2f} ms, Lanczos {t_solve:.2f} s ({it} H v), E = {E:.12f}", flush=True)
        del e
    out['edc_momentum'] = dict(symmetry='S_z and translation around the cylinder (Z_3), complex vectors', sectors=recs,
                               build_seconds=sum(r['build_seconds'] for r in recs), solve_seconds=sum(r['solve_seconds'] for r in recs),
                               E=min(r['E'] for r in recs), ground_K=min(recs, key=lambda r: r['E'])['K'])
    out['edc_momentum']['total_seconds'] = out['edc_momentum']['build_seconds'] + out['edc_momentum']['solve_seconds']
json.dump(out, open(sys.argv[2], 'w'), indent=1)
