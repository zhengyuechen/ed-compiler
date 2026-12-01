#!/usr/bin/env python3
"""A1: the same excitation scan run twice — residuals='estimate' and residuals='true' — on one state.

    a1_compare.py ENGINE_DIR OUT.json state.pkl [cases=K:p,...] [k=2] [maxit=900] [tol=1e-7]

Per case the two runs start from the same stored state and the same environment; each builds its own ExcitationGPU.
Reported per case and in total: wall seconds (construction and solve/residual phases apart), products (solve and
replay), the k levels of both runs, the residual estimate and the true residual, the device peak, and |E_estimate -
E_true| per level next to the residual.  The question this answers is the one the audit could not: how much of a whole
scan, including its acceptance points, the verified replay costs, when the points that only locate a branch do not
need it.

Three totals, because the deployment flow is not "all coarse" or "all true":
  all_coarse   6 x estimate: the scan that only locates a branch.
  all_true     6 x true: what the drivers did before this change.
  scan_verify  6 x estimate + the true run of the two lowest points (the candidates): the scan, then the acceptance
               of the points that are read as physics.  Its wall clock is arithmetic on the two measured columns, not a
               third measurement; the two candidate cases are the two with the lowest level 0.
Also reported: `peak_device_mib_smi`, the maximum of the job's nvidia-smi sample file if it can be found next to the
output (`../logs/<job name>-<job id>.smi`), which is the figure to compare with nvidia-smi rather than `peak_pool_gb`
(the CuPy pool's total_bytes after the levels are done).  D=503 one-layer only: the merged two-layer baseline
(4718986, 623 products) builds its background through `region_test.py`.

One layer on the stored background (the frequent case).  Cases are `K:p` pairs in units of pi for p, default every K
at p = 0, pi.
"""
import sys, os, time, json, pickle
V = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, here)
import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_twist as tw
import edc_umps_gpu as ug
import edc_uexc_gpu as xg
import umps

st = pickle.load(open(sys.argv[3], 'rb')); c = st['c']; th = st.get('theta_over_pi', 0.0); outp = sys.argv[2]
kw = dict(a.split('=', 1) for a in sys.argv[4:])
cases = [tuple(float(v) for v in s.split(':')) for s in kw['cases'].split(',')] if kw.get('cases') else [(K, p) for p in (0.0, 1.0) for K in range(c)]
k = int(kw.get('k', 2)); maxit = int(kw.get('maxit', 900)); tol = float(kw.get('tol', 1e-7))
m5 = tw.TwistModel(ed.kagome_cylinder(5, c), th*np.pi) if th else ed.Model(ed.kagome_cylinder(5, c))
res = dict(state=sys.argv[3], theta_over_pi=th, k=k, maxit=maxit, tol=tol, cases=[], totals={})


def one(K, pn, mode):
    """One (case, mode): build, solve, and (for 'true') the replay.  Returns the row."""
    cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter()
    ex = xg.ExcitationGPU(g, (1, int(K))); t_build = time.perf_counter()-t0
    w, _, info = ex.lowest(pn*np.pi, k=k, tol=tol, maxit=maxit, residuals=mode, level_tol=1e-12)
    row = dict(mode=mode, K=int(K), p_over_pi=pn, levels=[float(x) for x in w], **xg.level_record(info),
               seconds=time.perf_counter()-t0, seconds_build=t_build,
               seconds_solve=info.get('seconds_solve'), seconds_residuals=info.get('seconds_residuals'),
               products=info['applications'], products_solve=info.get('products_solve'), products_replay=info.get('products_replay'),
               peak_pool_gb=info.get('peak_gb'), overlaps=info.get('overlaps', {}))
    del ex; cp.get_default_memory_pool().free_all_blocks()
    return row


cell = umps.Cell(ed, m5, [4, 5, 6, 7]); u = umps.Uniform(cell, st['dims']); u.AC, u.AL, u.AR, u.C = st['AC'], st['AL'], st['AR'], st['C']
g = ug.UniformGPU(ug.Geometry(m5, 4, r0=4), st['dims']).from_host(u); g.environments(tol=1e-12)
print(f'YC{2*c} state {sys.argv[3]}: theta = {th:.2f} pi, E/spin {g.e/(6*c):.9f}, {len(cases)} cases, {k} levels', flush=True)
tot = dict(estimate=0.0, true=0.0, products_estimate=0, products_true=0)
for K, pn in cases:
    re_ = one(K, pn, 'estimate'); rt = one(K, pn, 'true')
    dv = [abs(a-b) for a, b in zip(re_['levels'], rt['levels'])]
    rmax = max([v for v in (re_['residual_estimate'] or [0.0])] + [0.0])
    res['cases'].append(dict(estimate=re_, true=rt, dE=dv, dE_max=max(dv), residual_estimate_max=rmax))
    json.dump(res, open(outp, 'w'), indent=1)
    tot['estimate'] += re_['seconds']; tot['true'] += rt['seconds']
    tot['products_estimate'] += re_['products']; tot['products_true'] += rt['products']
    print(f'  K={int(K)} p={pn:.0f}pi: E(est) ' + ', '.join(f'{x:.9f}' for x in re_['levels'])
          + ' | E(true) ' + ', '.join(f'{x:.9f}' for x in rt['levels'])
          + f' | |dE| {max(dv):.2e} | res est {rmax:.1e} true {max(rt["residual_true"] or [0.0]):.1e}'
          + f' | {re_["seconds"]:.0f} s / {rt["seconds"]:.0f} s | products {re_["products"]} / {rt["products"]}', flush=True)
del g; cp.get_default_memory_pool().free_all_blocks()
# the deployment flow: the scan, then the true run of the two candidate points
order = sorted(range(len(res['cases'])), key=lambda i: res['cases'][i]['estimate']['levels'][0])
cand = order[:2]
verify = sum(res['cases'][i]['true']['seconds'] for i in cand)
scan = sum(res['cases'][i]['estimate']['seconds'] for i in range(len(res['cases'])))
res['totals'] = dict(tot, ratio_seconds=(tot['true']/tot['estimate'] if tot['estimate'] else None),
                     all_coarse_s=scan, all_true_s=tot['true'], scan_verify_s=scan+verify,
                     scan_verify_cases=[int(res['cases'][i]['estimate']['K']) for i in cand],
                     scan_verify_vs_all_true=(1-(scan+verify)/tot['true']) if tot['true'] else None,
                     scan_verify_vs_all_coarse=(1-(scan+verify)/scan) if scan else None)
smi = os.path.join(os.path.dirname(os.path.abspath(outp)), '..', 'logs',
                   f'{os.environ.get("SLURM_JOB_NAME", "")}-{os.environ.get("SLURM_JOB_ID", "")}.smi')
try:
    peaks = [int(x) for x in open(smi).read().split()]
    res['totals']['peak_device_mib_smi'] = max(peaks)
except Exception:
    res['totals']['peak_device_mib_smi'] = None
json.dump(res, open(outp, 'w'), indent=1)
t = res['totals']
print(f'A1: all_coarse {t["all_coarse_s"]:.0f} s, all_true {t["all_true_s"]:.0f} s ({t["products_true"]} products), '
      f'scan+verify {t["scan_verify_s"]:.0f} s (saves {100*(t["scan_verify_vs_all_true"] or 0):.0f} % of all_true, '
      f'costs {100*(t["scan_verify_vs_all_coarse"] or 0):.0f} % over all_coarse; candidates K={t["scan_verify_cases"]}), '
      f'ratio all_true/all_coarse {t["ratio_seconds"]:.2f}, peak (smi) {t["peak_device_mib_smi"]} MiB', flush=True)
print('a1_compare: done', flush=True)
