#!/usr/bin/env python3
"""A2: the VUMPS energy stop rule, paired against the gauge-error rule on one step of a flux ramp.

    a2_compare.py ENGINE_DIR OUT.json state.pkl [theta=0.775] [cases=0:0,3:1] [k=3] [tol=1e-8] [maxit=1500]
                  [etol=1e-10] [ecap=1e-5]

The step is the first one of a test run: state `states_4716975/yc8_theta0.75.pkl` continued to theta = 0.775 pi, which
that job ran to the gauge-error rule after 716 iterations and 243 s without any energy stop.  Three arms, all from the
same stored state, all with residuals='true' so that each level carries a measured |H x - E x|:

  gauge   the old rule alone (tol, maxit): the baseline the production jobs use today.
  energy  the same, with etol/err_cap: stops when the energy per cell moved less than etol in each of the last
          `window` iterations while the gauge error is below err_cap.
  extend  the energy arm's state continued under the old rule to its own gauge-error stop: what the energy rule left
          undone, and what it costs to finish.

Per arm: iterations, seconds, stop reason, energy per spin, then the k levels of each case at theta with their true
residuals, overlaps of the replayed vectors and the share of each of the four cell layers in each level's norm — the
fingerprint that decides whether a level changed branch.  The question: does the energy rule save time without moving a
level or its layer weights beyond what the gauge-error arm gives.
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

st = pickle.load(open(sys.argv[3], 'rb')); c = st['c']; th0 = st.get('theta_over_pi', 0.0); outp = sys.argv[2]
kw = dict(a.split('=', 1) for a in sys.argv[4:])
theta = float(kw.get('theta', 0.775)); cases = [tuple(float(v) for v in s.split(':')) for s in kw.get('cases', '0:0,3:1').split(',')]
k = int(kw.get('k', 3)); tol = float(kw.get('tol', 1e-8)); maxit = int(kw.get('maxit', 1500))
etol = float(kw.get('etol', 1e-10)); ecap = float(kw.get('ecap', 1e-5)); nsp = 6*c
res = dict(state=sys.argv[3], theta_start=th0, theta=theta, cases=[list(x) for x in cases], k=k, tol=tol, maxit=maxit,
           etol=etol, err_cap=ecap, arms={})


def model(t):
    return tw.TwistModel(ed.kagome_cylinder(5, c), t*np.pi) if t else ed.Model(ed.kagome_cylinder(5, c))


def entropy(u):
    out = []
    for l in range(4):
        s = np.concatenate([np.linalg.svd(Cm, compute_uv=False) for Cm in u.C[l].values() if Cm.size]); p = s**2/np.sum(s**2); p = p[p > 1e-300]
        out.append(float(-np.sum(p*np.log(p))))
    return out


def vumps_arm(u, name, **opts):
    """One VUMPS arm from a host state; returns (host state, row)."""
    cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter()
    m = model(theta); cell = umps.Cell(ed, m, [4, 5, 6, 7]); g = ug.UniformGPU(ug.Geometry(m, 4, r0=4), st['dims']).from_host(u)
    g.environments(tol=1e-12); e_start = g.e/nsp
    ts = time.perf_counter(); g.vumps(tol=tol, maxit=maxit, **opts); sec = time.perf_counter()-ts
    u2 = g.to_host(cell); S = entropy(u2)
    row = dict(arm=name, options=dict(opts), e_per_spin_start=e_start, e_per_spin=g.e/nsp, iterations=len(g.history),
               stop=getattr(g, 'stop', None), last_error=g.history[-1]['error'], entropies=S, seconds=sec,
               seconds_total=time.perf_counter()-t0, peak_device_gb=g.peak_gb, levels=[])
    print(f'[{name}] {len(g.history)} iterations in {sec:.0f} s, stop {row["stop"]}, error {row["last_error"]:.2e}, '
          f'E/spin {e_start:.9f} -> {g.e/nsp:.9f}', flush=True)
    g.release(); del g; cp.get_default_memory_pool().free_all_blocks()
    return u2, row


def levels(u, row):
    """The k levels of every case at theta on the state u, with true residuals and layer weights."""
    m = model(theta); cell = umps.Cell(ed, m, [4, 5, 6, 7]); g = ug.UniformGPU(ug.Geometry(m, 4, r0=4), st['dims']).from_host(u)
    g.environments(tol=1e-12)
    for K, pn in cases:
        cp.get_default_memory_pool().free_all_blocks(); t0 = time.perf_counter(); ex = xg.ExcitationGPU(g, (1, int(K)))
        w, _, info = ex.lowest(pn*np.pi, k=k, tol=1e-7, maxit=900, residuals='true', level_tol=1e-12)
        lw = getattr(ex, 'layer_weights', {})
        r = dict(K=int(K), p_over_pi=pn, levels=[float(x) for x in w], **xg.level_record(info),
                 overlaps=info.get('overlaps', {}), layer_weights=[lw.get(q) for q in range(len(w))],
                 seconds=time.perf_counter()-t0, products=info['applications'], peak_pool_gb=info.get('peak_gb'))
        row['levels'].append(r)
        print(f'   [{row["arm"]}] K={int(K)} p={pn:.0f}pi: ' + ', '.join(f'{x:.9f}' for x in r['levels'])
              + ' | true res ' + ', '.join(f'{x:.0e}' for x in (r['residual_true'] or [])) + f' | {r["seconds"]:.0f} s', flush=True)
        del ex
    del g; cp.get_default_memory_pool().free_all_blocks()


m0 = model(th0); cell0 = umps.Cell(ed, m0, [4, 5, 6, 7]); u0 = umps.Uniform(cell0, st['dims']); u0.AC, u0.AL, u0.AR, u0.C = st['AC'], st['AL'], st['AR'], st['C']
print(f'YC{2*c} state {sys.argv[3]}: theta {th0:.3f} -> {theta:.3f} pi, D = {int(sum(st["dims"][0].values()))}, cases {cases}', flush=True)

u_g, row_g = vumps_arm(u0, 'gauge'); levels(u_g, row_g); res['arms']['gauge'] = row_g; json.dump(res, open(outp, 'w'), indent=1)
u_e, row_e = vumps_arm(u0, 'energy', etol=etol, err_cap=ecap); levels(u_e, row_e); res['arms']['energy'] = row_e; json.dump(res, open(outp, 'w'), indent=1)
u_x, row_x = vumps_arm(u_e, 'extend'); levels(u_x, row_x); res['arms']['extend'] = row_x; json.dump(res, open(outp, 'w'), indent=1)

# comparison: energy against gauge, and the extension against gauge (both must reach the same state)
for other in ('energy', 'extend'):
    d = [abs(a['levels'][i]['levels'][j] - b) for i, a in enumerate(res['arms'][other]['levels']) for j, b in enumerate(res['arms']['gauge']['levels'][i]['levels'])]
    res['arms'][other]['level_shift_vs_gauge'] = d; res['arms'][other]['level_shift_max'] = max(d) if d else None
res['totals'] = dict(gauge_s=row_g['seconds'], energy_s=row_e['seconds'], extend_s=row_x['seconds'],
                     saved_s=row_g['seconds']-row_e['seconds'], ratio_energy_over_gauge=(row_e['seconds']/row_g['seconds'] if row_g['seconds'] else None),
                     saved_share=(1-row_e['seconds']/row_g['seconds']) if row_g['seconds'] else None,
                     energy_plus_extend_minus_gauge_s=row_e['seconds']+row_x['seconds']-row_g['seconds'])
json.dump(res, open(outp, 'w'), indent=1)
t = res['totals']
print(f'A2: gauge {t["gauge_s"]:.0f} s, energy {t["energy_s"]:.0f} s (saved {t["saved_s"]:.0f} s, {100*t["saved_share"]:.0f} %), '
      f'+extend {row_x["seconds"]:.0f} s = {t["energy_plus_extend_minus_gauge_s"]:+.0f} s vs gauge; '
      f'max level shift energy {res["arms"]["energy"]["level_shift_max"]:.1e}, extend {res["arms"]["extend"]["level_shift_max"]:.1e}', flush=True)
print('a2_compare: done', flush=True)
