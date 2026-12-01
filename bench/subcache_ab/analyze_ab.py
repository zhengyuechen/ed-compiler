#!/usr/bin/env python3
"""Tables of the before/after job (runs/ab fetched to a local folder).  python3 analyze_ab.py RUN_DIR REF_DIR"""
import sys, os, json, glob
RUN, REF = sys.argv[1], sys.argv[2]
J = lambda p: json.load(open(p))
out = {}

# 1. whole job
print('## whole job (kq0.py, r2-q0-small entry)')
jobs = {}
for d in sorted(glob.glob(os.path.join(RUN, 'job_*'))):
    tag = os.path.basename(d)[4:]
    r = J(os.path.join(d, 'result.json'))
    jobs[tag] = r
    tor = {t: v.get('seconds') for t, v in r['tori'].items()}
    print(f"{tag:11s} total {r['seconds']:8.2f} s  " + ' '.join(f'{t}:{s:.1f}' for t, s in tor.items()))
out['whole_job'] = {t: dict(total=r['seconds'], tori={k: v.get('seconds') for k, v in r['tori'].items()},
                            scan={k: v.get('scan_seconds') for k, v in r['tori'].items()},
                            sz1={k: v.get('sz1_seconds') for k, v in r['tori'].items()},
                            probe_setup={k: (v.get('probe') or {}).get('setup_seconds') for k, v in r['tori'].items()}) for t, r in jobs.items()}

# 2. identity of the results: blocks (E, its, dim) base vs new, and vs the reference job
def blocks(d):
    o = {}
    for f in sorted(glob.glob(os.path.join(d, 'blocks_*.json'))):
        o[os.path.basename(f)] = J(f)
    return o
ref_b = blocks(REF); ref_r = J(os.path.join(REF, 'result.json'))
base = blocks(os.path.join(RUN, 'job_base_cold'))
print('\n## results')
for tag in jobs:
    b = blocks(os.path.join(RUN, f'job_{tag}'))
    same = sum(1 for f in b for x, y in zip(b[f], base[f]) if x['E'] == y['E'] and x['its'] == y['its'] and x['dim'] == y['dim'])
    n = sum(len(b[f]) for f in b)
    dref = max(abs(x['E']-y['E']) for f in b for x, y in zip(b[f], ref_b[f]) if x['E'] is not None)
    dimref = all(x['dim'] == y['dim'] for f in b for x, y in zip(b[f], ref_b[f]))
    chi = max(abs(jobs[tag]['tori'][t]['probe']['chi_E']-ref_r['tori'][t]['probe']['chi_E']) for t in ref_r['tori'] if 'probe' in ref_r['tori'][t])
    chib = max(abs(jobs[tag]['tori'][t]['probe']['chi_E']-jobs['base_cold']['tori'][t]['probe']['chi_E']) for t in ref_r['tori'] if 'probe' in ref_r['tori'][t])
    print(f'{tag:11s} blocks {n}: identical to base_cold (E, its, dim) {same}/{n}; max |E - reference 4718191| {dref:.1e}; dims = reference {dimref}; '
          f'max |chi_E - reference| {chi:.1e}; max |chi_E - base_cold| {chib:.1e}')
    out.setdefault('results', {})[tag] = dict(blocks=n, identical_to_base_cold=same, max_E_diff_reference=dref, dims_equal_reference=dimref,
                                              max_chiE_diff_reference=chi, max_chiE_diff_base_cold=chib)

# 3. phases
F = ('host', 'compile', 'compile_n', 'device', 'stored', 'other', 'solve', 'free', 'hv')
def phase_tot(p):
    r = J(p); t = {f: sum(s['totals'][f] for s in r['scans']) for f in F}
    t['job'] = sum(s['job_seconds'] for s in r['scans']); t['blocks'] = sum(s['n_blocks'] for s in r['scans'])
    t['sectors'] = sum(s['sectors_seconds'] for s in r['scans']); t['cluster'] = sum(s['cluster_seconds'] for s in r['scans'] if s['nup'] == s['N']//2)
    return r, t
print('\n## phases (sums over all blocks)')
hdr = 'run'.ljust(18)+''.join(f'{f:>10s}' for f in ('blocks', 'sectors', 'host', 'compile', 'compile_n', 'device', 'stored', 'other', 'solve', 'free', 'hv', 'job'))
print(hdr)
for nm in ('phases_base_cold', 'phases_new_cold', 'phases_base_warm', 'phases_new_warm', 'phases36b_base', 'phases36b_new'):
    p = os.path.join(RUN, nm+'.json')
    if not os.path.exists(p):
        continue
    r, t = phase_tot(p)
    out.setdefault('phases', {})[nm] = t
    print(nm.ljust(18)+''.join(f'{t[f]:10.3f}' if isinstance(t[f], float) else f'{t[f]:10d}' for f in ('blocks', 'sectors', 'host', 'compile', 'compile_n', 'device', 'stored', 'other', 'solve', 'free', 'hv', 'job')))
# per-block identity of phases runs and Hv/solve per block (36b)
for a, b in (('phases_base_warm', 'phases_new_warm'), ('phases36b_base', 'phases36b_new'), ('phases_base_cold', 'phases_new_cold')):
    pa, pb = os.path.join(RUN, a+'.json'), os.path.join(RUN, b+'.json')
    if not (os.path.exists(pa) and os.path.exists(pb)):
        continue
    A, B = J(pa), J(pb)
    xs = [(x, y) for s, t in zip(A['scans'], B['scans']) for x, y in zip(s['blocks'], t['blocks'])]
    same = sum(1 for x, y in xs if x['E'] == y['E'] and x['its'] == y['its'] and x['dim'] == y['dim'])
    hvr = [y['hv']/x['hv'] for x, y in xs if x.get('hv') and y.get('hv')]
    sv = [(x['solve'], y['solve']) for x, y in xs if x['its']]
    print(f'{a} vs {b}: E/its/dim identical {same}/{len(xs)}; Hv ratio new/base median {sorted(hvr)[len(hvr)//2]:.3f} '
          f'(min {min(hvr):.3f}, max {max(hvr):.3f}); solve sum base {sum(s[0] for s in sv):.3f} s new {sum(s[1] for s in sv):.3f} s')
    out.setdefault('phase_pairs', {})[a+'/'+b] = dict(identical=same, n=len(xs), hv_ratio_median=sorted(hvr)[len(hvr)//2],
                                                       solve_base=sum(s[0] for s in sv), solve_new=sum(s[1] for s in sv))
for nm in ('phases36b_base', 'phases36b_new'):
    p = os.path.join(RUN, nm+'.json')
    if os.path.exists(p):
        r = J(p); bl = r['scans'][0]['blocks']
        print(nm, 'solved blocks:', [(b['block'], b['dim'], b['its'], round(b['solve'], 2), round(b['hv']*1e3, 2)) for b in bl if b['its']],
              '| Hv ms (all):', [round(b['hv']*1e3, 1) for b in bl])
# 4. layout
p = os.path.join(RUN, 'lay_base.json')
if os.path.exists(p):
    L = J(p); out['layout'] = L
    print('\n## LayoutEngine 36d', {k: L[k] for k in L if k not in ('code',)})
json.dump(out, open(os.path.join(RUN, 'summary_ab.json'), 'w'), indent=1)
